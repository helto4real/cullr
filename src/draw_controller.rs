//! Keeps [`DrawPolicy`] supplied with readings on a thread of its own, so that
//! cullr also reacts while its window is idle or in the background, and wakes
//! the UI only when the decision changes.

use std::{
    convert::Infallible,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    thread,
    time::{Duration, Instant},
};

use crate::{
    cli::RenderMode,
    draw_policy::{Decision, DrawPolicy, Event, GpuReading},
    gpu_monitor::{self, DrmCard, ReadCard},
};

/// How often the card is read, unless the policy needs a reading sooner. One
/// takes 0.1-0.2 ms, 4 ms at worst.
const READING_INTERVAL: Duration = Duration::from_millis(500);
/// How often the policy is asked without anything to read, only to try the GPU
/// again after a minute or more.
const BLIND_INTERVAL: Duration = Duration::from_secs(5);
/// How long dropping the controller waits for the thread, which lets it shut
/// the driver's library down before the process ends. It takes one reading at
/// most, unless the driver hangs.
const STOP_TIMEOUT: Duration = Duration::from_millis(500);

/// Wakes the UI, from any thread.
type Repaint = Box<dyn Fn() + Send + Sync>;

/// Says what should draw the window. The UI thread compares [`Self::decision`]
/// with what draws it now, changes over when they differ, and reports how that
/// went and whatever else [`Event`] lists.
pub(crate) struct DrawController {
    shared: Arc<Shared>,
    /// Disconnects when the thread has ended. `None` if there never was one.
    thread_end: Option<flume::Receiver<Infallible>>,
}

struct Shared {
    state: Mutex<State>,
    /// Wakes the thread before its next reading.
    wake: Condvar,
    repaint: Repaint,
}

struct State {
    policy: DrawPolicy,
    stopped: bool,
}

impl DrawController {
    /// `started_on` is what draws the window already, and `card` the card that
    /// does so, if known. `repaint` is called when the decision changes, also
    /// if only the reason does, which the UI shows, and only then.
    pub(crate) fn start(
        mode: RenderMode,
        started_on: Decision,
        card: Option<DrmCard>,
        repaint: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        // Opening loads the driver's library, so it is left to the thread.
        Self::start_with(mode, started_on, repaint, READING_INTERVAL, move || {
            gpu_monitor::open(card.as_ref())
        })
    }

    /// Left to the events that are reported: there is no card to read.
    #[cfg(test)]
    pub(crate) fn blind(started_on: Decision) -> Self {
        Self::start_with(RenderMode::Auto, started_on, || {}, BLIND_INTERVAL, || None)
    }

    fn start_with(
        mode: RenderMode,
        started_on: Decision,
        repaint: impl Fn() + Send + Sync + 'static,
        interval: Duration,
        open: impl FnOnce() -> Option<ReadCard> + Send + 'static,
    ) -> Self {
        let policy = DrawPolicy::new(mode, started_on, Instant::now());
        let settled = policy.is_settled();
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                policy,
                stopped: false,
            }),
            wake: Condvar::new(),
            repaint: Box::new(repaint),
        });
        let thread_end = (!settled)
            .then(|| {
                let shared = Arc::clone(&shared);
                let (running, thread_end) = flume::bounded(0);
                thread::Builder::new()
                    .name("cullr-gpu-monitor".to_owned())
                    .spawn(move || {
                        shared.watch(open, interval);
                        drop::<flume::Sender<Infallible>>(running);
                    })
                    .inspect_err(|error| tracing::warn!(%error, "cannot watch the GPU"))
                    .is_ok()
                    .then_some(thread_end)
            })
            .flatten();
        Self { shared, thread_end }
    }

    /// What should draw the window. Cheap enough to ask every frame.
    pub(crate) fn decision(&self) -> Decision {
        self.shared.lock().policy.decision()
    }

    /// Tell what happened to the window. Repeating the focus every frame is
    /// fine. May call `repaint`, so do not hold a lock that it takes.
    pub(crate) fn report(&self, event: Event) {
        self.shared.update(|policy, now| policy.handle(event, now));
    }
}

impl Drop for DrawController {
    fn drop(&mut self) {
        self.shared.lock().stopped = true;
        self.shared.wake.notify_all();
        if let Some(thread_end) = &self.thread_end
            && thread_end.recv_timeout(STOP_TIMEOUT) == Err(flume::RecvTimeoutError::Timeout)
        {
            tracing::warn!("the graphics driver does not answer");
        }
    }
}

impl Shared {
    /// Every change to the state leaves it valid, also if a thread panicked.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn update(&self, change: impl FnOnce(&mut DrawPolicy, Instant)) {
        let (before, after) = {
            let mut state = self.lock();
            let before = state.policy.decision();
            // Taken under the lock, so that the policy's time never runs back.
            change(&mut state.policy, Instant::now());
            if state.policy.reading_due().is_some() {
                self.wake.notify_all();
            }
            (before, state.policy.decision())
        };
        if before != after {
            tracing::info!(?before, ?after, "decided anew what draws the window");
            // Not under the lock: the UI may be waiting for it while it holds
            // what this needs.
            (self.repaint)();
        }
    }

    /// Feed the policy until the controller is dropped or the decision final.
    fn watch(&self, open: impl FnOnce() -> Option<ReadCard>, interval: Duration) {
        let mut read = open();
        let interval = if read.is_some() {
            interval
        } else {
            BLIND_INTERVAL
        };
        loop {
            let reading = read
                .as_mut()
                .map_or_else(GpuReading::default, |read| read());
            tracing::trace!(?reading, "graphics card");
            self.update(|policy, now| policy.observe(reading, now));
            if !self.wait_for_next_reading(interval) {
                return;
            }
        }
    }

    /// Wait for `interval`, or less if the policy needs a reading sooner.
    /// Returns whether there is any use in another reading.
    fn wait_for_next_reading(&self, interval: Duration) -> bool {
        let regular = Instant::now() + interval;
        let mut state = self.lock();
        loop {
            if state.stopped || state.policy.is_settled() {
                return false;
            }
            let next = state
                .policy
                .reading_due()
                .map_or(regular, |due| due.min(regular));
            let wait = next.saturating_duration_since(Instant::now());
            if wait.is_zero() {
                return true;
            }
            (state, _) = self
                .wake
                .wait_timeout(state, wait)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{OnceLock, Weak};

    use flume::{Receiver, Sender};

    use super::*;
    use eframe::DrawDevice;

    use crate::draw_policy::CpuReason;

    /// Only ever waited for in full by a test that fails.
    const PATIENCE: Duration = Duration::from_secs(30);
    /// Longer than any test runs.
    const NEVER: Duration = Duration::from_secs(3600);

    const SHORT: Decision = Decision::Cpu(CpuReason::VideoMemoryShort);
    const BACKGROUND: Decision = Decision::Cpu(CpuReason::InBackground);

    fn reading(free_gib: u64) -> GpuReading {
        const GIB: u64 = 1024 * 1024 * 1024;
        GpuReading {
            free_vram: Some(free_gib * GIB),
            total_vram: Some(24 * GIB),
            busy_percent: Some(0),
        }
    }

    /// A controller whose card is read by the test, one reading at a time.
    struct Fixture {
        controller: DrawController,
        /// Filled by every repaint.
        repaints: Receiver<()>,
        /// Announces each reading the thread is about to take. Disconnects when
        /// the thread lets go of the card.
        asked: Receiver<()>,
        readings: Sender<GpuReading>,
    }

    impl Fixture {
        fn new(interval: Duration) -> Self {
            let (repaint, repaints) = flume::unbounded();
            let (ask, asked) = flume::unbounded();
            let (readings, next) = flume::unbounded::<GpuReading>();
            let controller = DrawController::start_with(
                RenderMode::Auto,
                Decision::Gpu,
                move || {
                    let _ = repaint.send(());
                },
                interval,
                move || {
                    Some(Box::new(move || {
                        // Neither side is there any more when a test ends.
                        let _ = ask.send(());
                        next.recv().unwrap_or_default()
                    }))
                },
            );
            Self {
                controller,
                repaints,
                asked,
                readings,
            }
        }

        fn wait_until_asked(&self) {
            self.asked
                .recv_timeout(PATIENCE)
                .expect("the thread takes a reading");
        }

        /// Hand over a reading, and wait until the thread is done with it. The
        /// thread must have asked for it.
        fn feed(&self, reading: GpuReading) {
            self.readings.send(reading).unwrap();
            self.wait_until_asked();
        }

        /// As if the window had been open for this long, without ever getting
        /// the focus. Not while the thread works on a reading.
        fn backdate(&self, open: Duration) {
            let opened = Instant::now().checked_sub(open).unwrap();
            self.controller.shared.lock().policy =
                DrawPolicy::new(RenderMode::Auto, Decision::Gpu, opened);
        }

        /// Hand over a reading that is to change the decision, and wait until
        /// the UI is told. For when the thread asks for no other soon.
        fn feed_until_repaint(&self, reading: GpuReading) {
            self.readings.send(reading).unwrap();
            self.repaints
                .recv_timeout(PATIENCE)
                .expect("the UI is woken");
        }

        fn repaints(&self) -> usize {
            self.repaints.len()
        }
    }

    #[test]
    fn only_a_new_decision_repaints() {
        let fixture = Fixture::new(Duration::ZERO);
        fixture.wait_until_asked();
        for _ in 0..5 {
            fixture.feed(reading(20));
        }
        assert_eq!(fixture.controller.decision(), Decision::Gpu);
        assert_eq!(fixture.repaints(), 0);

        for _ in 0..5 {
            fixture.feed(reading(0));
        }
        assert_eq!(fixture.controller.decision(), SHORT);
        assert_eq!(fixture.repaints(), 1);

        // Free again, but not for long enough.
        fixture.controller.report(Event::FocusChanged(true));
        fixture.controller.report(Event::Switched(DrawDevice::Cpu));
        fixture.feed(reading(20));
        assert_eq!(fixture.controller.decision(), SHORT);
        assert_eq!(fixture.repaints(), 1);
    }

    /// Neither a frame nor an event reports anything here.
    #[test]
    fn a_window_that_is_left_alone_wakes_the_ui_to_give_its_vram_back() {
        let fixture = Fixture::new(Duration::ZERO);
        fixture.wait_until_asked();
        fixture.feed(reading(20));
        assert_eq!(fixture.controller.decision(), Decision::Gpu);
        assert_eq!(fixture.repaints(), 0);

        fixture.backdate(Duration::from_secs(30));
        fixture.feed_until_repaint(reading(20));

        assert_eq!(fixture.controller.decision(), BACKGROUND);
    }

    #[test]
    fn focus_after_a_stay_in_the_background_does_not_wait_for_the_interval() {
        for (free_gib, expected) in [(20, Decision::Gpu), (0, SHORT)] {
            let fixture = Fixture::new(NEVER);
            fixture.wait_until_asked();
            fixture.backdate(Duration::from_secs(30));
            fixture.feed_until_repaint(reading(20));
            assert_eq!(fixture.controller.decision(), BACKGROUND);

            fixture.controller.report(Event::FocusChanged(true));
            fixture.wait_until_asked();
            // The UI is also woken to show another reason to stay on the CPU.
            fixture.feed_until_repaint(reading(free_gib));

            assert_eq!(fixture.controller.decision(), expected);
        }
    }

    #[test]
    fn events_repaint_when_they_change_the_device() {
        let fixture = Fixture::new(Duration::ZERO);
        fixture.controller.report(Event::FocusChanged(true));
        assert_eq!(fixture.repaints(), 0);

        fixture.controller.report(Event::PresentFailed);
        assert_eq!(
            fixture.controller.decision(),
            Decision::Cpu(CpuReason::GpuUnusable)
        );
        fixture.controller.report(Event::PresentFailed);
        assert_eq!(fixture.repaints(), 1);
    }

    /// As the UI thread does when a repaint starts a frame at once.
    #[test]
    fn the_lock_is_free_while_repainting() {
        let slot = Arc::new(OnceLock::<Weak<Shared>>::new());
        let in_repaint = Arc::clone(&slot);
        let (seen, decisions) = flume::unbounded();
        let (release, held) = flume::bounded::<Infallible>(0);
        let controller = DrawController::start_with(
            RenderMode::Auto,
            Decision::Gpu,
            move || {
                let shared = in_repaint.get().unwrap().upgrade().unwrap();
                let decision = shared.state.try_lock().map(|state| state.policy.decision());
                seen.send(decision.ok()).unwrap();
            },
            NEVER,
            // Keeps the thread away from the lock.
            move || {
                let _ = held.recv();
                None
            },
        );
        slot.set(Arc::downgrade(&controller.shared)).unwrap();

        controller.report(Event::UploadOutOfMemory);

        assert_eq!(decisions.recv_timeout(PATIENCE), Ok(Some(SHORT)));
        drop(release);
    }

    #[test]
    fn dropping_the_controller_ends_the_thread_at_once() {
        let fixture = Fixture::new(NEVER);
        fixture.wait_until_asked();
        fixture.readings.send(reading(20)).unwrap();

        drop(fixture.controller);

        // Rather than after the interval.
        assert_eq!(
            fixture.asked.recv_timeout(PATIENCE),
            Err(flume::RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn a_driver_that_hangs_does_not_hold_up_the_drop() {
        let fixture = Fixture::new(Duration::ZERO);
        fixture.wait_until_asked();

        // The reading never comes.
        drop(fixture.controller);

        drop(fixture.readings);
        assert_eq!(
            fixture.asked.recv_timeout(PATIENCE),
            Err(flume::RecvTimeoutError::Disconnected)
        );
    }

    #[test]
    fn the_thread_ends_when_the_decision_is_final() {
        let fixture = Fixture::new(Duration::ZERO);
        fixture.wait_until_asked();
        fixture.feed(reading(0));
        fixture
            .controller
            .report(Event::SwitchFailed(DrawDevice::Cpu));
        assert_eq!(fixture.controller.decision(), Decision::Gpu);
        assert_eq!(fixture.repaints(), 2);

        fixture.readings.send(reading(0)).unwrap();
        assert_eq!(
            fixture.asked.recv_timeout(PATIENCE),
            Err(flume::RecvTimeoutError::Disconnected)
        );
        assert_eq!(fixture.controller.decision(), Decision::Gpu);
        assert_eq!(fixture.repaints(), 2);
    }

    #[test]
    fn a_card_that_cannot_be_read_leaves_the_events() {
        let controller =
            DrawController::start_with(RenderMode::Auto, Decision::Gpu, || {}, NEVER, || None);

        controller.report(Event::UploadOutOfMemory);

        assert_eq!(controller.decision(), SHORT);
    }

    #[test]
    fn fixed_modes_start_no_thread() {
        for (mode, expected) in [
            (RenderMode::Gpu, Decision::Gpu),
            (RenderMode::Cpu, Decision::Cpu(CpuReason::ChosenByUser)),
        ] {
            let controller = DrawController::start_with(
                mode,
                Decision::Gpu,
                || panic!("nothing changes"),
                Duration::ZERO,
                || panic!("nothing is opened"),
            );
            assert!(controller.thread_end.is_none());

            controller.report(Event::PresentFailed);
            assert_eq!(controller.decision(), expected);
        }
    }
}
