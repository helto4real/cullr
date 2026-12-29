//! Decides when cullr draws its window on the CPU instead of the GPU.
//!
//! Another program, typically an LLM, can take the VRAM and keep the GPU busy
//! for as long as it answers. cullr then draws on the CPU, which gives its VRAM
//! back and keeps frames short, and returns once the GPU has been free a while.
//!
//! This is only the decision: readings and events go in with their time, the
//! wanted device comes out. See [`crate::draw_controller`] for what drives it.

use std::time::{Duration, Instant};

use eframe::DrawDevice;

use crate::{
    cli::RenderMode,
    vram::{LAUNCH_MIN_TOTAL_BYTES, PRESSURE_ENTER_FREE_BYTES},
};

/// Free VRAM cullr needs to return to the GPU: 700 MiB for its caches plus the
/// window's buffers, on top of [`PRESSURE_ENTER_FREE_BYTES`]. With 1 GiB, its
/// own caches would drive it out again. Half the VRAM is enough on a small card,
/// which may never have that much free.
const RETURN_FREE_BYTES: u64 = 1536 * 1024 * 1024;
/// From here on the GPU counts as busy. Another program at full load reads
/// 99-100 %, while cullr's own worst case, 4K60 video, reads 12-18 %.
const BUSY_ENTER_PERCENT: u8 = 90;
/// Up to here the GPU is free enough to return to. A program that keeps it busy
/// half the time reads 49-51 %, and frames then wait for few of its batches.
const BUSY_LEAVE_PERCENT: u8 = 50;
/// How long the GPU must stay busy before cullr leaves it. Loading a page or
/// starting a program is over sooner; an LLM's answer is not. Until then
/// frames only take as long as the other program's batches, 25-60 ms.
const BUSY_PERIOD: Duration = Duration::from_millis(1500);
/// How long the GPU must stay free before cullr returns, so that the pauses
/// between an LLM's answers do not cost a switch (43-62 ms) each time.
const CALM_PERIOD: Duration = Duration::from_secs(10);
/// The same without any readings, where only trying shows whether the GPU works
/// again. A failed try is a visible hitch.
const BLIND_CALM_PERIOD: Duration = Duration::from_secs(60);
/// Having to leave this soon after returning doubles the calm period.
const FLAP_WINDOW: Duration = Duration::from_secs(60);
/// The longest calm period doubling leads to.
const MAX_CALM_PERIOD: Duration = Duration::from_secs(120);
/// Readings further apart than this say nothing about the time between them.
/// They come every 500 ms and take 4 ms at worst.
const MAX_READING_GAP: Duration = Duration::from_secs(2);

/// Why the window should be drawn on the CPU: what made cullr leave the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CpuReason {
    VideoMemoryShort,
    GpuBusy,
    GpuUnusable,
    ChosenByUser,
}

/// What should draw the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    Gpu,
    Cpu(CpuReason),
}

impl Decision {
    pub(crate) fn device(self) -> DrawDevice {
        match self {
            Self::Gpu => DrawDevice::Gpu,
            Self::Cpu(_) => DrawDevice::Cpu,
        }
    }
}

/// The state of the whole graphics card, all programs included. What the driver
/// does not report is `None`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GpuReading {
    pub(crate) free_vram: Option<u64>,
    pub(crate) total_vram: Option<u64>,
    pub(crate) busy_percent: Option<u8>,
}

impl GpuReading {
    /// Free VRAM, if it says whether the GPU is full. Integrated GPUs have
    /// little of their own, nearly all in use, and borrow system memory.
    fn telling_free_vram(self) -> Option<u64> {
        self.free_vram
            .filter(|_| self.total_vram >= Some(LAUNCH_MIN_TOTAL_BYTES))
    }

    /// What speaks against returning to the GPU, if anything does.
    fn obstacle_to_return(self) -> Option<CpuReason> {
        let enough = self
            .total_vram
            .map_or(RETURN_FREE_BYTES, |total| RETURN_FREE_BYTES.min(total / 2));
        if self.telling_free_vram().is_some_and(|free| free < enough) {
            Some(CpuReason::VideoMemoryShort)
        } else if self
            .busy_percent
            .is_some_and(|busy| busy > BUSY_LEAVE_PERCENT)
        {
            Some(CpuReason::GpuBusy)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    /// A frame drawn by the GPU could not be shown.
    PresentFailed,
    /// The driver had no memory left for a texture.
    UploadOutOfMemory,
    FocusChanged(bool),
    /// The window is now drawn by this device, as wanted.
    Switched(DrawDevice),
    /// The window could not be handed to this device.
    SwitchFailed(DrawDevice),
}

/// A stretch of time in which nothing spoke against returning to the GPU.
#[derive(Clone, Copy, Debug)]
struct Calm {
    since: Instant,
    /// Whether readings showed a free GPU, or there were none.
    measured: bool,
}

#[derive(Debug)]
pub(crate) struct DrawPolicy {
    decision: Decision,
    /// The decision never changes again.
    settled: bool,
    focused: bool,
    last_reading: Option<Instant>,
    /// On the GPU: the first of the latest unbroken run of busy readings.
    busy_since: Option<Instant>,
    /// On the CPU: how long the GPU has looked free.
    calm: Option<Calm>,
    returned_at: Option<Instant>,
    /// How often the calm period has been doubled.
    doublings: u32,
}

impl DrawPolicy {
    /// `started_on` is what draws the window already; the fixed modes ignore
    /// it. The window counts as unfocused until an event says otherwise.
    pub(crate) fn new(mode: RenderMode, started_on: Decision, now: Instant) -> Self {
        let decision = match mode {
            RenderMode::Auto => started_on,
            RenderMode::Gpu => Decision::Gpu,
            RenderMode::Cpu => Decision::Cpu(CpuReason::ChosenByUser),
        };
        Self {
            decision,
            settled: mode != RenderMode::Auto,
            focused: false,
            last_reading: None,
            busy_since: None,
            calm: Some(Calm {
                since: now,
                measured: false,
            }),
            returned_at: None,
            doublings: 0,
        }
    }

    pub(crate) fn decision(&self) -> Decision {
        self.decision
    }

    /// Whether the decision is final, so that further readings are pointless.
    pub(crate) fn is_settled(&self) -> bool {
        self.settled
    }

    pub(crate) fn observe(&mut self, reading: GpuReading, now: Instant) {
        if self.settled {
            return;
        }
        let follows_last = self.has_fresh_reading(now);
        self.last_reading = Some(now);
        match self.decision {
            Decision::Gpu => self.observe_on_gpu(reading, follows_last, now),
            Decision::Cpu(_) => self.observe_on_cpu(reading, follows_last, now),
        }
    }

    pub(crate) fn handle(&mut self, event: Event, now: Instant) {
        if self.settled {
            return;
        }
        let on_gpu = self.decision == Decision::Gpu;
        match event {
            Event::PresentFailed if on_gpu => self.leave_gpu(CpuReason::GpuUnusable, now),
            Event::UploadOutOfMemory if on_gpu => {
                self.leave_gpu(CpuReason::VideoMemoryShort, now);
            }
            Event::FocusChanged(focused) => {
                self.focused = focused;
                self.return_if_due(now);
            }
            Event::Switched(DrawDevice::Gpu) if on_gpu => self.returned_at = Some(now),
            // Counts as leaving right after returning.
            Event::SwitchFailed(DrawDevice::Gpu) if on_gpu => {
                self.returned_at = Some(now);
                self.leave_gpu(CpuReason::GpuUnusable, now);
            }
            // What the CPU needs to draw does not appear while cullr runs.
            Event::SwitchFailed(DrawDevice::Cpu) => {
                self.decision = Decision::Gpu;
                self.settled = true;
            }
            // The rest is news from before the decision changed.
            Event::PresentFailed
            | Event::UploadOutOfMemory
            | Event::Switched(_)
            | Event::SwitchFailed(DrawDevice::Gpu) => {}
        }
    }

    fn observe_on_gpu(&mut self, reading: GpuReading, follows_last: bool, now: Instant) {
        let free_vram = reading.telling_free_vram();
        let is_busy = reading
            .busy_percent
            .is_some_and(|busy| busy >= BUSY_ENTER_PERCENT);
        self.busy_since = is_busy.then(|| self.busy_since.filter(|_| follows_last).unwrap_or(now));

        if free_vram.is_some_and(|free| free < PRESSURE_ENTER_FREE_BYTES) {
            self.leave_gpu(CpuReason::VideoMemoryShort, now);
        } else if self
            .busy_since
            .is_some_and(|since| now.saturating_duration_since(since) >= BUSY_PERIOD)
        {
            self.leave_gpu(CpuReason::GpuBusy, now);
        }
    }

    fn observe_on_cpu(&mut self, reading: GpuReading, follows_last: bool, now: Instant) {
        let is_calm = reading.obstacle_to_return().is_none();
        let measured = reading.telling_free_vram().is_some() || reading.busy_percent.is_some();
        self.calm = is_calm.then(|| {
            self.calm
                .filter(|calm| calm.measured == measured && (follows_last || !measured))
                .unwrap_or(Calm {
                    since: now,
                    measured,
                })
        });
        self.return_if_due(now);
    }

    fn return_if_due(&mut self, now: Instant) {
        let (Decision::Cpu(_), true, Some(calm)) = (self.decision, self.focused, self.calm) else {
            return;
        };
        let waited = now.saturating_duration_since(calm.since);
        if waited >= self.calm_period(calm.measured)
            && (!calm.measured || self.has_fresh_reading(now))
        {
            self.decision = Decision::Gpu;
            self.returned_at = Some(now);
            self.busy_since = None;
        }
    }

    fn leave_gpu(&mut self, reason: CpuReason, now: Instant) {
        let returned_recently = self
            .returned_at
            .is_some_and(|at| now.saturating_duration_since(at) < FLAP_WINDOW);
        self.doublings = if returned_recently {
            self.doublings.saturating_add(1)
        } else {
            0
        };
        self.decision = Decision::Cpu(reason);
        // Holds until the first reading, if there ever is one.
        self.calm = Some(Calm {
            since: now,
            measured: false,
        });
    }

    fn calm_period(&self, measured: bool) -> Duration {
        let shortest = if measured {
            CALM_PERIOD
        } else {
            BLIND_CALM_PERIOD
        };
        shortest
            .saturating_mul(2u32.saturating_pow(self.doublings))
            .min(MAX_CALM_PERIOD)
    }

    fn has_fresh_reading(&self, now: Instant) -> bool {
        self.last_reading
            .is_some_and(|last| now.saturating_duration_since(last) <= MAX_READING_GAP)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;
    /// As in `draw_controller`.
    const READING_INTERVAL: Duration = Duration::from_millis(500);

    const SHORT: Decision = Decision::Cpu(CpuReason::VideoMemoryShort);
    const BUSY: Decision = Decision::Cpu(CpuReason::GpuBusy);
    const UNUSABLE: Decision = Decision::Cpu(CpuReason::GpuUnusable);
    const GPU: Decision = Decision::Gpu;

    /// A 24 GiB card, unless `total_vram` is changed.
    fn reading(free_mib: u64, busy_percent: u8) -> GpuReading {
        GpuReading {
            free_vram: Some(free_mib * MIB),
            total_vram: Some(24 * 1024 * MIB),
            busy_percent: Some(busy_percent),
        }
    }

    fn free() -> GpuReading {
        reading(20_000, 10)
    }

    /// An idle 2 GiB card.
    fn two_gib_card(free_mib: u64) -> GpuReading {
        GpuReading {
            total_vram: Some(2048 * MIB),
            ..reading(free_mib, 0)
        }
    }

    fn answering() -> GpuReading {
        reading(4_000, 100)
    }

    fn integrated_gpu(free_mib: u64, busy_percent: u8) -> GpuReading {
        GpuReading {
            total_vram: Some(LAUNCH_MIN_TOTAL_BYTES - 1),
            ..reading(free_mib, busy_percent)
        }
    }

    fn only_load(busy_percent: u8) -> GpuReading {
        GpuReading {
            busy_percent: Some(busy_percent),
            ..NOTHING
        }
    }

    #[derive(Clone, Copy)]
    enum Step {
        /// The same reading every 500 ms for this many seconds, the first of
        /// them at once.
        Read(f64, GpuReading),
        /// This many seconds without readings.
        Wait(f64),
        Tell(Event),
    }
    use Step::{Read, Tell, Wait};

    const FOCUS: Step = Tell(Event::FocusChanged(true));
    const BLUR: Step = Tell(Event::FocusChanged(false));
    const NOTHING: GpuReading = GpuReading {
        free_vram: None,
        total_vram: None,
        busy_percent: None,
    };

    /// Runs the steps and returns every change of the decision, with the time
    /// it came in seconds.
    fn changes(mode: RenderMode, started_on: Decision, steps: &[Step]) -> Vec<(f64, Decision)> {
        let start = Instant::now();
        let mut now = start;
        let mut policy = DrawPolicy::new(mode, started_on, start);
        let mut last = policy.decision();
        let mut changes = Vec::new();
        let mut note = |policy: &DrawPolicy, now: Instant| {
            if policy.decision() != last {
                last = policy.decision();
                changes.push(((now - start).as_secs_f64(), last));
            }
        };
        for step in steps {
            match *step {
                Read(seconds, reading) => {
                    let end = now + Duration::from_secs_f64(seconds);
                    while now < end {
                        policy.observe(reading, now);
                        note(&policy, now);
                        now += READING_INTERVAL;
                    }
                }
                Wait(seconds) => now += Duration::from_secs_f64(seconds),
                Tell(event) => {
                    policy.handle(event, now);
                    note(&policy, now);
                }
            }
        }
        changes
    }

    type Case<'a> = (&'a str, &'a [Step], &'a [(f64, Decision)]);

    fn check(started_on: Decision, cases: &[Case]) {
        for (name, steps, expected) in cases {
            assert_eq!(
                changes(RenderMode::Auto, started_on, steps),
                *expected,
                "{name}"
            );
        }
    }

    #[test]
    fn leaves_the_gpu_when_it_is_full_or_stays_busy() {
        let enter_mib = PRESSURE_ENTER_FREE_BYTES / MIB;
        check(
            GPU,
            &[
                ("a free GPU", &[Read(60.0, free())], &[]),
                (
                    "cullr's own worst case",
                    &[Read(60.0, reading(enter_mib, 18))],
                    &[],
                ),
                (
                    "a model that fills the VRAM, seen at once and unfocused",
                    &[Read(5.0, free()), Read(5.0, reading(enter_mib - 1, 0))],
                    &[(5.0, SHORT)],
                ),
                (
                    "an answer that goes on",
                    &[Read(5.0, free()), Read(30.0, answering())],
                    &[(6.5, BUSY)],
                ),
                (
                    "a load just below full",
                    &[Read(60.0, reading(4_000, BUSY_ENTER_PERCENT - 1))],
                    &[],
                ),
                (
                    "a load just high enough",
                    &[Read(2.0, reading(4_000, BUSY_ENTER_PERCENT))],
                    &[(1.5, BUSY)],
                ),
                (
                    "bursts too short to matter",
                    &[
                        Read(1.5, answering()),
                        Read(0.5, free()),
                        Read(1.5, answering()),
                        Read(0.5, free()),
                        Read(1.5, answering()),
                    ],
                    &[],
                ),
                (
                    "a full VRAM is the reason even if the GPU is busy too",
                    &[Read(1.5, answering()), Read(5.0, reading(100, 100))],
                    &[(1.5, SHORT)],
                ),
                (
                    "busy before and after a gap is not busy throughout",
                    &[
                        Read(1.0, answering()),
                        Wait(10.0),
                        Read(1.5, answering()),
                        Read(5.0, free()),
                    ],
                    &[],
                ),
                (
                    "a reading without the load does not count as busy",
                    &[
                        Read(1.5, answering()),
                        Read(0.5, NOTHING),
                        Read(1.5, answering()),
                    ],
                    &[],
                ),
            ],
        );
    }

    #[test]
    fn leaves_the_gpu_at_once_when_drawing_fails() {
        check(
            GPU,
            &[
                (
                    "a frame that could not be shown",
                    &[Read(1.0, free()), Tell(Event::PresentFailed)],
                    &[(1.0, UNUSABLE)],
                ),
                (
                    "a texture without memory",
                    &[Read(1.0, free()), Tell(Event::UploadOutOfMemory)],
                    &[(1.0, SHORT)],
                ),
                (
                    "late news does not change the reason",
                    &[
                        Tell(Event::UploadOutOfMemory),
                        Tell(Event::PresentFailed),
                        Tell(Event::Switched(DrawDevice::Cpu)),
                        Tell(Event::PresentFailed),
                    ],
                    &[(0.0, SHORT)],
                ),
            ],
        );
    }

    #[test]
    fn returns_once_the_gpu_has_been_free_a_while() {
        let return_mib = RETURN_FREE_BYTES / MIB;
        check(
            BUSY,
            &[
                (
                    "free throughout",
                    &[FOCUS, Read(60.0, free())],
                    &[(10.0, GPU)],
                ),
                (
                    "just free enough",
                    &[FOCUS, Read(60.0, reading(return_mib, BUSY_LEAVE_PERCENT))],
                    &[(10.0, GPU)],
                ),
                (
                    "a model that stays loaded",
                    &[FOCUS, Read(600.0, reading(return_mib - 1, 0))],
                    &[],
                ),
                (
                    "a small card with half its VRAM free",
                    &[FOCUS, Read(60.0, two_gib_card(1024))],
                    &[(10.0, GPU)],
                ),
                (
                    "a small card with less than half its VRAM free",
                    &[FOCUS, Read(600.0, two_gib_card(1023))],
                    &[],
                ),
                (
                    "a load that never pauses",
                    &[FOCUS, Read(600.0, reading(20_000, BUSY_LEAVE_PERCENT + 1))],
                    &[],
                ),
                (
                    "an answer starts the wait over",
                    &[
                        FOCUS,
                        Read(9.5, free()),
                        Read(0.5, answering()),
                        Read(20.0, free()),
                    ],
                    &[(20.0, GPU)],
                ),
                (
                    "time without readings does not count",
                    &[FOCUS, Read(5.0, free()), Wait(30.0), Read(20.0, free())],
                    &[(45.0, GPU)],
                ),
                (
                    "a driver that goes quiet starts the wait over",
                    &[
                        FOCUS,
                        Read(9.5, free()),
                        Read(0.5, NOTHING),
                        Read(20.0, free()),
                    ],
                    &[(20.0, GPU)],
                ),
            ],
        );
    }

    #[test]
    fn returns_only_to_a_focused_window() {
        check(
            SHORT,
            &[
                ("never focused", &[Read(600.0, free())], &[]),
                (
                    "focused after the wait, between two readings",
                    &[Read(30.0, free()), Wait(0.25), FOCUS],
                    &[(30.25, GPU)],
                ),
                (
                    "focused during the wait",
                    &[Read(4.0, free()), FOCUS, Read(30.0, free())],
                    &[(10.0, GPU)],
                ),
                (
                    "focus lost before the wait is over",
                    &[FOCUS, Read(9.0, free()), BLUR, Read(30.0, free()), FOCUS],
                    &[(39.0, GPU)],
                ),
                (
                    "focused while the GPU is in use",
                    &[Read(30.0, free()), Read(0.5, answering()), FOCUS],
                    &[],
                ),
                (
                    "focused with only an old reading to go by",
                    &[Read(30.0, free()), Wait(30.0), FOCUS, Read(20.0, free())],
                    &[(70.0, GPU)],
                ),
            ],
        );
    }

    #[test]
    fn losing_the_focus_does_not_leave_the_gpu() {
        check(
            GPU,
            &[(
                "focus comes and goes",
                &[FOCUS, Read(5.0, free()), BLUR, Read(60.0, free())],
                &[],
            )],
        );
    }

    /// Leaving again within a minute of returning, over and over: the answer
    /// starts as soon as cullr is back.
    #[test]
    fn the_wait_doubles_while_cullr_is_driven_out_again() {
        let mut steps = vec![FOCUS];
        let mut expected = Vec::new();
        let mut now = 0.0;
        for wait in [10.0, 20.0, 40.0, 80.0, 120.0, 120.0] {
            // One more reading, as the calm starts with the first free one.
            steps.push(Read(wait + 0.5, free()));
            expected.push((now + wait, GPU));
            steps.push(Read(2.0, answering()));
            expected.push((now + wait + 2.0, BUSY));
            now += wait + 2.5;
        }
        check(BUSY, &[("flapping", &steps, &expected)]);
    }

    #[test]
    fn the_wait_is_short_again_after_a_longer_stay() {
        let round_trip = |stay: f64| {
            changes(
                RenderMode::Auto,
                BUSY,
                &[
                    FOCUS,
                    // Returns after 10 s, driven out at once.
                    Read(10.5, free()),
                    Tell(Event::UploadOutOfMemory),
                    // Returns after 20 s, driven out `stay` later.
                    Read(20.5, free()),
                    Wait(stay - 0.5),
                    Tell(Event::UploadOutOfMemory),
                    Read(100.0, free()),
                ],
            )
        };
        let last_wait = |changes: &[(f64, Decision)]| changes[4].0 - changes[3].0;

        assert_eq!(last_wait(&round_trip(59.5)), 40.0);
        assert_eq!(last_wait(&round_trip(60.0)), 10.0);
    }

    #[test]
    fn the_stay_counts_from_when_the_gpu_draws() {
        let steps = [
            FOCUS,
            Read(10.5, free()),
            // The window took its time to change over.
            Wait(29.5),
            Tell(Event::Switched(DrawDevice::Gpu)),
            Wait(50.0),
            Tell(Event::UploadOutOfMemory),
            Read(60.0, free()),
        ];
        check(
            BUSY,
            &[(
                "70 s wanted, 50 s drawn",
                &steps,
                &[(10.0, GPU), (90.0, SHORT), (110.0, GPU)],
            )],
        );
    }

    #[test]
    fn a_failed_return_waits_twice_as_long() {
        let failed = Tell(Event::SwitchFailed(DrawDevice::Gpu));
        check(
            BUSY,
            &[
                (
                    "with readings",
                    &[
                        FOCUS,
                        Read(10.5, free()),
                        failed,
                        Read(20.5, free()),
                        failed,
                        Read(60.0, free()),
                    ],
                    &[
                        (10.0, GPU),
                        (10.5, UNUSABLE),
                        (30.5, GPU),
                        (31.0, UNUSABLE),
                        (71.0, GPU),
                    ],
                ),
                (
                    "even if the attempt took long",
                    &[
                        FOCUS,
                        Read(10.5, free()),
                        Wait(89.5),
                        failed,
                        Read(60.0, free()),
                    ],
                    &[(10.0, GPU), (100.0, UNUSABLE), (120.0, GPU)],
                ),
                (
                    "once per attempt, even if the decision changed meanwhile",
                    &[
                        FOCUS,
                        Read(10.5, free()),
                        Read(0.5, reading(100, 0)),
                        failed,
                        Read(60.0, free()),
                    ],
                    &[(10.0, GPU), (10.5, SHORT), (31.0, GPU)],
                ),
            ],
        );
    }

    #[test]
    fn without_readings_the_gpu_is_tried_again_after_a_minute() {
        let failed = Tell(Event::SwitchFailed(DrawDevice::Gpu));
        check(
            GPU,
            &[
                ("nothing to go by", &[FOCUS, Read(600.0, NOTHING)], &[]),
                (
                    "with the same doubling",
                    &[
                        FOCUS,
                        Tell(Event::PresentFailed),
                        Read(60.5, NOTHING),
                        failed,
                        Read(120.5, NOTHING),
                        failed,
                        Read(120.5, NOTHING),
                    ],
                    &[
                        (0.0, UNUSABLE),
                        (60.0, GPU),
                        (60.5, UNUSABLE),
                        (180.5, GPU),
                        (181.0, UNUSABLE),
                        (301.0, GPU),
                    ],
                ),
                (
                    "only once focused",
                    &[Tell(Event::PresentFailed), Read(90.0, NOTHING), FOCUS],
                    &[(0.0, UNUSABLE), (90.0, GPU)],
                ),
                (
                    "without the reader's own pace mattering",
                    &[
                        FOCUS,
                        Tell(Event::PresentFailed),
                        Read(0.5, NOTHING),
                        Wait(61.0),
                        Read(0.5, NOTHING),
                    ],
                    &[(0.0, UNUSABLE), (61.5, GPU)],
                ),
            ],
        );
    }

    #[test]
    fn rules_without_their_input_are_left_out() {
        let only_memory = |free_mib| GpuReading {
            busy_percent: None,
            ..reading(free_mib, 0)
        };
        let no_total = GpuReading {
            total_vram: None,
            ..reading(10, 0)
        };
        check(
            GPU,
            &[
                (
                    "an integrated GPU is always nearly full, but can be busy",
                    &[
                        FOCUS,
                        Read(5.0, integrated_gpu(10, 0)),
                        Read(2.0, integrated_gpu(10, 100)),
                        Read(20.0, integrated_gpu(10, 0)),
                    ],
                    &[(6.5, BUSY), (17.0, GPU)],
                ),
                (
                    "a small dedicated card counts",
                    &[Read(
                        1.0,
                        GpuReading {
                            total_vram: Some(LAUNCH_MIN_TOTAL_BYTES),
                            ..reading(10, 0)
                        },
                    )],
                    &[(0.0, SHORT)],
                ),
                (
                    "memory without the load",
                    &[
                        FOCUS,
                        Read(5.0, only_memory(100)),
                        Read(20.0, only_memory(8_000)),
                    ],
                    &[(0.0, SHORT), (15.0, GPU)],
                ),
                (
                    "the load without memory",
                    &[FOCUS, Read(5.0, only_load(95)), Read(20.0, only_load(5))],
                    &[(1.5, BUSY), (15.0, GPU)],
                ),
                (
                    "free memory of an unknown whole",
                    &[Read(60.0, no_total)],
                    &[],
                ),
            ],
        );
    }

    #[test]
    fn a_failed_switch_to_the_cpu_is_not_asked_for_again() {
        check(
            GPU,
            &[(
                "every reason to leave",
                &[
                    FOCUS,
                    Read(5.0, reading(100, 100)),
                    Tell(Event::SwitchFailed(DrawDevice::Cpu)),
                    Read(60.0, reading(100, 100)),
                    Tell(Event::PresentFailed),
                    Tell(Event::UploadOutOfMemory),
                ],
                &[(0.0, SHORT), (5.0, GPU)],
            )],
        );

        let now = Instant::now();
        let mut policy = DrawPolicy::new(RenderMode::Auto, GPU, now);
        assert!(!policy.is_settled());
        policy.handle(Event::PresentFailed, now);
        policy.handle(Event::SwitchFailed(DrawDevice::Cpu), now);
        assert!(policy.is_settled());
    }

    #[test]
    fn fixed_modes_never_change() {
        let everything = [
            FOCUS,
            Read(30.0, reading(100, 100)),
            Tell(Event::PresentFailed),
            Tell(Event::UploadOutOfMemory),
            Tell(Event::SwitchFailed(DrawDevice::Cpu)),
            Tell(Event::SwitchFailed(DrawDevice::Gpu)),
            Read(300.0, free()),
        ];
        let chosen = Decision::Cpu(CpuReason::ChosenByUser);
        for (mode, expected) in [(RenderMode::Gpu, GPU), (RenderMode::Cpu, chosen)] {
            // Whatever drew the window first.
            for started_on in [GPU, UNUSABLE] {
                let policy = DrawPolicy::new(mode, started_on, Instant::now());
                assert_eq!(policy.decision(), expected);
                assert!(policy.is_settled());
                assert_eq!(changes(mode, started_on, &everything), []);
            }
        }
    }

    /// The whole story: a model loads, answers with pauses and is unloaded,
    /// while cullr sits in the background.
    #[test]
    fn an_llm_session_costs_one_switch_each_way() {
        let loaded = |busy| reading(2_000, busy);
        let mut steps = vec![FOCUS, Read(60.0, free()), BLUR];
        for _ in 0..10 {
            steps.extend([Read(8.0, loaded(100)), Read(15.0, loaded(5))]);
        }
        // 60 + 230 s: the user turns to cullr during the last pause.
        steps.extend([FOCUS, Read(20.0, free())]);
        check(GPU, &[("session", &steps, &[(61.5, BUSY), (290.0, GPU)])]);
    }
}
