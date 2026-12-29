//! The work list between the UI and the decode workers.
//!
//! The UI states everything it wants decoded, most important first, and each
//! new list replaces what is still pending: a worker never starts on work the
//! user has moved past, and a free worker always takes the most important
//! job. Results wait here until the UI collects them.
//!
//! A key is in one place at a time: pending, being decoded, or decoded and
//! waiting for the UI. `submit` leaves the last two alone, so nothing is
//! decoded twice however often it is asked for.
//!
//! Some jobs are urgent: the user is looking at the place their result goes.
//! There may be workers that take only those, so that a machine is used to the
//! full while somebody waits, and not otherwise.

use std::{
    collections::{HashSet, VecDeque},
    hash::Hash,
    sync::{
        Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

/// Which jobs a worker takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Work {
    Any,
    Urgent,
}

pub(crate) struct DecodeQueue<K, J, R> {
    state: Mutex<State<K, J, R>>,
    /// Signalled when an idle worker may have something to take.
    ready: Condvar,
    /// The same for workers that take only urgent jobs. They sleep through
    /// everything else.
    urgent_ready: Condvar,
    is_urgent: fn(&J) -> bool,
    /// Bumped by `cancel`. Changes only while `state` is locked; a running
    /// decode reads it without the lock to notice that it was cancelled.
    epoch: AtomicU64,
    result_capacity: usize,
    result_size: fn(&R) -> usize,
}

struct State<K, J, R> {
    /// Most important first.
    pending: VecDeque<(K, J)>,
    /// Keys being decoded right now, including cancelled decodes that have
    /// not stopped yet.
    running: HashSet<K>,
    /// Keys taken since the last cancel whose result the UI has not collected.
    awaited: HashSet<K>,
    results: VecDeque<(K, R)>,
    closed: bool,
}

impl<K: Clone + Eq + Hash, J: Clone, R> DecodeQueue<K, J, R> {
    /// Workers stop taking jobs while results of `result_capacity` or more,
    /// measured by `result_size`, wait for the UI. That bounds the decoded images
    /// in memory to about those plus one per worker.
    pub(crate) fn new(
        result_capacity: usize,
        result_size: fn(&R) -> usize,
        is_urgent: fn(&J) -> bool,
    ) -> Self {
        Self {
            state: Mutex::new(State {
                pending: VecDeque::new(),
                running: HashSet::new(),
                awaited: HashSet::new(),
                results: VecDeque::new(),
                closed: false,
            }),
            ready: Condvar::new(),
            urgent_ready: Condvar::new(),
            is_urgent,
            epoch: AtomicU64::new(0),
            result_capacity,
            result_size,
        }
    }

    /// Replace everything pending with `wanted`: distinct keys, most
    /// important first. Keys already being decoded, or whose result waits,
    /// are not queued again.
    pub(crate) fn submit(&self, wanted: &[(K, J)]) {
        let mut state = self.lock();
        let State {
            pending, awaited, ..
        } = &mut *state;
        pending.clear();
        pending.extend(
            wanted
                .iter()
                .filter(|(key, _)| !awaited.contains(key))
                .cloned(),
        );
        self.wake_workers(&state);
    }

    /// Drop everything pending and every waiting result, and make running
    /// decodes stop early. Their keys can be requested again at once.
    pub(crate) fn cancel(&self) {
        let mut state = self.lock();
        self.epoch.fetch_add(1, Ordering::AcqRel);
        state.pending.clear();
        state.awaited.clear();
        let results = std::mem::take(&mut state.results);
        // Freeing decoded images can be slow, so let go of the lock first.
        drop(state);
        drop(results);
    }

    /// Cancel everything and send the workers home.
    pub(crate) fn close(&self) {
        self.cancel();
        self.lock().closed = true;
        self.ready.notify_all();
        self.urgent_ready.notify_all();
    }

    /// Wait for the most important job among `work`, or `None` once the queue
    /// is closed.
    pub(crate) fn take(&self, work: Work) -> Option<Claim<'_, K, J, R>> {
        let ready = match work {
            Work::Any => &self.ready,
            Work::Urgent => &self.urgent_ready,
        };
        let mut state = self.lock();
        loop {
            if state.closed {
                return None;
            }
            if let Some(claim) = self.claim(&mut state, work) {
                return Some(claim);
            }
            state = ready.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Wake the workers that may have something to take.
    fn wake_workers(&self, state: &State<K, J, R>) {
        if !state.pending.is_empty() {
            self.ready.notify_all();
        }
        if state.pending.iter().any(|(_, job)| (self.is_urgent)(job)) {
            self.urgent_ready.notify_all();
        }
    }

    fn claim(&self, state: &mut State<K, J, R>, work: Work) -> Option<Claim<'_, K, J, R>> {
        // Waiting here, not when delivering, leaves every finished result
        // where the UI can pick the one it needs first.
        if self.is_full(state) {
            return None;
        }
        // A pending key can still be running only if that decode was
        // cancelled; it becomes available as soon as the decode has stopped.
        let index = state.pending.iter().position(|(key, job)| {
            (work == Work::Any || (self.is_urgent)(job)) && !state.running.contains(key)
        })?;
        let (key, job) = state.pending.remove(index)?;
        state.running.insert(key.clone());
        state.awaited.insert(key.clone());
        Some(Claim {
            queue: self,
            key,
            job,
            epoch: self.epoch.load(Ordering::Acquire),
        })
    }

    fn is_full(&self, state: &State<K, J, R>) -> bool {
        let sizes = state.results.iter().map(|(_, r)| (self.result_size)(r));
        sizes.sum::<usize>() >= self.result_capacity
    }

    /// Collect a finished result: the first one `prefer` accepts, otherwise
    /// the oldest.
    pub(crate) fn next_result(&self, prefer: impl Fn(&K) -> bool) -> Option<(K, R)> {
        let mut state = self.lock();
        let index = state
            .results
            .iter()
            .position(|(key, _)| prefer(key))
            .unwrap_or(0);
        let was_full = self.is_full(&state);
        let (key, result) = state.results.remove(index)?;
        state.awaited.remove(&key);
        if was_full {
            self.wake_workers(&state);
        }
        Some((key, result))
    }

    /// How many results wait to be collected.
    pub(crate) fn result_count(&self) -> usize {
        self.lock().results.len()
    }

    fn lock(&self) -> MutexGuard<'_, State<K, J, R>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A job a worker has taken. Dropping it says the decode has stopped; without
/// a result, the key stays awaited until the next cancel, so a decode that
/// went wrong is not started over every frame.
pub(crate) struct Claim<'a, K: Clone + Eq + Hash, J: Clone, R> {
    queue: &'a DecodeQueue<K, J, R>,
    pub(crate) key: K,
    pub(crate) job: J,
    epoch: u64,
}

impl<K: Clone + Eq + Hash, J: Clone, R> Claim<'_, K, J, R> {
    pub(crate) fn is_cancelled(&self) -> bool {
        self.epoch != self.queue.epoch.load(Ordering::Acquire)
    }

    /// Hand the result to the UI. Returns false if the work was cancelled
    /// meanwhile, which discards the result.
    pub(crate) fn finish(self, result: R) -> bool {
        let mut state = self.queue.lock();
        let accepted = !self.is_cancelled();
        if accepted {
            state.results.push_back((self.key.clone(), result));
        }
        accepted
    }
}

impl<K: Clone + Eq + Hash, J: Clone, R> Drop for Claim<'_, K, J, R> {
    fn drop(&mut self) {
        let mut state = self.queue.lock();
        state.running.remove(&self.key);
        self.queue.wake_workers(&state);
    }
}

/// Lets tests stand in for the workers.
#[cfg(test)]
impl<K: Clone + Eq + Hash, J: Clone, R> DecodeQueue<K, J, R> {
    /// `take` without waiting.
    pub(crate) fn try_take(&self) -> Option<Claim<'_, K, J, R>> {
        self.claim(&mut self.lock(), Work::Any)
    }

    /// `take` without waiting, by a worker for urgent jobs.
    pub(crate) fn try_take_urgent(&self) -> Option<Claim<'_, K, J, R>> {
        self.claim(&mut self.lock(), Work::Urgent)
    }

    /// Deliver `key`'s result as if a worker had taken and finished it.
    pub(crate) fn complete(&self, key: K, result: R) {
        let mut state = self.lock();
        state.pending.retain(|(pending, _)| *pending != key);
        state.awaited.insert(key.clone());
        state.results.push_back((key, result));
    }

    pub(crate) fn pending(&self) -> Vec<(K, J)> {
        self.lock().pending.iter().cloned().collect()
    }

    /// Whether `key` is pending, being decoded or waiting to be collected.
    pub(crate) fn is_outstanding(&self, key: &K) -> bool {
        let state = self.lock();
        state.awaited.contains(key) || state.pending.iter().any(|(pending, _)| pending == key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::Arc, thread};

    type Queue = DecodeQueue<&'static str, u32, String>;

    fn queue() -> Queue {
        DecodeQueue::new(2, |_| 1, is_urgent)
    }

    /// The jobs here are numbers; these stand for urgent ones.
    const URGENT: u32 = 100;

    fn is_urgent(job: &u32) -> bool {
        *job >= URGENT
    }

    fn submit(queue: &Queue, keys: &[&'static str]) {
        let wanted: Vec<_> = keys.iter().map(|key| (*key, 0)).collect();
        queue.submit(&wanted);
    }

    fn pending(queue: &Queue) -> Vec<&'static str> {
        queue.pending().into_iter().map(|(key, _)| key).collect()
    }

    fn next(queue: &Queue) -> Option<&'static str> {
        queue.next_result(|_| false).map(|(key, _)| key)
    }

    #[test]
    fn a_new_list_replaces_pending_work_and_dropped_work_can_return() {
        let queue = queue();
        submit(&queue, &["a", "b", "c"]);
        submit(&queue, &["d"]);

        let claim = queue.try_take().unwrap();
        assert_eq!(claim.key, "d", "obsolete work is skipped");
        assert!(queue.try_take().is_none());

        submit(&queue, &["b"]);
        assert_eq!(queue.try_take().unwrap().key, "b");
        submit(&queue, &[]);
        assert!(queue.try_take().is_none());
    }

    #[test]
    fn a_free_worker_takes_the_job_that_is_most_important_now() {
        let queue = queue();
        submit(&queue, &["a", "b", "c"]);
        submit(&queue, &["c", "a", "b"]);

        let order: Vec<_> = std::iter::from_fn(|| queue.try_take())
            .map(|claim| claim.key)
            .collect();

        assert_eq!(order, ["c", "a", "b"]);
    }

    #[test]
    fn a_worker_for_urgent_jobs_takes_nothing_else() {
        let queue = DecodeQueue::<&str, u32, String>::new(8, |_| 1, is_urgent);
        queue.submit(&[("a", URGENT), ("b", 0), ("c", URGENT), ("d", 0)]);

        // The most important ones first, as for any worker.
        let first = queue.try_take_urgent().unwrap();
        assert_eq!(first.key, "a");
        let second = queue.try_take_urgent().unwrap();
        assert_eq!(second.key, "c");
        assert!(queue.try_take_urgent().is_none());
        assert_eq!(pending(&queue), ["b", "d"]);

        // What was urgent may no longer be, and the other way round.
        queue.submit(&[("d", URGENT), ("b", 0)]);
        assert_eq!(queue.try_take_urgent().unwrap().key, "d");
        assert!(queue.try_take_urgent().is_none());
        assert_eq!(queue.try_take().unwrap().key, "b");
    }

    #[test]
    fn a_job_is_handed_out_as_last_submitted() {
        let queue = queue();
        queue.submit(&[("a", 1)]);
        queue.submit(&[("a", 2)]);

        assert_eq!(queue.try_take().unwrap().job, 2);
    }

    #[test]
    fn a_key_is_not_queued_while_it_runs_or_its_result_waits() {
        let queue = queue();
        submit(&queue, &["a", "b"]);
        let claim = queue.try_take().unwrap();
        submit(&queue, &["a", "b"]);
        assert_eq!(pending(&queue), ["b"], "being decoded");

        assert!(claim.finish("done".to_owned()));
        submit(&queue, &["a", "b"]);
        assert_eq!(pending(&queue), ["b"], "waiting for the UI");

        assert_eq!(queue.next_result(|_| false), Some(("a", "done".to_owned())));
        submit(&queue, &["a", "b"]);
        assert_eq!(pending(&queue), ["a", "b"], "collected");
    }

    #[test]
    fn work_that_is_no_longer_wanted_still_delivers_once_started() {
        let queue = queue();
        submit(&queue, &["a"]);
        let claim = queue.try_take().unwrap();
        submit(&queue, &["b"]);

        assert!(!claim.is_cancelled());
        assert!(claim.finish(String::new()));
        assert_eq!(next(&queue), Some("a"));
    }

    #[test]
    fn cancelling_drops_pending_work_and_results_of_the_old_epoch() {
        let queue = queue();
        submit(&queue, &["a", "b", "c"]);
        assert!(queue.try_take().unwrap().finish(String::new()));
        let running = queue.try_take().unwrap();

        queue.cancel();

        assert!(running.is_cancelled());
        assert_eq!(queue.result_count(), 0);
        assert!(pending(&queue).is_empty());

        // The key can be asked for again, but not decoded until the old
        // decode of it has stopped; others need not wait.
        submit(&queue, &["b", "c"]);
        assert_eq!(pending(&queue), ["b", "c"]);
        assert_eq!(queue.try_take().unwrap().key, "c");
        assert!(queue.try_take().is_none());
        assert!(!running.finish("stale".to_owned()));
        assert_eq!(queue.result_count(), 0);
        assert_eq!(queue.try_take().unwrap().key, "b");
    }

    #[test]
    fn uncollected_results_hold_back_new_work() {
        let queue = queue();
        submit(&queue, &["a", "b", "c", "d"]);
        let first = queue.try_take().unwrap();
        let second = queue.try_take().unwrap();
        let third = queue.try_take().unwrap();
        // Work already started may still deliver without waiting.
        for claim in [first, second, third] {
            assert!(claim.finish(String::new()));
        }

        assert!(queue.try_take().is_none());
        assert_eq!(next(&queue), Some("a"));
        assert!(queue.try_take().is_none());
        assert_eq!(next(&queue), Some("b"));
        assert_eq!(queue.try_take().unwrap().key, "d");
    }

    #[test]
    fn results_count_by_their_size() {
        let queue = DecodeQueue::<&str, u32, String>::new(4, String::len, is_urgent);
        submit(&queue, &["a", "b", "c", "d"]);
        for result in ["", "xxx", "xxxxx"] {
            assert!(queue.try_take().unwrap().finish(result.to_owned()));
        }

        assert!(queue.try_take().is_none());
        assert_eq!(next(&queue), Some("a"));
        assert_eq!(next(&queue), Some("b"));
        assert!(queue.try_take().is_none(), "one of any size fits");
        assert_eq!(next(&queue), Some("c"));
        assert_eq!(queue.try_take().unwrap().key, "d");
    }

    #[test]
    fn the_preferred_result_is_collected_before_older_ones() {
        let queue = queue();
        for key in ["a", "b", "c"] {
            queue.complete(key, String::new());
        }

        let preferred = queue.next_result(|key| *key == "c").unwrap().0;

        assert_eq!(preferred, "c");
        assert_eq!(next(&queue), Some("a"));
        assert_eq!(next(&queue), Some("b"));
        assert_eq!(next(&queue), None);
    }

    #[test]
    fn a_decode_without_a_result_is_not_repeated_until_the_next_cancel() {
        let queue = queue();
        submit(&queue, &["a"]);
        drop(queue.try_take().unwrap());

        submit(&queue, &["a"]);
        assert!(queue.try_take().is_none());

        queue.cancel();
        submit(&queue, &["a"]);
        assert!(queue.try_take().is_some());
    }

    /// Whichever comes first, the wait or the event it waits for, these pass
    /// only if no wake-up is lost; a lost one hangs instead of failing at
    /// random.
    #[test]
    fn waiting_workers_wake_for_work_room_and_close() {
        let queue = Arc::new(DecodeQueue::<&str, u32, String>::new(1, |_| 1, is_urgent));
        let worker = |queue: &Arc<Queue>, work: Work| {
            let queue = Arc::clone(queue);
            thread::spawn(move || {
                let claim = queue.take(work)?;
                let key = claim.key;
                claim.finish(String::new());
                Some(key)
            })
        };

        let waiting = worker(&queue, Work::Any);
        submit(&queue, &["a", "b"]);
        assert_eq!(waiting.join().unwrap(), Some("a"));

        let waiting = worker(&queue, Work::Any);
        assert_eq!(next(&queue), Some("a"), "makes room for the next result");
        assert_eq!(waiting.join().unwrap(), Some("b"));
        assert_eq!(next(&queue), Some("b"));

        submit(&queue, &["c"]);
        let stopping = queue.try_take().unwrap();
        queue.cancel();
        submit(&queue, &["c"]);
        let waiting = worker(&queue, Work::Any);
        drop(stopping);
        assert_eq!(waiting.join().unwrap(), Some("c"));
        assert_eq!(next(&queue), Some("c"));

        // A worker for urgent jobs sleeps through others.
        let waiting = worker(&queue, Work::Urgent);
        queue.submit(&[("d", 0)]);
        queue.submit(&[("d", 0), ("e", URGENT)]);
        assert_eq!(waiting.join().unwrap(), Some("e"));
        assert_eq!(next(&queue), Some("e"));

        let waiting = worker(&queue, Work::Urgent);
        queue.submit(&[]);
        let idle = worker(&queue, Work::Any);
        queue.close();
        assert_eq!(waiting.join().unwrap(), None);
        assert_eq!(idle.join().unwrap(), None);
    }
}
