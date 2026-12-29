//! The memory that decodes may hold at once, shared by everything that decodes.

use std::{
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    time::Duration,
};

/// How often a decode that waits for memory looks whether it was cancelled.
const CANCEL_CHECK: Duration = Duration::from_millis(20);

pub(crate) struct DecodeMemoryBudget {
    capacity: usize,
    used: Mutex<Used>,
    ready: Condvar,
}

#[derive(Default)]
struct Used {
    /// By decodes the user waits for, or soon may.
    foreground: usize,
    /// By decodes nobody asked for.
    background: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Share {
    Foreground,
    Background,
}

impl DecodeMemoryBudget {
    pub(crate) fn new(capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            capacity,
            used: Mutex::default(),
            ready: Condvar::new(),
        })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    #[cfg(test)]
    pub(crate) fn acquire(
        self: &Arc<Self>,
        requested: usize,
    ) -> Result<DecodeMemoryPermit, DecodeMemoryBudgetExceeded> {
        self.acquire_cancellable(requested, &|| false)
            .map(|permit| permit.expect("cancellation is disabled"))
    }

    /// Wait until `requested` bytes are free. `None` means the work was
    /// cancelled.
    ///
    /// What the background holds counts as free. It runs at a priority at which
    /// it may stand still for long, so waiting for it is out of the question.
    pub(crate) fn acquire_cancellable(
        self: &Arc<Self>,
        requested: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Option<DecodeMemoryPermit>, DecodeMemoryBudgetExceeded> {
        if requested == 0 || requested > self.capacity {
            return Err(DecodeMemoryBudgetExceeded {
                requested,
                capacity: self.capacity,
            });
        }
        Ok(self.wait_for(requested, Share::Foreground, cancelled))
    }

    /// Wait until `requested` bytes are free for work nobody asked for, or
    /// return `None` if it was cancelled. Decodes together exceed the budget by
    /// no more than what was reserved here, and only if foreground work starts
    /// meanwhile, so keep that a small part of it.
    pub(crate) fn acquire_background(
        self: &Arc<Self>,
        requested: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Option<DecodeMemoryPermit> {
        self.wait_for(requested, Share::Background, cancelled)
    }

    fn wait_for(
        self: &Arc<Self>,
        bytes: usize,
        share: Share,
        cancelled: &impl Fn() -> bool,
    ) -> Option<DecodeMemoryPermit> {
        let mut used = self.lock();
        loop {
            if cancelled() {
                return None;
            }
            let in_the_way = match share {
                Share::Foreground => used.foreground,
                Share::Background => used.foreground.saturating_add(used.background),
            };
            if bytes <= self.capacity.saturating_sub(in_the_way) {
                *used.of(share) += bytes;
                return Some(DecodeMemoryPermit {
                    budget: Arc::clone(self),
                    bytes,
                    share,
                });
            }
            (used, _) = self
                .ready
                .wait_timeout(used, CANCEL_CHECK)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Let decodes that wait for memory notice at once that they were cancelled.
    pub(crate) fn wake_waiting(&self) {
        self.ready.notify_all();
    }

    fn lock(&self) -> MutexGuard<'_, Used> {
        self.used.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Used {
    fn of(&mut self, share: Share) -> &mut usize {
        match share {
            Share::Foreground => &mut self.foreground,
            Share::Background => &mut self.background,
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("decode needs {requested} bytes but the shared budget is {capacity} bytes")]
pub(crate) struct DecodeMemoryBudgetExceeded {
    requested: usize,
    capacity: usize,
}

pub(crate) struct DecodeMemoryPermit {
    budget: Arc<DecodeMemoryBudget>,
    bytes: usize,
    share: Share,
}

impl Drop for DecodeMemoryPermit {
    fn drop(&mut self) {
        *self.budget.lock().of(self.share) -= self.bytes;
        self.budget.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn used(budget: &DecodeMemoryBudget) -> (usize, usize) {
        let used = budget.lock();
        (used.foreground, used.background)
    }

    #[test]
    fn permits_give_back_what_they_reserved() {
        let budget = DecodeMemoryBudget::new(100);
        let permit = budget.acquire(60).unwrap();
        let background = budget.acquire_background(10, &|| false).unwrap();
        assert_eq!(used(&budget), (60, 10));

        drop(permit);
        assert_eq!(used(&budget), (0, 10));
        drop(background);
        assert_eq!(used(&budget), (0, 0));
    }

    #[test]
    fn oversized_reservations_are_rejected() {
        let budget = DecodeMemoryBudget::new(100);

        assert!(budget.acquire(101).is_err());
        assert_eq!(used(&budget), (0, 0));
    }

    #[test]
    fn waiting_stops_when_work_is_cancelled() {
        let budget = DecodeMemoryBudget::new(100);
        let _all_memory = budget.acquire(100).unwrap();

        assert!(budget.acquire_cancellable(1, &|| true).unwrap().is_none());
        assert!(budget.acquire_background(1, &|| true).is_none());
    }

    #[test]
    fn the_foreground_never_waits_for_the_background() {
        let budget = DecodeMemoryBudget::new(100);
        let _background = budget.acquire_background(20, &|| false).unwrap();

        // This would hang if it waited.
        let _all_memory = budget.acquire(100).unwrap();
        assert_eq!(used(&budget), (100, 20));
    }

    #[test]
    fn the_background_waits_for_everybody() {
        let budget = DecodeMemoryBudget::new(100);
        // Cancelled at the second look, after it had to wait.
        let is_free = |bytes| {
            let looks = std::cell::Cell::new(0);
            let cancelled = || looks.replace(looks.get() + 1) > 0;
            budget.acquire_background(bytes, &cancelled).is_some()
        };
        let _foreground = budget.acquire(60).unwrap();
        let _background = budget.acquire_background(20, &|| false).unwrap();

        assert!(is_free(20));
        assert!(!is_free(21));
    }
}
