//! The memory that decodes may hold at once, shared by everything that decodes.

use std::{
    sync::{Arc, Condvar, Mutex, PoisonError},
    time::Duration,
};

pub(crate) struct DecodeMemoryBudget {
    capacity: usize,
    available: Mutex<usize>,
    ready: Condvar,
}

impl DecodeMemoryBudget {
    pub(crate) fn new(capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            capacity,
            available: Mutex::new(capacity),
            ready: Condvar::new(),
        })
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Let decodes that wait for memory notice at once that they were cancelled.
    pub(crate) fn wake_waiting(&self) {
        self.ready.notify_all();
    }

    #[cfg(test)]
    pub(crate) fn acquire(
        self: &Arc<Self>,
        requested: usize,
    ) -> Result<DecodeMemoryPermit, DecodeMemoryBudgetExceeded> {
        self.acquire_cancellable(requested, &|| false)
            .map(|permit| permit.expect("cancellation is disabled"))
    }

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
        let bytes = requested;
        let mut available = self
            .available
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while *available < bytes {
            if cancelled() {
                return Ok(None);
            }
            let (next, _) = self
                .ready
                .wait_timeout(available, Duration::from_millis(20))
                .unwrap_or_else(PoisonError::into_inner);
            available = next;
        }
        if cancelled() {
            return Ok(None);
        }
        *available -= bytes;
        Ok(Some(DecodeMemoryPermit {
            budget: Arc::clone(self),
            bytes,
        }))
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
}

impl Drop for DecodeMemoryPermit {
    fn drop(&mut self) {
        let mut available = self
            .budget
            .available
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *available = (*available)
            .saturating_add(self.bytes)
            .min(self.budget.capacity);
        self.budget.ready.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_memory_permits_restore_the_reserved_capacity() {
        let budget = DecodeMemoryBudget::new(100);
        let permit = budget.acquire(60).unwrap();
        assert_eq!(*budget.available.lock().unwrap(), 40);

        drop(permit);

        assert_eq!(*budget.available.lock().unwrap(), 100);
    }

    #[test]
    fn decode_memory_budget_rejects_oversized_reservations() {
        let budget = DecodeMemoryBudget::new(100);

        assert!(budget.acquire(101).is_err());
        assert_eq!(*budget.available.lock().unwrap(), 100);
    }

    #[test]
    fn decode_memory_wait_stops_when_work_is_cancelled() {
        let budget = DecodeMemoryBudget::new(100);
        let _all_memory = budget.acquire(100).unwrap();

        let permit = budget.acquire_cancellable(1, &|| true).unwrap();

        assert!(permit.is_none());
    }
}
