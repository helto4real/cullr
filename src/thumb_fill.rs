//! Decodes the thumbnails the store lacks, in the background.
//!
//! The decoding threads run at a priority at which any other program may keep
//! them from running at all, for as long as it likes and at any point. Whatever
//! such a thread holds at that moment is held just as long, so it must be nothing
//! the user waits for: no lock and no memory that foreground decodes share. Each
//! one therefore has an ordinary thread that fetches its work, reserves the memory
//! and stores the result. That one sleeps most of the time.

use std::{
    hash::Hash,
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, mpsc},
    thread,
};

use crate::{
    decode_budget::DecodeMemoryBudget,
    thread_priority::yield_to_everything,
    thumb_store::{FillJob, Filled, ThumbStore},
};

/// The part of the memory for decodes that the background may use.
const MEMORY_SHARE: usize = 8;
/// The most memory for one decode. Enough for a PNG with 30 megapixels or a 4K
/// video; larger files wait until the user gets to them.
const MAX_DECODE_BYTES: usize = 256 * 1024 * 1024;

/// How many files are decoded at once.
pub(crate) fn thread_count(available: Option<NonZeroUsize>) -> usize {
    available.map_or(1, |count| (count.get() / 4).clamp(1, 4))
}

/// The most memory one of `threads` decodes may take.
fn decode_limit(threads: usize, budget: usize) -> usize {
    (budget / MEMORY_SHARE / threads.max(1)).min(MAX_DECODE_BYTES)
}

/// Fill `store` with `threads` threads until it is closed. `decode` gets a file,
/// the most memory it may take, and whether it was cancelled.
pub(crate) fn start<K, D>(
    threads: usize,
    store: &Arc<ThumbStore<K>>,
    budget: &Arc<DecodeMemoryBudget>,
    decode: D,
) where
    K: Clone + Eq + Hash + Send + 'static,
    D: Fn(&K, usize, &dyn Fn() -> bool) -> Filled + Clone + Send + 'static,
{
    let limit = decode_limit(threads, budget.capacity());
    for number in 0..threads {
        let (store, budget, decode) = (Arc::clone(store), Arc::clone(budget), decode.clone());
        thread::spawn(move || {
            let decoder = Decoder::start(Arc::clone(&store), limit, decode);
            // Threads that cannot step aside take power from other programs, so
            // make do with one.
            if number > 0 && !decoder.yields {
                return;
            }
            run(&store, &budget, limit, &decoder);
        });
    }
}

/// Fetch work for a decoder and store what comes of it.
fn run<K: Clone + Eq + Hash>(
    store: &ThumbStore<K>,
    budget: &Arc<DecodeMemoryBudget>,
    limit: usize,
    decoder: &Decoder<K>,
) {
    while let Some(job) = store.next_missing() {
        let Some(_permit) = budget.acquire_background(limit, &|| store.is_cancelled(&job)) else {
            store.finish(job, Filled::Cancelled);
            continue;
        };
        let Some((job, filled)) = decoder.decode(job) else {
            return;
        };
        // Whoever drops the thumbnail later returns its memory to the heap of
        // the thread that allocated it, and has to wait if that one stands still
        // while it uses the heap. So keep a copy from this thread instead.
        let filled = match &filled {
            Filled::Thumb(thumb) => Filled::Thumb(thumb.clone()),
            Filled::GaveUp => Filled::GaveUp,
            Filled::Cancelled => Filled::Cancelled,
        };
        store.finish(job, filled);
    }
}

/// The thread that decodes.
struct Decoder<K> {
    jobs: mpsc::Sender<FillJob<K>>,
    /// Jobs come back with their results, so that this thread frees nothing that
    /// another one allocated.
    results: mpsc::Receiver<(FillJob<K>, Filled)>,
    yields: bool,
}

impl<K: Clone + Eq + Hash + Send + 'static> Decoder<K> {
    fn start<D>(store: Arc<ThumbStore<K>>, limit: usize, decode: D) -> Self
    where
        D: Fn(&K, usize, &dyn Fn() -> bool) -> Filled + Send + 'static,
    {
        let (jobs, job_receiver) = mpsc::channel::<FillJob<K>>();
        let (result_sender, results) = mpsc::channel();
        let (yields_sender, yields) = mpsc::channel();
        thread::spawn(move || {
            let _ = yields_sender.send(yield_to_everything());
            for job in job_receiver {
                // Reads a number, takes no lock.
                let cancelled = || store.is_cancelled(&job);
                let filled = catch_unwind(AssertUnwindSafe(|| decode(&job.key, limit, &cancelled)))
                    .unwrap_or(Filled::GaveUp);
                if result_sender.send((job, filled)).is_err() {
                    return;
                }
            }
        });
        Self {
            jobs,
            results,
            yields: yields.recv().unwrap_or(false),
        }
    }
}

impl<K> Decoder<K> {
    /// `None` if the thread is gone, which it never is.
    fn decode(&self, job: FillJob<K>) -> Option<(FillJob<K>, Filled)> {
        self.jobs.send(job).ok()?;
        self.results.recv().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thumb_store::Thumb;
    use std::time::{Duration, Instant};

    const MIB: usize = 1024 * 1024;

    fn thumb() -> Thumb {
        Thumb::pack(&image::RgbaImage::new(1, 1), (1, 1)).unwrap()
    }

    /// Wait for something that happens sooner or later, however busy the
    /// machine is.
    fn wait_until(what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(60);
        while !done() {
            assert!(Instant::now() < deadline, "{what}");
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_quarter_of_the_cores_fills_in_up_to_four() {
        let count = |cores| thread_count(NonZeroUsize::new(cores));
        assert_eq!([1, 4, 8, 12, 23].map(count), [1, 1, 2, 3, 4]);
        assert_eq!(thread_count(None), 1);
    }

    #[test]
    fn the_background_takes_a_small_part_of_the_memory() {
        for budget in [512 * MIB, 4096 * MIB, 65_536 * MIB] {
            for threads in 1..=4 {
                let limit = decode_limit(threads, budget);
                assert!(limit * threads <= budget / MEMORY_SHARE);
                assert!((16 * MIB..=MAX_DECODE_BYTES).contains(&limit));
            }
        }
    }

    #[test]
    fn everything_is_filled_in_even_if_a_decoder_panics() {
        let store = Arc::new(ThumbStore::new(MIB));
        let budget = DecodeMemoryBudget::new(MIB);
        start(3, &store, &budget, |key: &usize, limit, _| {
            assert_eq!(limit, MIB / MEMORY_SHARE / 3);
            assert_ne!(*key, 7, "a broken file");
            Filled::Thumb(thumb())
        });
        store.set_view((0..20).collect());
        store.look_at(5..6, true);

        wait_until("not everything was filled in", || {
            store.progress() == (20, 19)
        });
        assert!(store.get(&7).is_none());

        store.close();
        // Every thread holds the store for as long as it runs.
        wait_until("a thread is still running", || {
            Arc::strong_count(&store) == 1
        });
    }

    #[test]
    fn a_background_decode_that_stands_still_holds_up_nobody() {
        let store = Arc::new(ThumbStore::new(MIB));
        let budget = DecodeMemoryBudget::new(MIB);
        let (started_sender, started) = mpsc::channel();
        start(1, &store, &budget, move |_: &usize, _, cancelled| {
            started_sender.send(()).unwrap();
            while !cancelled() {
                thread::sleep(Duration::from_millis(1));
            }
            Filled::Cancelled
        });
        store.set_view((0..2).collect());
        store.look_at(0..1, true);
        started.recv().unwrap();

        // Any of these would hang if it waited for the background.
        let _all_memory = budget.acquire(MIB).unwrap();
        assert!(store.get(&0).is_none());
        store.insert(&0, thumb());
        assert!(store.get(&0).is_some());
        store.set_view((0..3).collect());
        store.look_at(1..2, false);
        store.leave_view();
        store.close();
    }
}
