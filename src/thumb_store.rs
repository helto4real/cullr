//! Compressed thumbnails of the whole collection, in memory.
//!
//! The textures of a few hundred thumbnails take as much memory as a grid should
//! have, so scrolling back would decode the files again. Here a thumbnail takes a
//! tenth of that, and unpacking one is far faster than decoding its file. Nothing
//! is ever written to disk.
//!
//! The store also knows the files of the view in their order, and which of them
//! are on screen. From that follow the two things that depend on distance: which
//! thumbnail the background decodes next, nearest first, and which ones make room
//! when memory is used up, farthest first. A thumbnail never makes room for one
//! that is farther away, so this comes to an end however many files there are.
//!
//! Every lock here is held only to look something up or move it. Even so, threads
//! that may stand still for long must not take it; see `thumb_fill`.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    hash::Hash,
    ops::Range,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result};
use image::{ExtendedColorType, ImageEncoder, ImageFormat, RgbaImage, codecs::qoi::QoiEncoder};
use indexmap::IndexSet;
use lru::LruCache;

use crate::decode::physical_memory_bytes;

const MIB: usize = 1024 * 1024;
const MIN_LIMIT_BYTES: usize = 64 * MIB;
/// Room for 15 000 or more thumbnails.
const MAX_LIMIT_BYTES: usize = 512 * MIB;
/// Together with colour in full resolution, this looks like the original.
const JPEG_QUALITY: i32 = 90;
/// Counted for each thumbnail on top of its pixels, for its key and its place in
/// the collections. Matters only when pictures are tiny.
const BOOKKEEPING_BYTES: usize = 512;

/// The memory the store may use: 1/64 of what the computer has, within bounds.
pub(crate) fn memory_limit() -> usize {
    memory_limit_for(physical_memory_bytes())
}

fn memory_limit_for(physical_memory_bytes: Option<u64>) -> usize {
    physical_memory_bytes
        .map_or(0, |bytes| usize::try_from(bytes / 64).unwrap_or(usize::MAX))
        .clamp(MIN_LIMIT_BYTES, MAX_LIMIT_BYTES)
}

/// A compressed thumbnail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Thumb {
    pixels: Pixels,
    source_size: (u32, u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Pixels {
    Jpeg(Box<[u8]>),
    /// For pictures with transparency, which JPEG does not have. Lossless and
    /// several times larger, but there are few of them.
    Qoi(Box<[u8]>),
}

impl Thumb {
    /// Compress `image`, made from a picture of `source_size` pixels.
    pub fn pack(image: &RgbaImage, source_size: (u32, u32)) -> Result<Self> {
        let (rgba, _) = image.as_raw().as_chunks::<4>();
        let is_opaque = rgba.iter().all(|pixel| pixel[3] == 255);
        let pixels = if is_opaque {
            Pixels::Jpeg(pack_jpeg(image)?.into())
        } else {
            let mut packed = Vec::new();
            QoiEncoder::new(&mut packed).write_image(
                image.as_raw(),
                image.width(),
                image.height(),
                ExtendedColorType::Rgba8,
            )?;
            Pixels::Qoi(packed.into())
        };
        Ok(Self {
            pixels,
            source_size,
        })
    }

    pub fn unpack(&self) -> Result<RgbaImage> {
        match &self.pixels {
            Pixels::Jpeg(packed) => unpack_jpeg(packed),
            Pixels::Qoi(packed) => {
                Ok(image::load_from_memory_with_format(packed, ImageFormat::Qoi)?.into_rgba8())
            }
        }
    }

    /// Size of the whole picture as displayed.
    pub fn source_size(&self) -> (u32, u32) {
        self.source_size
    }

    /// Size of the compressed pixels.
    pub fn packed_len(&self) -> usize {
        match &self.pixels {
            Pixels::Jpeg(packed) | Pixels::Qoi(packed) => packed.len(),
        }
    }

    fn bytes(&self) -> usize {
        self.packed_len() + BOOKKEEPING_BYTES
    }
}

fn pack_jpeg(image: &RgbaImage) -> Result<Vec<u8>> {
    let width = image.width() as usize;
    let mut compressor = turbojpeg::Compressor::new()?;
    compressor.set_quality(JPEG_QUALITY)?;
    compressor.set_subsamp(turbojpeg::Subsamp::None)?;
    Ok(compressor.compress_to_vec(turbojpeg::Image {
        pixels: image.as_raw().as_slice(),
        width,
        pitch: width * 4,
        height: image.height() as usize,
        format: turbojpeg::PixelFormat::RGBA,
    })?)
}

fn unpack_jpeg(packed: &[u8]) -> Result<RgbaImage> {
    let mut decompressor = turbojpeg::Decompressor::new()?;
    let header = decompressor.read_header(packed)?;
    let mut image = RgbaImage::new(u32::try_from(header.width)?, u32::try_from(header.height)?);
    decompressor
        .decompress(
            packed,
            turbojpeg::Image {
                pixels: &mut *image,
                width: header.width,
                pitch: header.width * 4,
                height: header.height,
                format: turbojpeg::PixelFormat::RGBA,
            },
        )
        .context("failed to unpack a stored thumbnail")?;
    Ok(image)
}

pub(crate) struct ThumbStore<K> {
    state: Mutex<State<K>>,
    /// Signalled when there may be something to fill in.
    ready: Condvar,
    /// Bumped to make fills that run now stop early.
    epoch: AtomicU64,
}

struct State<K> {
    /// The files of the view, in order.
    view: IndexSet<K>,
    /// The positions in `view` that are on screen.
    shown: Range<usize>,
    /// Thumbnails of the view, by position.
    near: BTreeMap<usize, Arc<Thumb>>,
    /// Positions in the view that the background could still fill in: without a
    /// thumbnail, not being filled in now, and not found to be impossible.
    missing: BTreeSet<usize>,
    /// Thumbnails of files outside the view. The user may return to them, but
    /// they are the first to make room.
    elsewhere: LruCache<K, Arc<Thumb>>,
    /// Being filled in right now.
    filling: HashSet<K>,
    /// Could not be decoded, or not in the background. Not tried again.
    given_up: HashSet<K>,
    /// Of all thumbnails, `near` and `elsewhere`.
    bytes: usize,
    max_bytes: usize,
    /// A thumbnail was decoded and then found no room. Others like it would not
    /// either, until the user moves.
    is_full: bool,
    may_fill: bool,
    closed: bool,
}

/// A file whose thumbnail is to be filled in. Give it back with
/// [`ThumbStore::finish`].
#[derive(Debug)]
pub(crate) struct FillJob<K> {
    pub(crate) key: K,
    epoch: u64,
}

/// What came of a [`FillJob`].
#[derive(Debug)]
pub(crate) enum Filled {
    Thumb(Thumb),
    /// It cannot be done in the background, or not at all.
    GaveUp,
    Cancelled,
}

impl<K: Clone + Eq + Hash> ThumbStore<K> {
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            state: Mutex::new(State {
                view: IndexSet::new(),
                shown: 0..0,
                near: BTreeMap::new(),
                missing: BTreeSet::new(),
                elsewhere: LruCache::unbounded(),
                filling: HashSet::new(),
                given_up: HashSet::new(),
                bytes: 0,
                max_bytes,
                is_full: false,
                may_fill: false,
                closed: false,
            }),
            ready: Condvar::new(),
            epoch: AtomicU64::new(0),
        }
    }

    pub(crate) fn get(&self, key: &K) -> Option<Arc<Thumb>> {
        let mut state = self.lock();
        match state.view.get_index_of(key) {
            Some(position) => state.near.get(&position).cloned(),
            None => state.elsewhere.get(key).cloned(),
        }
    }

    pub(crate) fn contains(&self, key: &K) -> bool {
        self.get(key).is_some()
    }

    /// Keep a thumbnail that was decoded for the user, if there is room or
    /// something less useful to drop.
    pub(crate) fn insert(&self, key: &K, thumb: Thumb) {
        self.lock().insert(key, thumb);
    }

    /// This file has no thumbnail, so do not try in the background.
    pub(crate) fn give_up(&self, key: &K) {
        self.lock().give_up(key);
    }

    /// State which files the view has, in order. Thumbnails of files that are no
    /// longer in it are dropped, because those were deleted or changed; before
    /// showing other files, call [`Self::leave_view`].
    pub(crate) fn set_view(&self, view: IndexSet<K>) {
        let mut state = self.lock();
        let old_view = std::mem::replace(&mut state.view, view);
        let mut dropped = Vec::new();
        for (old_position, thumb) in std::mem::take(&mut state.near) {
            match state.view.get_index_of(&old_view[old_position]) {
                Some(position) => {
                    state.near.insert(position, thumb);
                }
                None => {
                    state.bytes -= thumb.bytes();
                    dropped.push(thumb);
                }
            }
        }
        let State {
            view,
            near,
            missing,
            elsewhere,
            filling,
            given_up,
            ..
        } = &mut *state;
        let returned: Vec<K> = elsewhere
            .iter()
            .filter(|(key, _)| view.contains(*key))
            .map(|(key, _)| key.clone())
            .collect();
        for key in returned {
            if let (Some(position), Some(thumb)) = (view.get_index_of(&key), elsewhere.pop(&key)) {
                near.insert(position, thumb);
            }
        }
        given_up.retain(|key| view.contains(key));
        *missing = (0..view.len()).collect();
        missing.retain(|position| !near.contains_key(position));
        for key in filling.iter().chain(&*given_up) {
            if let Some(position) = view.get_index_of(key) {
                missing.remove(&position);
            }
        }
        state.is_full = false;
        self.ready.notify_all();
        // Freeing all this takes time, so let go of the lock first.
        drop(state);
        drop((old_view, dropped));
    }

    /// The view is about to show other files, or the same ones read again. Its
    /// thumbnails stay as long as there is room, and nothing is filled in until
    /// the next [`Self::set_view`].
    pub(crate) fn leave_view(&self) {
        self.interrupt_fill();
        let mut state = self.lock();
        let State {
            view,
            near,
            missing,
            elsewhere,
            ..
        } = &mut *state;
        missing.clear();
        let mut near = std::mem::take(near);
        for (position, key) in std::mem::take(view).into_iter().enumerate() {
            if let Some(thumb) = near.remove(&position) {
                elsewhere.put(key, thumb);
            }
        }
    }

    /// State which positions of the view are on screen, and whether the
    /// background may work: only while nothing the user waits for is pending.
    pub(crate) fn look_at(&self, shown: Range<usize>, may_fill: bool) {
        let mut state = self.lock();
        if state.shown == shown && state.may_fill == may_fill {
            return;
        }
        if state.shown != shown {
            state.shown = shown.start..shown.end.max(shown.start);
            state.is_full = false;
        }
        state.may_fill = may_fill;
        if may_fill {
            self.ready.notify_all();
        }
    }

    /// Stop filling in, also what is being decoded now, until the next
    /// [`Self::look_at`] allows it.
    pub(crate) fn interrupt_fill(&self) {
        let mut state = self.lock();
        state.may_fill = false;
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Send the background threads home.
    pub(crate) fn close(&self) {
        self.interrupt_fill();
        self.lock().closed = true;
        self.ready.notify_all();
    }

    /// Wait for the nearest file to fill in, or `None` once the store is closed.
    pub(crate) fn next_missing(&self) -> Option<FillJob<K>> {
        let mut state = self.lock();
        loop {
            if state.closed {
                return None;
            }
            if let Some(job) = self.claim_missing(&mut state) {
                return Some(job);
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn claim_missing(&self, state: &mut State<K>) -> Option<FillJob<K>> {
        if !state.may_fill {
            return None;
        }
        let position = state.nearest_missing()?;
        if !state.may_have_room(state.distance(position)) {
            return None;
        }
        state.missing.remove(&position);
        let key = state.view[position].clone();
        state.filling.insert(key.clone());
        Some(FillJob {
            key,
            epoch: self.epoch.load(Ordering::Acquire),
        })
    }

    /// Whether a fill should stop. Takes no lock.
    pub(crate) fn is_cancelled(&self, job: &FillJob<K>) -> bool {
        job.epoch != self.epoch.load(Ordering::Acquire)
    }

    pub(crate) fn finish(&self, job: FillJob<K>, filled: Filled) {
        let mut state = self.lock();
        state.filling.remove(&job.key);
        match filled {
            Filled::Thumb(thumb) => {
                if !state.insert(&job.key, thumb) {
                    state.is_full = true;
                    state.miss(&job.key);
                }
            }
            Filled::GaveUp => state.give_up(&job.key),
            Filled::Cancelled => state.miss(&job.key),
        }
        if !state.missing.is_empty() {
            self.ready.notify_all();
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<K>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<K: Clone + Eq + Hash> State<K> {
    /// How many files a position is away from the screen.
    fn distance(&self, position: usize) -> usize {
        if position < self.shown.start {
            self.shown.start - position
        } else {
            (position + 1).saturating_sub(self.shown.end)
        }
    }

    fn nearest_missing(&self) -> Option<usize> {
        let below = self.missing.range(self.shown.start..).next();
        let above = self.missing.range(..self.shown.start).next_back();
        [below, above]
            .into_iter()
            .flatten()
            .copied()
            .min_by_key(|position| self.distance(*position))
    }

    fn farthest_stored(&self) -> Option<usize> {
        let first = self.near.first_key_value();
        let last = self.near.last_key_value();
        [first, last]
            .into_iter()
            .flatten()
            .map(|(position, _)| *position)
            .max_by_key(|position| self.distance(*position))
    }

    /// Whether decoding a thumbnail at this distance is likely to be of use: it
    /// is not if there is no room for it afterwards.
    fn may_have_room(&self, distance: usize) -> bool {
        let count = self.near.len() + self.elsewhere.len();
        let typical = self.bytes.checked_div(count).unwrap_or(0);
        !self.is_full
            && (self.bytes + typical <= self.max_bytes
                || !self.elsewhere.is_empty()
                || self
                    .farthest_stored()
                    .is_some_and(|position| self.distance(position) > distance))
    }

    /// Returns false if there was no room.
    fn insert(&mut self, key: &K, thumb: Thumb) -> bool {
        let position = self.view.get_index_of(key);
        let is_stored = match position {
            Some(position) => self.near.contains_key(&position),
            None => self.elsewhere.contains(key),
        };
        if is_stored {
            return true;
        }
        let bytes = thumb.bytes();
        if !self.make_room(bytes, position.map(|position| self.distance(position))) {
            return false;
        }
        self.bytes += bytes;
        let thumb = Arc::new(thumb);
        if let Some(position) = position {
            self.missing.remove(&position);
            self.near.insert(position, thumb);
        } else {
            self.elsewhere.put(key.clone(), thumb);
        }
        true
    }

    /// Drop thumbnails until `bytes` more fit, but none that is as near as
    /// `distance`. A file outside the view has no distance and is farther away
    /// than any in it.
    fn make_room(&mut self, bytes: usize, distance: Option<usize>) -> bool {
        if bytes > self.max_bytes {
            return false;
        }
        while self.bytes + bytes > self.max_bytes {
            let dropped = if let Some((_, thumb)) = self.elsewhere.pop_lru() {
                thumb
            } else if let Some(position) = self.farthest_stored()
                && distance.is_some_and(|distance| self.distance(position) > distance)
                && let Some(thumb) = self.near.remove(&position)
            {
                self.missing.insert(position);
                thumb
            } else {
                return false;
            };
            self.bytes -= dropped.bytes();
        }
        true
    }

    fn give_up(&mut self, key: &K) {
        if let Some(position) = self.view.get_index_of(key) {
            self.missing.remove(&position);
        }
        self.given_up.insert(key.clone());
    }

    /// The thumbnail of `key` can be filled in later.
    fn miss(&mut self, key: &K) {
        if let Some(position) = self.view.get_index_of(key)
            && !self.near.contains_key(&position)
            && !self.given_up.contains(key)
        {
            self.missing.insert(position);
        }
    }
}

/// Lets tests stand in for the background threads.
#[cfg(test)]
impl<K: Clone + Eq + Hash> ThumbStore<K> {
    /// `next_missing` without waiting.
    pub(crate) fn try_next_missing(&self) -> Option<FillJob<K>> {
        self.claim_missing(&mut self.lock())
    }

    pub(crate) fn may_fill(&self) -> bool {
        self.lock().may_fill
    }

    /// The files in the view, and how many of them have a thumbnail.
    pub(crate) fn progress(&self) -> (usize, usize) {
        let state = self.lock();
        (state.view.len(), state.near.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;
    use std::thread;

    /// A thumbnail that counts for `bytes` bytes. It cannot be unpacked.
    fn thumb(bytes: usize) -> Thumb {
        Thumb {
            pixels: Pixels::Jpeg(vec![0; bytes - BOOKKEEPING_BYTES].into()),
            source_size: (1, 1),
        }
    }

    const SIZE: usize = 1000;

    /// A store with room for `count` thumbnails of `SIZE` bytes.
    fn store(count: usize) -> ThumbStore<usize> {
        ThumbStore::new(count * SIZE)
    }

    /// Fill in everything the store asks for, and return it in order.
    fn fill(store: &ThumbStore<usize>) -> Vec<usize> {
        let mut filled = Vec::new();
        while let Some(job) = store.try_next_missing() {
            filled.push(job.key);
            assert!(filled.len() < 1000, "the same files over and over");
            store.finish(job, Filled::Thumb(thumb(SIZE)));
        }
        filled
    }

    fn stored(store: &ThumbStore<usize>, keys: Range<usize>) -> Vec<usize> {
        keys.filter(|key| store.get(key).is_some()).collect()
    }

    fn check_bytes(store: &ThumbStore<usize>) {
        let state = store.lock();
        let near = state.near.values().map(|thumb| thumb.bytes());
        let elsewhere = state.elsewhere.iter().map(|(_, thumb)| thumb.bytes());
        assert_eq!(state.bytes, near.chain(elsewhere).sum::<usize>());
        assert!(state.bytes <= state.max_bytes);
    }

    fn photo(width: u32, height: u32) -> RgbaImage {
        RgbaImage::from_fn(width, height, |x, y| {
            let (red, green) = (x * 255 / width, y * 255 / height);
            Rgba([red as u8, green as u8, (255 - red) as u8, 255])
        })
    }

    #[test]
    fn an_opaque_thumbnail_looks_the_same_and_takes_little_memory() {
        // Sizes that are no multiple of a JPEG block must stay.
        for (width, height) in [(320, 213), (1, 1), (7, 320)] {
            let image = photo(width, height);

            let thumb = Thumb::pack(&image, (6000, 4000)).unwrap();
            let unpacked = thumb.unpack().unwrap();

            assert!(matches!(thumb.pixels, Pixels::Jpeg(_)));
            assert_eq!(thumb.source_size(), (6000, 4000));
            assert_eq!(unpacked.dimensions(), (width, height));
            let pairs = image.as_raw().iter().zip(unpacked.as_raw());
            let difference = pairs.map(|(a, b)| a.abs_diff(*b)).max().unwrap();
            assert!(difference <= 8, "{width}x{height}: {difference}");
            if width == 320 {
                assert!(thumb.packed_len() < image.as_raw().len() / 8);
            }
        }
    }

    #[test]
    fn transparency_is_kept_exactly() {
        let mut image = photo(100, 50);
        image.put_pixel(99, 49, Rgba([10, 20, 30, 0]));
        image.put_pixel(0, 0, Rgba([200, 100, 50, 128]));

        let thumb = Thumb::pack(&image, (100, 50)).unwrap();

        assert!(matches!(thumb.pixels, Pixels::Qoi(_)));
        assert!(thumb.unpack().unwrap() == image);
    }

    #[test]
    fn the_nearest_files_are_filled_in_first_on_both_sides() {
        let store = store(100);
        store.set_view((0..10).collect());
        store.look_at(4..6, true);

        assert_eq!(fill(&store), [4, 5, 6, 3, 7, 2, 8, 1, 9, 0]);
        assert!(store.try_next_missing().is_none());
        assert_eq!(store.progress(), (10, 10));
        check_bytes(&store);
    }

    #[test]
    fn filling_in_follows_the_user() {
        let store = store(100);
        store.set_view((0..100).collect());
        store.look_at(0..2, true);
        let first = store.try_next_missing().unwrap();
        assert_eq!(first.key, 0);

        store.look_at(50..52, true);

        assert_eq!(store.try_next_missing().unwrap().key, 50);
        assert!(!store.is_cancelled(&first), "what is under way is of use");
    }

    #[test]
    fn nothing_is_filled_in_while_the_user_waits_for_something() {
        let store = store(100);
        store.set_view((0..4).collect());
        store.look_at(0..2, false);
        assert!(store.try_next_missing().is_none());

        store.look_at(0..2, true);
        let job = store.try_next_missing().unwrap();
        store.look_at(0..2, false);
        assert!(store.try_next_missing().is_none());
        assert!(!store.is_cancelled(&job));

        // Losing focus also stops what is under way, which can be done later.
        store.look_at(0..2, true);
        store.interrupt_fill();
        assert!(store.is_cancelled(&job));
        assert!(store.try_next_missing().is_none());
        store.finish(job, Filled::Cancelled);
        store.look_at(0..2, true);
        assert_eq!(fill(&store), [0, 1, 2, 3]);
    }

    #[test]
    fn a_full_store_keeps_what_is_near_and_stops() {
        let store = store(5);
        store.set_view((0..100).collect());
        store.look_at(50..51, true);

        assert_eq!(fill(&store), [50, 51, 49, 52, 48]);
        assert!(store.try_next_missing().is_none());
        check_bytes(&store);

        // Thumbnails decoded for the user take the place of the farthest ones,
        // and are not dropped for others in turn.
        store.look_at(53..54, true);
        store.insert(&53, thumb(SIZE));
        assert_eq!(stored(&store, 0..100), [49, 50, 51, 52, 53]);
        store.insert(&10, thumb(SIZE));
        assert!(store.get(&10).is_none());

        assert_eq!(fill(&store), [54, 55]);
        assert_eq!(stored(&store, 0..100), [51, 52, 53, 54, 55]);
        check_bytes(&store);
    }

    #[test]
    fn a_thumbnail_that_turns_out_too_large_is_not_decoded_again() {
        let store = store(5);
        store.set_view((0..100).collect());
        store.look_at(0..1, true);
        for _ in 0..4 {
            let job = store.try_next_missing().unwrap();
            store.finish(job, Filled::Thumb(thumb(SIZE)));
        }

        // One more of the usual size would fit.
        let job = store.try_next_missing().unwrap();
        store.finish(job, Filled::Thumb(thumb(2 * SIZE)));

        assert!(store.try_next_missing().is_none());
        assert_eq!(stored(&store, 0..100), [0, 1, 2, 3]);
        store.look_at(1..2, true);
        assert_eq!(store.try_next_missing().unwrap().key, 4);
        check_bytes(&store);
    }

    #[test]
    fn a_thumbnail_larger_than_the_store_drops_nothing() {
        let store = store(3);
        store.set_view((0..3).collect());
        store.look_at(0..1, true);
        store.insert(&2, thumb(SIZE));

        store.insert(&0, thumb(4 * SIZE));

        assert_eq!(stored(&store, 0..3), [2]);
        check_bytes(&store);
    }

    #[test]
    fn a_file_that_cannot_be_decoded_is_tried_once() {
        let store = store(100);
        store.set_view((0..4).collect());
        store.look_at(0..1, true);
        // The user already saw that this one is broken.
        store.give_up(&2);
        let job = store.try_next_missing().unwrap();
        store.finish(job, Filled::GaveUp);

        assert_eq!(fill(&store), [1, 3]);

        // Another order or a new file does not change that.
        store.set_view([3, 2, 1, 0, 4].into_iter().collect());
        assert_eq!(fill(&store), [4]);
    }

    #[test]
    fn a_file_being_filled_in_can_be_decoded_for_the_user_at_the_same_time() {
        let store = store(100);
        store.set_view((0..2).collect());
        store.look_at(0..1, true);
        let job = store.try_next_missing().unwrap();
        assert_eq!(job.key, 0);

        store.insert(&0, thumb(SIZE));
        assert!(store.get(&0).is_some(), "nobody waited for the background");
        store.finish(job, Filled::Thumb(thumb(SIZE)));

        assert_eq!(store.progress(), (2, 1));
        assert_eq!(fill(&store), [1]);
        check_bytes(&store);
    }

    #[test]
    fn thumbnails_follow_their_files_and_leave_with_them() {
        let store = store(100);
        store.set_view((0..6).collect());
        store.look_at(0..1, true);
        fill(&store);

        // Sorted the other way, 4 deleted and 9 added.
        store.set_view([9, 5, 3, 2, 1, 0].into_iter().collect());
        store.look_at(0..1, true);

        assert_eq!(stored(&store, 0..10), [0, 1, 2, 3, 5]);
        check_bytes(&store);
        assert_eq!(fill(&store), [9]);
        // Not kept in case it returns: a changed file has another key.
        store.set_view((0..6).collect());
        assert_eq!(fill(&store), [4]);
    }

    #[test]
    fn a_file_is_not_filled_in_twice_when_the_view_changes_meanwhile() {
        let store = store(100);
        store.set_view((0..3).collect());
        store.look_at(0..1, true);
        let job = store.try_next_missing().unwrap();

        store.set_view([2, 1, 0].into_iter().collect());
        assert_eq!(fill(&store), [2, 1]);
        store.finish(job, Filled::Thumb(thumb(SIZE)));

        assert_eq!(store.progress(), (3, 3));
    }

    #[test]
    fn another_view_keeps_old_thumbnails_only_while_there_is_room() {
        let store = store(5);
        store.set_view((0..4).collect());
        store.look_at(0..1, true);
        let running = store.try_next_missing().unwrap();
        assert_eq!(fill(&store), [1, 2, 3]);

        store.leave_view();
        assert!(store.is_cancelled(&running));
        store.finish(running, Filled::Cancelled);
        store.look_at(0..1, true);
        assert!(
            store.try_next_missing().is_none(),
            "the files are not known"
        );
        assert_eq!(stored(&store, 0..4), [1, 2, 3]);

        // Decoded for the user while the new files are still being found.
        store.insert(&10, thumb(SIZE));
        store.set_view((10..14).collect());
        assert_eq!(store.progress(), (4, 1));
        assert_eq!(fill(&store), [11, 12, 13]);
        assert_eq!(stored(&store, 0..4).len(), 1);
        check_bytes(&store);

        // Reading the same files again loses nothing.
        store.leave_view();
        store.set_view((10..14).collect());
        assert_eq!(store.progress(), (4, 4));
    }

    #[test]
    fn a_thumbnail_from_outside_the_view_displaces_none_in_it() {
        let store = store(3);
        store.set_view((0..3).collect());
        store.look_at(0..1, true);
        fill(&store);

        store.insert(&99, thumb(SIZE));

        assert_eq!(stored(&store, 0..100), [0, 1, 2]);
    }

    /// Whichever comes first, the wait or the event, these pass only if no
    /// wake-up is lost.
    #[test]
    fn waiting_threads_wake_for_work_and_close() {
        let store = Arc::new(store(100));
        let worker = || {
            let store = Arc::clone(&store);
            thread::spawn(move || store.next_missing().map(|job| job.key))
        };

        let waiting = worker();
        store.set_view((0..2).collect());
        store.look_at(0..1, true);
        assert_eq!(waiting.join().unwrap(), Some(0));

        store.look_at(0..1, false);
        let waiting = worker();
        store.look_at(0..1, true);
        assert_eq!(waiting.join().unwrap(), Some(1));

        let waiting = worker();
        store.close();
        assert_eq!(waiting.join().unwrap(), None);
    }

    #[test]
    fn the_limit_follows_the_memory_of_the_computer() {
        let gib = 1024 * 1024 * 1024;
        assert_eq!(memory_limit_for(None), MIN_LIMIT_BYTES);
        assert_eq!(memory_limit_for(Some(gib)), MIN_LIMIT_BYTES);
        assert_eq!(memory_limit_for(Some(16 * gib)), 256 * MIB);
        assert_eq!(memory_limit_for(Some(256 * gib)), MAX_LIMIT_BYTES);
    }
}
