use std::{
    cell::OnceCell,
    ffi::{CString, c_int},
    iter,
    num::NonZero,
    ops::ControlFlow,
    path::{Path, PathBuf},
    ptr::{from_ref, null_mut},
    slice,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context as AnyhowContext, Result, anyhow};
use eframe::egui;
use ffmpeg::{
    ChannelLayout, Packet, Rational, codec,
    codec::packet::{Ref as _, side_data::Type as PacketSideDataType},
    ffi::{AVCodecContext, AVFrame},
    format, frame, media,
    software::{
        resampling::context::Context as ResampleContext,
        scaling::{context::Context as ScaleContext, flag::Flags as ScaleFlags},
    },
    util::{
        format::{Pixel, sample},
        mathematics::rescale,
    },
};
use ffmpeg_next as ffmpeg;
use image::RgbaImage;
use rodio::buffer::SamplesBuffer;

use crate::{
    decode_size::DecodeSize,
    rotate::{rotate_clockwise, rotate_counter_clockwise},
};

static NEXT_PLAYBACK_ID: AtomicU64 = AtomicU64::new(1);
const MAX_RGBA_FRAME_BYTES: usize = 512 * 1024 * 1024;
/// Frame threading holds about one decoded frame per thread (25 MB for 4K
/// 10-bit) and delays the first frame by as many packets. On 4K60 clips 4, 8
/// and 16 threads took 2.6, 1.5 and 1.1 ms per H.264 frame and 5.5, 3.2 and
/// 2.4 ms per 10-bit HEVC frame, so 8 leave ample room below the 16.7 ms a
/// frame lasts, while 16 took 180-400 MB more for about a millisecond.
const MAX_PLAYBACK_DECODE_THREADS: usize = 8;

/// The longest the picture stands still before an overdue frame is shown.
const MAX_STILL_PICTURE: Duration = Duration::from_millis(100);
/// How long playback must be on time with skipped frames before the decoder
/// tries all of them again. A machine that only had to catch up, as after a
/// seek, soon decodes everything; one that is too slow gets a visible hitch
/// from each try, so the wait doubles after every one that fails.
const MIN_FULL_DECODE_WAIT: Duration = Duration::from_millis(250);
const MAX_FULL_DECODE_WAIT: Duration = Duration::from_secs(4);
/// A try that lasted this long did not fail; what follows is a new problem.
const STEADY_FULL_DECODE: Duration = Duration::from_secs(10);

pub struct PlaybackEvent {
    pub playback_id: u64,
    pub path: PathBuf,
    pub frame: Option<egui::ColorImage>,
    pub position: Option<Duration>,
    pub duration: Option<Duration>,
    pub ended: bool,
    pub error: Option<String>,
}

pub(crate) type RepaintSignal = Arc<dyn Fn() + Send + Sync>;

/// Bounded handoff for the active playback. Frames may be replaced, but
/// metadata and terminal events have independent slots.
#[derive(Clone, Default)]
pub struct PlaybackEvents(Arc<Mutex<PendingPlaybackEvents>>);

#[derive(Default)]
struct PendingPlaybackEvents {
    playback_id: u64,
    metadata: Option<PlaybackEvent>,
    frame: Option<PlaybackEvent>,
    terminal: Option<PlaybackEvent>,
}

impl PlaybackEvents {
    pub(crate) fn activate(&self, playback_id: u64) {
        let old = {
            let mut pending = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::replace(
                &mut *pending,
                PendingPlaybackEvents {
                    playback_id,
                    ..Default::default()
                },
            )
        };
        drop(old);
    }

    pub(crate) fn publish(&self, event: PlaybackEvent) -> bool {
        let replaced = {
            let mut pending = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if pending.playback_id != event.playback_id {
                return false;
            }
            let slot = if event.ended || event.error.is_some() {
                &mut pending.terminal
            } else if event.frame.is_some() {
                &mut pending.frame
            } else {
                &mut pending.metadata
            };
            slot.replace(event)
        };
        drop(replaced);
        true
    }

    pub fn drain(&self) -> Vec<PlaybackEvent> {
        let batch = {
            let mut pending = self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            [
                pending.metadata.take(),
                pending.frame.take(),
                pending.terminal.take(),
            ]
        };
        batch.into_iter().flatten().collect()
    }
}

#[derive(Clone)]
struct PlaybackEventSink {
    events: PlaybackEvents,
    request_repaint: RepaintSignal,
}

impl PlaybackEventSink {
    fn send(&self, event: PlaybackEvent) -> bool {
        if !self.events.publish(event) {
            return false;
        }
        (self.request_repaint)();
        true
    }
}

pub struct PlaybackHandle {
    id: u64,
    path: PathBuf,
    controls: Arc<PlaybackControls>,
}

struct PlaybackControls {
    stop: AtomicBool,
    paused: AtomicBool,
    muted: AtomicBool,
}

impl PlaybackHandle {
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn set_paused(&self, paused: bool) {
        self.controls.paused.store(paused, Ordering::SeqCst);
    }

    pub fn is_paused(&self) -> bool {
        self.controls.paused.load(Ordering::SeqCst)
    }

    pub fn set_muted(&self, muted: bool) {
        self.controls.muted.store(muted, Ordering::SeqCst);
    }

    pub fn stop(&self) {
        self.controls.stop.store(true, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub(crate) fn test_handle(path: PathBuf, paused: bool) -> Self {
        Self {
            id: NEXT_PLAYBACK_ID.fetch_add(1, Ordering::SeqCst),
            path,
            controls: Arc::new(PlaybackControls {
                stop: AtomicBool::new(false),
                paused: AtomicBool::new(paused),
                muted: AtomicBool::new(true),
            }),
        }
    }
}

impl Drop for PlaybackHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

struct VideoSetup {
    stream_index: usize,
    time_base: Rational,
    frame_duration: Duration,
    decoder: codec::decoder::Video,
    scaler: ScaleContext,
    rotation: VideoRotation,
}

/// What a decoder is opened for, which decides how many threads it gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecodePurpose {
    Playback,
    /// One frame. Many of these run in parallel already, and frame threading
    /// would only delay the frame.
    FirstFrame,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoRotation {
    None,
    Clockwise90,
    HalfTurn,
    CounterClockwise90,
}

struct PlaybackTimeline {
    start_at: Duration,
    playback_start: Instant,
    paused_total: Duration,
    first_pts: Option<Duration>,
    fallback_index: u64,
    sent_frames: u64,
    frame_duration: Duration,
    duration: Option<Duration>,
    /// When a frame was last shown, on the playback clock.
    last_shown: Option<Duration>,
    decode_load: DecodeLoad,
}

impl PlaybackTimeline {
    /// Time played: wall time since the start, without the pauses.
    fn clock(&self) -> Duration {
        self.playback_start
            .elapsed()
            .saturating_sub(self.paused_total)
    }
}

/// How much of the stream the decoder works through.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct DecodeLoad {
    /// Playback fell behind, so frames no other frame depends on are skipped.
    skips_frames: bool,
    /// On the playback clock: when a frame was last overdue while skipping
    /// frames, otherwise when decoding all of them began.
    since: Duration,
    /// How long playback must be on time before skipping ends.
    full_decode_wait: Duration,
}

impl DecodeLoad {
    fn discard(self) -> codec::discard::Discard {
        if self.skips_frames {
            codec::discard::Discard::NonReference
        } else {
            codec::discard::Discard::Default
        }
    }

    /// The load after a frame. `stuck` means dropping overdue frames did not
    /// keep the picture moving.
    fn after_frame(mut self, clock: Duration, on_time: bool, stuck: bool) -> Self {
        let lasted = clock.saturating_sub(self.since);
        if self.skips_frames {
            if !on_time {
                self.since = clock;
            } else if lasted >= self.full_decode_wait {
                self.skips_frames = false;
                self.since = clock;
            }
        } else if stuck {
            self.full_decode_wait = if lasted < STEADY_FULL_DECODE {
                (self.full_decode_wait * 2).clamp(MIN_FULL_DECODE_WAIT, MAX_FULL_DECODE_WAIT)
            } else {
                MIN_FULL_DECODE_WAIT
            };
            self.skips_frames = true;
            self.since = clock;
        }
        self
    }
}

#[derive(Debug, PartialEq, Eq)]
struct FramePace {
    show: bool,
    decode_load: DecodeLoad,
}

/// Whether to show a decoded frame, and how much to decode from here on.
///
/// Overdue frames are dropped so playback catches up with its clock, but a
/// machine that never catches up still shows one every `MAX_STILL_PICTURE`.
/// Needing that also means dropping was not enough, so the decoder skips
/// frames until playback has been on time for a while.
///
/// `clock` and `last_shown` are on the playback clock, and `lateness` is how
/// far `clock` is past the frame's own time.
fn pace_frame(
    clock: Duration,
    lateness: Duration,
    frame_duration: Duration,
    last_shown: Option<Duration>,
    decode_load: DecodeLoad,
) -> FramePace {
    let on_time = lateness <= frame_duration;
    let stands_still =
        last_shown.is_some_and(|shown| clock.saturating_sub(shown) >= MAX_STILL_PICTURE);
    FramePace {
        show: on_time || stands_still || last_shown.is_none(),
        decode_load: decode_load.after_frame(clock, on_time, !on_time && stands_still),
    }
}

/// Decode the first video frame, capped so neither axis exceeds `cap` pixels.
pub fn decode_first_frame_rgba(path: &Path, cap: u32) -> Result<RgbaImage> {
    decode_first_frame(path, DecodeSize::Capped(cap))
}

pub fn decode_first_frame(path: &Path, size: DecodeSize) -> Result<RgbaImage> {
    let frame = decode_first_frame_rgba_reserving(path, size, &|| false, |_| Ok(Some(())))?
        .expect("video decode with cancellation disabled cannot be cancelled");
    Ok(frame.image)
}

/// Native-resolution frames a first-frame decode may hold at once: the
/// decoder's reference and reordering frames, and the source frame FFmpeg
/// retains while it produces the scaled RGBA frame.
const FIRST_FRAME_NATIVE_FRAMES: usize = 8;
/// RGBA-sized copies of the scaled frame: FFmpeg's output frame, the packed
/// image, a rotated copy, and the caller's texture conversion.
const FIRST_FRAME_RGBA_COPIES: usize = 4;

/// Peak bytes a first-frame decode may hold, given one native frame's size
/// and the scaled output's dimensions.
pub(crate) fn first_frame_decode_bytes(
    native_frame_bytes: usize,
    output_width: u32,
    output_height: u32,
) -> usize {
    let rgba = (output_width as usize)
        .saturating_mul(output_height as usize)
        .saturating_mul(4);
    native_frame_bytes
        .saturating_mul(FIRST_FRAME_NATIVE_FRAMES)
        .saturating_add(rgba.saturating_mul(FIRST_FRAME_RGBA_COPIES))
}

/// Bytes of one decoded frame in its native pixel format.
fn native_frame_bytes(format: Pixel, width: u32, height: u32) -> usize {
    let (Ok(c_width), Ok(c_height)) = (i32::try_from(width), i32::try_from(height)) else {
        return usize::MAX;
    };
    // SAFETY: av_image_get_buffer_size only computes a size from its
    // arguments and returns a negative error for invalid ones.
    let bytes =
        unsafe { ffmpeg::ffi::av_image_get_buffer_size(format.into(), c_width, c_height, 1) };
    usize::try_from(bytes)
        .ok()
        .filter(|bytes| *bytes > 0)
        // An unknown format: assume 16-bit 4:4:4 with alpha.
        .unwrap_or_else(|| {
            (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(8)
        })
}

/// The first frame of a video, with the permit that covers its memory.
pub(crate) struct FirstFrame<P> {
    pub(crate) image: RgbaImage,
    /// Display size at native resolution, before `image` was scaled down.
    pub(crate) source_size: (u32, u32),
    pub(crate) permit: P,
}

/// Decode the first video frame, reserving memory once the picture's size is
/// known rather than before the file is opened. `reserve` receives the peak
/// bytes the decode may hold and returns a permit that is handed back with
/// the frame, or `None` if cancelled while waiting. It is called again, after
/// the first permit is dropped, if the decode has to start over.
pub(crate) fn decode_first_frame_rgba_reserving<P>(
    path: &Path,
    size: DecodeSize,
    cancelled: &impl Fn() -> bool,
    reserve: impl Fn(usize) -> Result<Option<P>>,
) -> Result<Option<FirstFrame<P>>> {
    if cancelled() {
        return Ok(None);
    }
    ffmpeg::init().context("failed to initialize FFmpeg")?;
    if cancelled() {
        return Ok(None);
    }
    let failed_to_open = || format!("failed to open video {}", path.display());
    let mut input = open_container(path).with_context(failed_to_open)?;
    if let Some(stream_index) = stream_that_analysis_decodes(&input) {
        match decode_unanalysed(input, stream_index, size, cancelled, &reserve)? {
            ControlFlow::Break(frame) => return Ok(frame),
            // The analysis has to see the file from its first packet.
            ControlFlow::Continue(()) => {
                input = open_container(path).with_context(failed_to_open)?;
            }
        }
    }
    if cancelled() {
        return Ok(None);
    }
    analyse_streams(&mut input).with_context(failed_to_open)?;
    if cancelled() {
        return Ok(None);
    }
    decode_analysed(input, path, size, cancelled, reserve)
}

/// Decode the first frame of a file that `analyse_streams` has seen.
fn decode_analysed<P>(
    mut input: format::context::Input,
    path: &Path,
    size: DecodeSize,
    cancelled: &impl Fn() -> bool,
    reserve: impl FnOnce(usize) -> Result<Option<P>>,
) -> Result<Option<FirstFrame<P>>> {
    let mut setup = open_video_setup(&mut input, size, DecodePurpose::FirstFrame)?;
    let bytes = first_frame_decode_bytes(
        native_frame_bytes(
            setup.decoder.format(),
            setup.decoder.width(),
            setup.decoder.height(),
        ),
        setup.scaler.output().width,
        setup.scaler.output().height,
    );
    let Some(permit) = reserve(bytes)? else {
        return Ok(None);
    };

    let stream_index = setup.stream_index;
    let first = next_video_packet(&mut input, stream_index, cancelled);
    let next = next_video_packet(&mut input, stream_index, cancelled);
    if cancelled() {
        return Ok(None);
    }
    let mut decoded = None;
    if let Some(first) = &first
        && first_packet_stands_alone(first, next.as_ref())
    {
        decoded = drain_keyframe(&mut setup.decoder, first).filter(|frame| !frame.is_interlaced());
        if decoded.is_none() {
            // Start over as if nothing had been decoded.
            let stream = input
                .stream(stream_index)
                .ok_or(ffmpeg::Error::StreamNotFound)?;
            setup.decoder = open_video_decoder(&stream, DecodePurpose::FirstFrame)?;
        }
    }
    if decoded.is_none() {
        let packets = first.into_iter().chain(next);
        decoded = decode_in_order(
            &mut input,
            stream_index,
            &mut setup.decoder,
            packets,
            cancelled,
        )?;
    }
    if cancelled() {
        return Ok(None);
    }
    let Some(decoded) = decoded else {
        return Err(anyhow!("no decodable video frames in {}", path.display()));
    };

    let image = scale_video_frame(&mut setup.scaler, setup.rotation, &decoded)?;
    Ok((!cancelled()).then_some(FirstFrame {
        image,
        source_size: display_size(&setup.decoder, setup.rotation),
        permit,
    }))
}

/// Open a file and read its header, which `format::input` follows up with
/// `analyse_streams`.
fn open_container(path: &Path) -> Result<format::context::Input> {
    let path = path.to_str().context("the path is not valid UTF-8")?;
    let path = CString::new(path)?;
    let mut context = null_mut();
    // SAFETY: the path ends with a zero, and the null pointers ask FFmpeg to
    // allocate the context, to detect the format and to use no options.
    let status = unsafe {
        ffmpeg::ffi::avformat_open_input(&mut context, path.as_ptr(), null_mut(), null_mut())
    };
    if status < 0 {
        return Err(ffmpeg::Error::from(status).into());
    }
    // SAFETY: the context is open, and nothing else owns it.
    Ok(unsafe { format::context::Input::wrap(context) })
}

/// Let FFmpeg read packets, and decode them where that takes it, until it knows
/// the streams. The packets are kept for whoever reads the file next.
fn analyse_streams(input: &mut format::context::Input) -> Result<()> {
    // SAFETY: the context is open, and the null pointer means no options.
    let status = unsafe { ffmpeg::ffi::avformat_find_stream_info(input.as_mut_ptr(), null_mut()) };
    if status < 0 {
        return Err(ffmpeg::Error::from(status).into());
    }
    Ok(())
}

/// The video stream of a file that `analyse_streams` would decode at least one
/// whole frame of, if its result can be had without. For other codecs FFmpeg
/// reads the pixel format from a frame's header, which takes no time.
///
/// Choosing between several video streams, cover pictures included, takes the
/// analysis, as does a file whose streams turn up along the way.
fn stream_that_analysis_decodes(input: &format::context::Input) -> Option<usize> {
    // SAFETY: the context is open for as long as `input` is borrowed.
    let flags = unsafe { (*input.as_ptr()).ctx_flags };
    if flags & ffmpeg::ffi::AVFMTCTX_NOHEADER != 0 {
        return None;
    }
    let mut videos = input
        .streams()
        .filter(|stream| stream.parameters().medium() == media::Type::Video);
    let video = videos.next()?;
    let is_only_one = videos.next().is_none();
    let is_decoded = matches!(video.parameters().id(), codec::Id::H264 | codec::Id::VP9);
    (is_only_one && is_decoded).then(|| video.index())
}

/// Decode the first frame of a file that `analyse_streams` has not seen. What it
/// would find out is known from the frame itself once that is decoded, and just
/// before memory is allocated for it. `Continue` means that this file does need
/// the analysis.
fn decode_unanalysed<P>(
    mut input: format::context::Input,
    stream_index: usize,
    size: DecodeSize,
    cancelled: &impl Fn() -> bool,
    reserve: &impl Fn(usize) -> Result<Option<P>>,
) -> Result<ControlFlow<Option<FirstFrame<P>>>> {
    let needs_analysis = Ok(ControlFlow::Continue(()));
    let first = next_video_packet(&mut input, stream_index, cancelled);
    let next = next_video_packet(&mut input, stream_index, cancelled);
    if cancelled() {
        return Ok(ControlFlow::Break(None));
    }
    let Some(first) = first.filter(|first| first_packet_stands_alone(first, next.as_ref())) else {
        return needs_analysis;
    };
    let Some(stream) = input.stream(stream_index) else {
        return needs_analysis;
    };
    let rotation = stream_rotation(&stream);
    let Ok(mut decoder) = open_video_decoder(&stream, DecodePurpose::FirstFrame) else {
        return needs_analysis;
    };

    let reserved = OnceCell::new();
    let may_allocate = |context: &AVCodecContext, frame: &AVFrame| {
        let (width, height) = scaled_size(
            (context.width as u32, context.height as u32),
            context.sample_aspect_ratio.into(),
            rotation,
            size,
        );
        // The frame may be larger than what is shown of it.
        let native = native_frame_bytes(
            context.pix_fmt.into(),
            frame.width as u32,
            frame.height as u32,
        );
        let bytes = first_frame_decode_bytes(native, width, height);
        let (limit, permit) = reserved.get_or_init(|| (bytes, reserve(bytes)));
        bytes <= *limit && matches!(permit, Ok(Some(_)))
    };
    let mut decoded = with_allocation_check(&mut decoder, &may_allocate, |decoder| {
        drain_keyframe(decoder, &first)
    });
    if decoded.as_ref().is_some_and(|frame| frame.is_interlaced()) {
        // The next packet may complete the frame.
        let Ok(new) = open_video_decoder(&stream, DecodePurpose::FirstFrame) else {
            return needs_analysis;
        };
        decoder = new;
        let packets = iter::once(first).chain(next);
        decoded = with_allocation_check(&mut decoder, &may_allocate, |decoder| {
            decode_in_order(&mut input, stream_index, decoder, packets, cancelled)
        })
        .unwrap_or_default();
    }
    if cancelled() {
        return Ok(ControlFlow::Break(None));
    }
    let Some((_, permit)) = reserved.into_inner() else {
        return needs_analysis;
    };
    let Some(permit) = permit? else {
        return Ok(ControlFlow::Break(None));
    };
    let Some(decoded) = decoded else {
        return needs_analysis;
    };

    let image = rgba_scaler(&decoder, rotation, size)
        .and_then(|mut scaler| scale_video_frame(&mut scaler, rotation, &decoded));
    let Ok(image) = image else {
        return needs_analysis;
    };
    Ok(ControlFlow::Break((!cancelled()).then_some(FirstFrame {
        image,
        source_size: display_size(&decoder, rotation),
        permit,
    })))
}

/// Run `decode`, and let `may_allocate` refuse the memory for each picture. The
/// frame passed to it has a size but no data yet.
fn with_allocation_check<T>(
    decoder: &mut codec::decoder::Video,
    may_allocate: &dyn Fn(&AVCodecContext, &AVFrame) -> bool,
    decode: impl FnOnce(&mut codec::decoder::Video) -> T,
) -> T {
    unsafe extern "C" fn get_buffer(
        context: *mut AVCodecContext,
        frame: *mut AVFrame,
        flags: c_int,
    ) -> c_int {
        // SAFETY: FFmpeg passes a valid context and frame, and `opaque` points
        // to the reference below for as long as this function is installed.
        unsafe {
            let may_allocate = *(*context)
                .opaque
                .cast::<&dyn Fn(&AVCodecContext, &AVFrame) -> bool>();
            if may_allocate(&*context, &*frame) {
                ffmpeg::ffi::avcodec_default_get_buffer2(context, frame, flags)
            } else {
                ffmpeg::Error::Exit.into()
            }
        }
    }

    // SAFETY: both fields are the caller's to set at any time. First-frame
    // decoders have one thread, so FFmpeg calls the function from within
    // `decode` only, where `may_allocate` is alive.
    unsafe {
        let context = decoder.as_mut_ptr();
        (*context).opaque = from_ref(&may_allocate).cast_mut().cast();
        (*context).get_buffer2 = Some(get_buffer);
    }
    let result = decode(decoder);
    // SAFETY: as above. These are the values of a new context.
    unsafe {
        let context = decoder.as_mut_ptr();
        (*context).opaque = null_mut();
        (*context).get_buffer2 = Some(ffmpeg::ffi::avcodec_default_get_buffer2);
    }
    result
}

/// Decode packets, those already read first, until a frame comes out. `None` if
/// there is none, or when cancelled.
fn decode_in_order(
    input: &mut format::context::Input,
    stream_index: usize,
    decoder: &mut codec::decoder::Video,
    already_read: impl Iterator<Item = Packet>,
    cancelled: &impl Fn() -> bool,
) -> Result<Option<frame::Video>> {
    let rest = iter::from_fn(|| next_video_packet(input, stream_index, cancelled));
    for packet in already_read.chain(rest) {
        if cancelled() {
            return Ok(None);
        }
        decoder.send_packet(&packet)?;
        let decoded = receive_video_frame(decoder)?;
        if decoded.is_some() {
            return Ok(decoded);
        }
    }
    if cancelled() {
        return Ok(None);
    }
    decoder.send_eof()?;
    receive_video_frame(decoder)
}

/// The next packet of the video stream. `None` at the end of the file or when
/// cancelled.
fn next_video_packet(
    input: &mut format::context::Input,
    stream_index: usize,
    cancelled: &impl Fn() -> bool,
) -> Option<Packet> {
    for (stream, packet) in input.packets() {
        if cancelled() {
            return None;
        }
        if stream.index() == stream_index {
            return Some(packet);
        }
    }
    None
}

/// Whether the first packet of a video holds the first frame on display: a
/// keyframe that no later packet precedes. After an open GOP's keyframe come
/// frames shown before it, so the packet that follows tells. Without
/// timestamps there is no telling. A keyframe from before the point where a
/// trimmed clip starts is marked to be decoded but not shown.
fn first_packet_stands_alone(first: &Packet, next: Option<&Packet>) -> bool {
    // SAFETY: the packet is valid for the duration of the read.
    let flags = unsafe { (*first.as_ptr()).flags };
    first.is_key()
        && flags & ffmpeg::ffi::AV_PKT_FLAG_DISCARD == 0
        && next.is_none_or(|next| match (first.pts(), next.pts()) {
            (Some(first), Some(next)) => next > first,
            _ => false,
        })
}

/// Decode a video's first keyframe without waiting for the packets that the
/// decoder wants before it is sure of the display order. `None` if it takes
/// more than this packet. So may an interlaced frame: its second field can be in
/// the next packet, and FFmpeg fills in for a missing one.
fn drain_keyframe(decoder: &mut codec::decoder::Video, packet: &Packet) -> Option<frame::Video> {
    let mut frame = frame::Video::empty();
    // Errors are left to the ordinary decode, which reports them if they last.
    decoder.send_packet(packet).ok()?;
    decoder.send_eof().ok()?;
    decoder.receive_frame(&mut frame).ok()?;
    Some(frame)
}

/// Size of the video at native resolution, as displayed.
fn display_size(decoder: &codec::decoder::Video, rotation: VideoRotation) -> (u32, u32) {
    let native = (decoder.width(), decoder.height());
    displayed_size(native, decoder.aspect_ratio(), rotation)
}

fn displayed_size(
    (width, height): (u32, u32),
    aspect_ratio: Rational,
    rotation: VideoRotation,
) -> (u32, u32) {
    let (width, height) = capped_dimensions_with_aspect(width, height, u32::MAX, aspect_ratio);
    match rotation {
        VideoRotation::None | VideoRotation::HalfTurn => (width, height),
        VideoRotation::Clockwise90 | VideoRotation::CounterClockwise90 => (height, width),
    }
}

/// The size to scale a frame of `native` size to, before it is rotated.
fn scaled_size(
    native: (u32, u32),
    aspect_ratio: Rational,
    rotation: VideoRotation,
    size: DecodeSize,
) -> (u32, u32) {
    // The longest edge is the same before and after the rotation.
    let cap = size.best_edge(displayed_size(native, aspect_ratio, rotation));
    capped_dimensions_with_aspect(native.0, native.1, cap, aspect_ratio)
}

pub fn spawn_playback(
    path: PathBuf,
    cap: u32,
    muted: bool,
    start_at: Duration,
    paused: bool,
    events: PlaybackEvents,
) -> PlaybackHandle {
    spawn_playback_with_repaint(path, cap, muted, start_at, paused, events, Arc::new(|| {}))
}

pub(crate) fn spawn_playback_with_repaint(
    path: PathBuf,
    cap: u32,
    muted: bool,
    start_at: Duration,
    paused: bool,
    events: PlaybackEvents,
    request_repaint: RepaintSignal,
) -> PlaybackHandle {
    let id = NEXT_PLAYBACK_ID.fetch_add(1, Ordering::SeqCst);
    let controls = Arc::new(PlaybackControls {
        stop: AtomicBool::new(false),
        paused: AtomicBool::new(paused),
        muted: AtomicBool::new(muted),
    });
    let thread_controls = controls.clone();
    let thread_path = path.clone();
    events.activate(id);
    let event_sink = PlaybackEventSink {
        events,
        request_repaint,
    };
    thread::spawn(move || {
        if let Err(error) = run_video_playback(
            id,
            thread_path.clone(),
            cap,
            start_at,
            thread_controls,
            &event_sink,
        ) {
            let _ = event_sink.send(PlaybackEvent {
                playback_id: id,
                path: thread_path,
                frame: None,
                position: None,
                duration: None,
                ended: true,
                error: Some(format!("{error:#}")),
            });
        }
    });

    PlaybackHandle { id, path, controls }
}

fn run_video_playback(
    playback_id: u64,
    path: PathBuf,
    cap: u32,
    start_at: Duration,
    controls: Arc<PlaybackControls>,
    event_sink: &PlaybackEventSink,
) -> Result<()> {
    ffmpeg::init().context("failed to initialize FFmpeg")?;

    let mut input =
        format::input(&path).with_context(|| format!("failed to open video {}", path.display()))?;
    let duration = format_duration(input.duration());
    let _ = event_sink.send(PlaybackEvent {
        playback_id,
        path: path.clone(),
        frame: None,
        position: Some(start_at),
        duration,
        ended: false,
        error: None,
    });
    let mut setup = open_video_setup(&mut input, DecodeSize::Capped(cap), DecodePurpose::Playback)?;
    seek_input(&mut input, start_at).context("failed to seek video")?;
    setup.decoder.flush();
    spawn_audio_playback(path.clone(), controls.clone(), start_at);

    let mut timeline = PlaybackTimeline {
        start_at,
        playback_start: Instant::now(),
        paused_total: Duration::ZERO,
        first_pts: None,
        fallback_index: 0,
        sent_frames: 0,
        frame_duration: setup.frame_duration,
        duration,
        last_shown: None,
        decode_load: DecodeLoad::default(),
    };

    for (stream, packet) in input.packets() {
        if controls.stop.load(Ordering::SeqCst) {
            return Ok(());
        }
        if stream.index() != setup.stream_index {
            continue;
        }
        setup.decoder.send_packet(&packet)?;
        if !play_decoded_frames(
            playback_id,
            &path,
            &controls,
            event_sink,
            &mut setup,
            &mut timeline,
        )? {
            return Ok(());
        }
    }

    setup.decoder.send_eof()?;
    if !play_decoded_frames(
        playback_id,
        &path,
        &controls,
        event_sink,
        &mut setup,
        &mut timeline,
    )? {
        return Ok(());
    }

    controls.stop.store(true, Ordering::SeqCst);
    let _ = event_sink.send(PlaybackEvent {
        playback_id,
        path,
        frame: None,
        position: duration,
        duration,
        ended: true,
        error: None,
    });
    Ok(())
}

/// Play every frame the decoder has ready. `false` means playback stopped.
fn play_decoded_frames(
    playback_id: u64,
    path: &Path,
    controls: &Arc<PlaybackControls>,
    event_sink: &PlaybackEventSink,
    setup: &mut VideoSetup,
    timeline: &mut PlaybackTimeline,
) -> Result<bool> {
    while let Some(frame) = receive_decoded_video_frame(setup)? {
        if !send_playback_frame(
            playback_id,
            path,
            frame.timestamp,
            controls,
            event_sink,
            timeline,
            || scale_color_frame(setup, &frame.frame),
        )? {
            return Ok(false);
        }
        setup.decoder.skip_frame(timeline.decode_load.discard());
    }
    Ok(true)
}

fn send_playback_frame(
    playback_id: u64,
    path: &Path,
    timestamp: Option<Duration>,
    controls: &Arc<PlaybackControls>,
    event_sink: &PlaybackEventSink,
    timeline: &mut PlaybackTimeline,
    convert: impl FnOnce() -> Result<egui::ColorImage>,
) -> Result<bool> {
    let fallback_time =
        timeline.start_at + mul_duration(timeline.frame_duration, timeline.fallback_index);
    timeline.fallback_index += 1;
    let pts = timestamp.unwrap_or(fallback_time);
    if should_discard_seek_preroll(timestamp, timeline.start_at) {
        return Ok(true);
    }
    let base = *timeline.first_pts.get_or_insert(pts);
    let relative = pts.saturating_sub(base);

    let show_initial_paused_frame =
        timeline.sent_frames == 0 && controls.paused.load(Ordering::SeqCst);
    if !show_initial_paused_frame
        && !wait_until(
            timeline.playback_start,
            relative,
            controls,
            &mut timeline.paused_total,
        )
    {
        return Ok(false);
    }
    if timeline.sent_frames > 0 && controls.paused.load(Ordering::SeqCst) {
        return Ok(true);
    }

    if controls.stop.load(Ordering::SeqCst) {
        return Ok(false);
    }
    let clock = timeline.clock();
    let pace = pace_frame(
        clock,
        clock.saturating_sub(relative),
        timeline.frame_duration,
        timeline.last_shown,
        timeline.decode_load,
    );
    // Without timestamps a frame's time comes from counting frames, which
    // skipping some would break.
    if timestamp.is_some() {
        timeline.decode_load = pace.decode_load;
    }
    if !pace.show {
        return Ok(true);
    }
    let image = convert()?;
    if controls.stop.load(Ordering::SeqCst) {
        return Ok(false);
    }
    let event = PlaybackEvent {
        playback_id,
        path: path.to_path_buf(),
        frame: Some(image),
        position: Some(pts),
        duration: timeline.duration,
        ended: false,
        error: None,
    };
    if !event_sink.send(event) {
        return Ok(false);
    }
    timeline.sent_frames += 1;
    timeline.last_shown = Some(timeline.clock());
    Ok(true)
}

fn wait_until(
    playback_start: Instant,
    relative: Duration,
    controls: &Arc<PlaybackControls>,
    paused_total: &mut Duration,
) -> bool {
    loop {
        if controls.stop.load(Ordering::SeqCst) {
            return false;
        }
        wait_while_paused(controls, paused_total);
        let target = playback_start + *paused_total + relative;
        let now = Instant::now();
        if now >= target {
            return true;
        }
        thread::sleep((target - now).min(Duration::from_millis(8)));
    }
}

fn wait_while_paused(controls: &Arc<PlaybackControls>, paused_total: &mut Duration) {
    if !controls.paused.load(Ordering::SeqCst) {
        return;
    }
    let paused_at = Instant::now();
    while controls.paused.load(Ordering::SeqCst) && !controls.stop.load(Ordering::SeqCst) {
        thread::sleep(Duration::from_millis(20));
    }
    *paused_total += paused_at.elapsed();
}

fn playback_decode_threads(available: usize) -> usize {
    available.clamp(1, MAX_PLAYBACK_DECODE_THREADS)
}

fn open_video_decoder(
    stream: &format::stream::Stream<'_>,
    purpose: DecodePurpose,
) -> Result<codec::decoder::Video> {
    let mut context = codec::context::Context::from_parameters(stream.parameters())?;
    let threads = match purpose {
        DecodePurpose::Playback => {
            playback_decode_threads(thread::available_parallelism().map_or(1, NonZero::get))
        }
        DecodePurpose::FirstFrame => 1,
    };
    // Not `set_threading`: it also replaces `thread_type`, whose default lets
    // the codec choose between frame and slice threading.
    //
    // SAFETY: the context owns a valid AVCodecContext that is not open yet,
    // which is when FFmpeg reads `thread_count`.
    unsafe {
        (*context.as_mut_ptr()).thread_count = threads as i32;
    }
    Ok(context.decoder().video()?)
}

fn open_video_setup(
    input: &mut format::context::Input,
    size: DecodeSize,
    purpose: DecodePurpose,
) -> Result<VideoSetup> {
    let stream = input
        .streams()
        .best(media::Type::Video)
        .ok_or(ffmpeg::Error::StreamNotFound)?;
    let stream_index = stream.index();
    let time_base = stream.time_base();
    let frame_duration = rational_to_f64(stream.avg_frame_rate())
        .filter(|rate| *rate > 0.0)
        .map(|rate| Duration::from_secs_f64(1.0 / rate))
        .unwrap_or_else(|| Duration::from_secs_f64(1.0 / 30.0));
    let rotation = stream_rotation(&stream);
    let decoder = open_video_decoder(&stream, purpose)?;
    let scaler = rgba_scaler(&decoder, rotation, size)?;

    Ok(VideoSetup {
        stream_index,
        time_base,
        frame_duration,
        decoder,
        scaler,
        rotation,
    })
}

/// Scales what the decoder puts out to about `size`.
fn rgba_scaler(
    decoder: &codec::decoder::Video,
    rotation: VideoRotation,
    size: DecodeSize,
) -> Result<ScaleContext> {
    // A stream cut off from its headers can lack a format, and swscale aborts
    // the process when asked to convert from none.
    if decoder.format() == Pixel::None {
        return Err(anyhow!("unknown video pixel format"));
    }
    let native = (decoder.width(), decoder.height());
    let (width, height) = scaled_size(native, decoder.aspect_ratio(), rotation, size);
    checked_rgba_buffer_len(width as usize, height as usize)?;
    Ok(ScaleContext::get(
        decoder.format(),
        decoder.width(),
        decoder.height(),
        Pixel::RGBA,
        width,
        height,
        if size.is_detailed() {
            ScaleFlags::LANCZOS
        } else {
            ScaleFlags::BILINEAR
        },
    )?)
}

struct DecodedVideoFrame {
    frame: frame::Video,
    timestamp: Option<Duration>,
}

fn receive_decoded_video_frame(setup: &mut VideoSetup) -> Result<Option<DecodedVideoFrame>> {
    let decoded = receive_video_frame(&mut setup.decoder)?;
    Ok(decoded.map(|frame| DecodedVideoFrame {
        timestamp: frame
            .timestamp()
            .and_then(|value| timestamp_to_duration(value, setup.time_base)),
        frame,
    }))
}

fn receive_video_frame(decoder: &mut codec::decoder::Video) -> Result<Option<frame::Video>> {
    let mut frame = frame::Video::empty();
    match decoder.receive_frame(&mut frame) {
        Ok(()) => Ok(Some(frame)),
        Err(error) if decoder_needs_more_input(error) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn scale_video_frame(
    scaler: &mut ScaleContext,
    rotation: VideoRotation,
    decoded: &frame::Video,
) -> Result<RgbaImage> {
    let mut rgba_frame = frame::Video::empty();
    scaler.run(decoded, &mut rgba_frame)?;
    Ok(apply_video_rotation(
        rgba_image_from_frame(&rgba_frame)?,
        rotation,
    ))
}

fn scale_color_frame(setup: &mut VideoSetup, decoded: &frame::Video) -> Result<egui::ColorImage> {
    // Rotation needs a second image anyway, and swscale does not premultiply
    // alpha as egui expects, so both keep the path through an `RgbaImage`.
    if setup.rotation == VideoRotation::None && !has_alpha(decoded.format()) {
        return scale_opaque_color_frame(&mut setup.scaler, decoded);
    }
    let image = scale_video_frame(&mut setup.scaler, setup.rotation, decoded)?;
    Ok(egui::ColorImage::from_rgba_unmultiplied(
        [image.width() as usize, image.height() as usize],
        image.as_raw(),
    ))
}

/// Whether pixels of this format may be translucent. Palettes carry alpha too.
fn has_alpha(format: Pixel) -> bool {
    let flags = ffmpeg::ffi::AV_PIX_FMT_FLAG_ALPHA | ffmpeg::ffi::AV_PIX_FMT_FLAG_PAL;
    format.descriptor().is_none_or(|descriptor| {
        // SAFETY: descriptors point into FFmpeg's static format table.
        let format_flags = unsafe { (*descriptor.as_ptr()).flags };
        format_flags & flags as u64 != 0
    })
}

/// swscale's SIMD works on whole blocks of pixels, and older versions can
/// leave out the last partial block of a row when the stride has no room for
/// it. Rows are therefore padded to 32 bytes, as in FFmpeg's own frames.
const SCALE_STRIDE_PIXELS: usize = 8;
/// Room after the last row for a SIMD store that runs past it.
const SCALE_TAIL_PIXELS: usize = 64;

/// Scale a frame without alpha straight into egui's pixels: opaque RGBA is
/// already premultiplied, so no copy or conversion has to follow.
fn scale_opaque_color_frame(
    scaler: &mut ScaleContext,
    decoded: &frame::Video,
) -> Result<egui::ColorImage> {
    let input = *scaler.input();
    if (decoded.format(), decoded.width(), decoded.height())
        != (input.format, input.width, input.height)
    {
        return Err(ffmpeg::Error::InputChanged.into());
    }
    let (width, height) = (
        scaler.output().width as usize,
        scaler.output().height as usize,
    );
    checked_rgba_buffer_len(width, height)?;
    let stride = width.next_multiple_of(SCALE_STRIDE_PIXELS);
    let mut pixels = vec![egui::Color32::BLACK; stride * height + SCALE_TAIL_PIXELS];
    let row_bytes = i32::try_from(stride * size_of::<egui::Color32>())?;

    // SAFETY: the scaler and the frame are valid, and the frame has the format
    // and size the scaler reads. The scaler writes `height` rows of
    // `row_bytes` to the first plane only, as RGBA is packed; `pixels` holds
    // them all plus the tail, and any bytes are a valid Color32.
    let rows = unsafe {
        let source = decoded.as_ptr();
        let planes = [
            pixels.as_mut_ptr().cast::<u8>(),
            null_mut(),
            null_mut(),
            null_mut(),
        ];
        let strides = [row_bytes, 0, 0, 0];
        ffmpeg::ffi::sws_scale(
            scaler.as_mut_ptr(),
            (*source).data.as_ptr().cast(),
            (*source).linesize.as_ptr(),
            0,
            input.height as i32,
            planes.as_ptr(),
            strides.as_ptr(),
        )
    };
    if rows < 0 {
        return Err(ffmpeg::Error::from(rows)).context("failed to convert video frame");
    }
    if rows as usize != height {
        return Err(anyhow!("FFmpeg converted {rows} of {height} video rows"));
    }

    if stride != width {
        for row in 1..height {
            let start = row * stride;
            pixels.copy_within(start..start + width, row * width);
        }
    }
    pixels.truncate(width * height);
    Ok(egui::ColorImage {
        size: [width, height],
        pixels,
    })
}

fn stream_rotation(stream: &format::stream::Stream<'_>) -> VideoRotation {
    let Some(side_data) = stream
        .side_data()
        .find(|side_data| side_data.kind() == PacketSideDataType::DisplayMatrix)
    else {
        return VideoRotation::None;
    };
    let data = side_data.data();
    if data.len() < 9 * std::mem::size_of::<i32>() {
        return VideoRotation::None;
    }
    let counter_clockwise_degrees =
        unsafe { ffmpeg::ffi::av_display_rotation_get(data.as_ptr().cast::<i32>()) };
    video_rotation_from_counter_clockwise_degrees(counter_clockwise_degrees)
}

fn video_rotation_from_counter_clockwise_degrees(degrees: f64) -> VideoRotation {
    if !degrees.is_finite() {
        return VideoRotation::None;
    }
    match (degrees.round() as i32).rem_euclid(360) {
        45..=134 => VideoRotation::CounterClockwise90,
        135..=224 => VideoRotation::HalfTurn,
        225..=314 => VideoRotation::Clockwise90,
        _ => VideoRotation::None,
    }
}

fn apply_video_rotation(image: RgbaImage, rotation: VideoRotation) -> RgbaImage {
    match rotation {
        VideoRotation::None => image,
        VideoRotation::Clockwise90 => rotate_clockwise(&image),
        VideoRotation::HalfTurn => image::imageops::rotate180(&image),
        VideoRotation::CounterClockwise90 => rotate_counter_clockwise(&image),
    }
}

fn rgba_image_from_frame(frame: &frame::Video) -> Result<RgbaImage> {
    let width = frame.width() as usize;
    let height = frame.height() as usize;
    let stride = frame.stride(0);
    let row_len = width
        .checked_mul(4)
        .ok_or_else(|| anyhow!("video frame row is too wide"))?;
    let data = frame.data(0);
    let buffer_len = checked_rgba_buffer_len(width, height)?;
    let mut pixels = vec![0u8; buffer_len];
    for row in 0..height {
        let src_start = row * stride;
        let dst_start = row * row_len;
        pixels[dst_start..dst_start + row_len]
            .copy_from_slice(&data[src_start..src_start + row_len]);
    }
    RgbaImage::from_raw(width as u32, height as u32, pixels)
        .ok_or_else(|| anyhow!("FFmpeg produced an unexpected RGBA buffer"))
}

fn checked_rgba_buffer_len(width: usize, height: usize) -> Result<usize> {
    width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .filter(|bytes| *bytes <= MAX_RGBA_FRAME_BYTES)
        .ok_or_else(|| anyhow!("decoded video frame exceeds the 512 MiB safety limit"))
}

#[cfg(test)]
fn capped_dimensions(width: u32, height: u32, cap: u32) -> (u32, u32) {
    capped_dimensions_with_aspect(width, height, cap, Rational(1, 1))
}

fn capped_dimensions_with_aspect(
    width: u32,
    height: u32,
    cap: u32,
    sample_aspect_ratio: Rational,
) -> (u32, u32) {
    let width = width.max(1);
    let height = height.max(1);
    let Rational(numerator, denominator) = sample_aspect_ratio;
    let pixel_aspect = if numerator > 0 && denominator > 0 {
        numerator as f64 / denominator as f64
    } else {
        1.0
    };
    let display_width = width as f64 * pixel_aspect;
    let display_height = height as f64;
    let scale = if cap == u32::MAX {
        1.0
    } else {
        (cap as f64 / display_width.max(display_height)).min(1.0)
    };
    (
        ((display_width * scale).round() as u32).max(1),
        ((display_height * scale).round() as u32).max(1),
    )
}

fn rational_to_f64(value: Rational) -> Option<f64> {
    let Rational(num, den) = value;
    (num > 0 && den > 0).then_some(num as f64 / den as f64)
}

fn decoder_needs_more_input(error: ffmpeg::Error) -> bool {
    matches!(
        error,
        ffmpeg::Error::Other {
            errno: ffmpeg::error::EAGAIN
        } | ffmpeg::Error::Eof
    )
}

fn timestamp_to_duration(value: i64, time_base: Rational) -> Option<Duration> {
    let seconds = value as f64 * rational_to_f64(time_base)?;
    (seconds >= 0.0).then(|| Duration::from_secs_f64(seconds))
}

fn format_duration(value: i64) -> Option<Duration> {
    timestamp_to_duration(value, rescale::TIME_BASE).filter(|duration| !duration.is_zero())
}

fn duration_to_format_timestamp(duration: Duration) -> i64 {
    duration.as_micros().min(i64::MAX as u128) as i64
}

fn seek_input(input: &mut format::context::Input, start_at: Duration) -> Result<()> {
    if start_at.is_zero() {
        return Ok(());
    }
    let timestamp = duration_to_format_timestamp(start_at);
    input.seek(timestamp, ..timestamp)?;
    Ok(())
}

fn should_discard_seek_preroll(timestamp: Option<Duration>, start_at: Duration) -> bool {
    !start_at.is_zero() && timestamp.is_some_and(|timestamp| timestamp < start_at)
}

fn mul_duration(duration: Duration, count: u64) -> Duration {
    Duration::from_secs_f64(duration.as_secs_f64() * count as f64)
}

fn spawn_audio_playback(path: PathBuf, controls: Arc<PlaybackControls>, start_at: Duration) {
    thread::spawn(move || {
        if let Err(error) = run_audio_playback(&path, controls, start_at) {
            tracing::debug!(path = %path.display(), %error, "audio playback disabled");
        }
    });
}

fn run_audio_playback(
    path: &Path,
    controls: Arc<PlaybackControls>,
    start_at: Duration,
) -> Result<()> {
    let stream_handle = rodio::DeviceSinkBuilder::open_default_sink()
        .context("failed to open default audio output")?;
    let player = rodio::Player::connect_new(stream_handle.mixer());
    apply_audio_controls(&player, &controls);

    ffmpeg::init().context("failed to initialize FFmpeg")?;
    let mut input = format::input(path)
        .with_context(|| format!("failed to open audio from {}", path.display()))?;
    let stream = input
        .streams()
        .best(media::Type::Audio)
        .ok_or(ffmpeg::Error::StreamNotFound)?;
    let stream_index = stream.index();
    let time_base = stream.time_base();
    let decoder_context = codec::context::Context::from_parameters(stream.parameters())?;
    let mut decoder = decoder_context.decoder().audio()?;
    seek_input(&mut input, start_at).context("failed to seek audio")?;
    decoder.flush();
    let src_layout = usable_channel_layout(decoder.channel_layout(), decoder.channels());
    let dst_layout = if src_layout.channels() > 2 {
        ChannelLayout::STEREO
    } else {
        src_layout
    };
    let dst_channels = u16::try_from(dst_layout.channels().max(1)).unwrap_or(2);
    let src_rate = decoder.rate().max(1);
    let dst_rate = src_rate;
    let mut resampler = ResampleContext::get(
        decoder.format(),
        src_layout,
        src_rate,
        ffmpeg::format::Sample::F32(sample::Type::Packed),
        dst_layout,
        dst_rate,
    )?;
    let output = AudioOutput {
        player: &player,
        controls: &controls,
        channels: dst_channels,
        rate: dst_rate,
        time_base,
        start_at,
    };

    for (stream, packet) in input.packets() {
        if controls.stop.load(Ordering::SeqCst) {
            player.stop();
            return Ok(());
        }
        if stream.index() != stream_index {
            continue;
        }
        decoder.send_packet(&packet)?;
        receive_and_append_audio(&mut decoder, &mut resampler, &output)?;
    }

    decoder.send_eof()?;
    receive_and_append_audio(&mut decoder, &mut resampler, &output)?;
    while !controls.stop.load(Ordering::SeqCst) && !player.empty() {
        apply_audio_controls(&player, &controls);
        thread::sleep(Duration::from_millis(20));
    }
    player.stop();
    Ok(())
}

struct AudioOutput<'a> {
    player: &'a rodio::Player,
    controls: &'a Arc<PlaybackControls>,
    channels: u16,
    rate: u32,
    time_base: Rational,
    start_at: Duration,
}

fn receive_and_append_audio(
    decoder: &mut codec::decoder::Audio,
    resampler: &mut ResampleContext,
    output: &AudioOutput<'_>,
) -> Result<()> {
    let mut decoded = frame::Audio::empty();
    loop {
        match decoder.receive_frame(&mut decoded) {
            Ok(()) => {}
            Err(error) if decoder_needs_more_input(error) => break,
            Err(error) => return Err(error.into()),
        }
        let timestamp = decoded
            .timestamp()
            .and_then(|value| timestamp_to_duration(value, output.time_base));
        if should_discard_seek_preroll(timestamp, output.start_at) {
            continue;
        }
        let mut audio_frame = frame::Audio::empty();
        resampler.run(&decoded, &mut audio_frame)?;
        append_audio_frame(
            output.player,
            output.controls,
            &audio_frame,
            output.channels,
            output.rate,
        )?;
        while output.player.len() > 32 && !output.controls.stop.load(Ordering::SeqCst) {
            apply_audio_controls(output.player, output.controls);
            thread::sleep(Duration::from_millis(10));
        }
    }
    Ok(())
}

fn append_audio_frame(
    player: &rodio::Player,
    controls: &Arc<PlaybackControls>,
    frame: &frame::Audio,
    channels: u16,
    rate: u32,
) -> Result<()> {
    if frame.samples() == 0 {
        return Ok(());
    }
    apply_audio_controls(player, controls);
    let sample_count = frame
        .samples()
        .checked_mul(channels as usize)
        .ok_or_else(|| anyhow!("audio frame is too large"))?;
    let byte_count = sample_count
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow!("audio frame is too large"))?;
    let data = frame.data(0);
    if data.len() < byte_count {
        return Ok(());
    }
    let samples = unsafe { slice::from_raw_parts(data.as_ptr() as *const f32, sample_count) };
    let source = SamplesBuffer::new(
        NonZero::new(channels).ok_or_else(|| anyhow!("audio has no channels"))?,
        NonZero::new(rate).ok_or_else(|| anyhow!("audio has no sample rate"))?,
        samples.to_vec(),
    );
    player.append(source);
    Ok(())
}

fn apply_audio_controls(player: &rodio::Player, controls: &Arc<PlaybackControls>) {
    player.set_volume(if controls.muted.load(Ordering::SeqCst) {
        0.0
    } else {
        1.0
    });
    if controls.paused.load(Ordering::SeqCst) {
        player.pause();
    } else {
        player.play();
    }
}

fn usable_channel_layout(layout: ChannelLayout, channels: u16) -> ChannelLayout {
    if !layout.is_empty() {
        layout
    } else if channels > 0 {
        ChannelLayout::default(i32::from(channels))
    } else {
        ChannelLayout::STEREO
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use ffmpeg::codec::packet::Mut as _;

    use super::*;

    /// Encode a short synthetic clip with the FFmpeg command line.
    fn test_clip(dir: &Path, name: &str, source: &str, encoding: &[&str]) -> PathBuf {
        let path = dir.join(name);
        let status = std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i"])
            .arg(source)
            .args(encoding)
            .arg("-y")
            .arg(&path)
            .status()
            .expect("FFmpeg is required for the video tests");
        assert!(status.success(), "FFmpeg failed to generate {name}");
        path
    }

    fn has_encoder(name: &str) -> bool {
        let encoders = std::process::Command::new("ffmpeg")
            .args(["-hide_banner", "-encoders"])
            .output()
            .expect("FFmpeg is required for the video tests");
        String::from_utf8_lossy(&encoders.stdout).contains(&format!(" {name} "))
    }

    /// B-frames, so decode order differs from display order.
    const MPEG4_B_FRAMES: &[&str] = &["-c:v", "mpeg4", "-bf", "2"];
    const H264_B_FRAMES: &[&str] = &["-c:v", "libx264", "-bf", "3", "-pix_fmt", "yuv420p"];

    /// The encodings with B-frames that the installed FFmpeg can make. Fedora's
    /// comes without x264.
    fn b_frame_encodings() -> Vec<(&'static str, &'static [&'static str])> {
        let mut encodings = vec![("mpeg4.mp4", MPEG4_B_FRAMES)];
        if has_encoder("libx264") {
            encodings.push(("h264.mp4", H264_B_FRAMES));
        }
        encodings
    }

    #[test]
    fn playback_threads_follow_the_machine_up_to_a_bound() {
        assert_eq!(playback_decode_threads(0), 1);
        assert_eq!(playback_decode_threads(4), 4);
        assert_eq!(playback_decode_threads(64), MAX_PLAYBACK_DECODE_THREADS);
    }

    /// Every frame of a clip with its timestamp, in the order they come out.
    fn decode_all(setup: &mut VideoSetup, path: &Path) -> Vec<(Option<Duration>, RgbaImage)> {
        let mut input = format::input(path).unwrap();
        let mut frames = Vec::new();
        let mut receive = |setup: &mut VideoSetup| {
            while let Some(frame) = receive_decoded_video_frame(setup).unwrap() {
                let image =
                    scale_video_frame(&mut setup.scaler, setup.rotation, &frame.frame).unwrap();
                frames.push((frame.timestamp, image));
            }
        };
        for (_, packet) in input.packets() {
            setup.decoder.send_packet(&packet).unwrap();
            receive(setup);
        }
        setup.decoder.send_eof().unwrap();
        receive(setup);
        frames
    }

    fn setup_for(path: &Path, purpose: DecodePurpose) -> VideoSetup {
        ffmpeg::init().unwrap();
        open_video_setup(
            &mut format::input(path).unwrap(),
            DecodeSize::Capped(u32::MAX),
            purpose,
        )
        .unwrap()
    }

    #[test]
    fn only_playback_decodes_with_threads_and_its_frames_are_unchanged() {
        let temp = tempfile::tempdir().unwrap();
        let threading = |context: &codec::context::Context| {
            // SAFETY: the context is valid for the duration of the read.
            unsafe {
                let context = context.as_ptr();
                ((*context).thread_count as usize, (*context).thread_type)
            }
        };
        let (_, default_type) = threading(&codec::context::Context::new());
        let available = thread::available_parallelism().map_or(1, NonZero::get);

        for (name, encoding) in b_frame_encodings() {
            let path = test_clip(temp.path(), name, "testsrc2=s=64x48:r=25:d=1", encoding);
            let mut single = setup_for(&path, DecodePurpose::FirstFrame);
            let mut threaded = setup_for(&path, DecodePurpose::Playback);

            assert_eq!(threading(&single.decoder), (1, default_type), "{name}");
            assert_eq!(
                threading(&threaded.decoder),
                (playback_decode_threads(available), default_type),
                "{name}"
            );
            let frames = decode_all(&mut single, &path);
            assert_eq!(frames.len(), 25, "{name}");
            assert!(frames == decode_all(&mut threaded, &path), "{name}");
        }
    }

    #[test]
    fn a_lighter_decode_load_leaves_the_remaining_frames_intact() {
        let temp = tempfile::tempdir().unwrap();
        for (name, encoding) in b_frame_encodings() {
            let path = test_clip(temp.path(), name, "testsrc2=s=64x48:r=25:d=1", encoding);
            let all = decode_all(&mut setup_for(&path, DecodePurpose::Playback), &path);
            let mut setup = setup_for(&path, DecodePurpose::Playback);
            let load = DecodeLoad {
                skips_frames: true,
                ..Default::default()
            };
            setup.decoder.skip_frame(load.discard());

            let references = decode_all(&mut setup, &path);

            assert!(
                !references.is_empty() && references.len() < all.len(),
                "{name}"
            );
            assert!(references.iter().all(|frame| all.contains(frame)), "{name}");
            assert!(
                references.is_sorted_by_key(|(timestamp, _)| *timestamp),
                "{name}"
            );
        }
    }

    /// The picture the first-frame decode returns, and whether it came from
    /// draining the first keyframe.
    fn first_frame(path: &Path) -> (RgbaImage, bool) {
        let mut setup = setup_for(path, DecodePurpose::FirstFrame);
        let mut input = format::input(path).unwrap();
        let first = next_video_packet(&mut input, setup.stream_index, &|| false).unwrap();
        let next = next_video_packet(&mut input, setup.stream_index, &|| false);
        let drained = first_packet_stands_alone(&first, next.as_ref())
            && drain_keyframe(&mut setup.decoder, &first)
                .is_some_and(|frame| !frame.is_interlaced());
        (decode_first_frame_rgba(path, u32::MAX).unwrap(), drained)
    }

    #[test]
    fn first_frame_is_the_first_one_displayed_whether_drained_or_not() {
        const SOURCE: &str = "testsrc2=s=64x48:r=25:d=1";
        let temp = tempfile::tempdir().unwrap();
        let clip = |name, encoding: &[&str]| test_clip(temp.path(), name, SOURCE, encoding);
        let mpeg2 = ["-c:v", "mpeg2video", "-bf", "2", "-g", "10"];
        // Splitting a stream leaves later parts that start in the middle of it.
        let part = |pattern, encoding: &[&str], split: &[&str]| {
            clip(pattern, &[encoding, &["-f", "segment"], split].concat());
            temp.path().join(pattern.replace("%d", "1"))
        };
        let mut cases = vec![
            (clip("mpeg2.ts", &mpeg2), true),
            (
                clip("single.mp4", &["-c:v", "mpeg4", "-frames:v", "1"]),
                true,
            ),
            (
                clip(
                    "interlaced.ts",
                    &[&mpeg2[..], &["-flags", "+ildct+ilme"]].concat(),
                ),
                false,
            ),
            // An open GOP: the keyframe is followed by frames shown before it.
            (part("open%d.ts", &mpeg2, &["-segment_time", "0.3"]), false),
            // The first packet is no keyframe.
            (
                part(
                    "cut%d.mkv",
                    MPEG4_B_FRAMES,
                    &["-segment_time", "0.2", "-break_non_keyframes", "1"],
                ),
                false,
            ),
        ];
        for (name, encoding) in b_frame_encodings() {
            cases.push((clip(name, encoding), true));
        }

        for (path, expect_drained) in cases {
            let (image, drained) = first_frame(&path);
            let frames = decode_all(&mut setup_for(&path, DecodePurpose::FirstFrame), &path);
            assert_eq!(drained, expect_drained, "{}", path.display());
            assert!(image == frames[0].1, "{}", path.display());
        }
    }

    const VP9: &[&str] = &["-c:v", "libvpx-vp9", "-deadline", "realtime"];

    /// The codecs whose first frame FFmpeg's analysis decodes, in containers
    /// that list their streams up front.
    fn encodings_the_analysis_decodes() -> Vec<(&'static str, &'static [&'static str])> {
        let mut encodings = b_frame_encodings();
        encodings.retain(|(name, _)| name.starts_with("h264"));
        if !encodings.is_empty() {
            encodings.push(("h264.mkv", H264_B_FRAMES));
        }
        if has_encoder("libvpx-vp9") {
            encodings.extend([("vp9.webm", VP9), ("vp9.mp4", VP9)]);
        }
        encodings
    }

    type Outcome = (RgbaImage, (u32, u32));

    fn outcome<P>(frame: Option<FirstFrame<P>>) -> Outcome {
        let frame = frame.expect("the decode was not cancelled");
        (frame.image, frame.source_size)
    }

    /// The first frame and the bytes reserved for it, by way of the analysis.
    fn analysed(path: &Path, size: DecodeSize) -> (Outcome, usize) {
        ffmpeg::init().unwrap();
        let reserved = Cell::new(0);
        let mut input = open_container(path).unwrap();
        analyse_streams(&mut input).unwrap();
        let frame = decode_analysed(input, path, size, &|| false, |bytes| {
            reserved.set(bytes);
            Ok(Some(()))
        });
        (outcome(frame.unwrap()), reserved.get())
    }

    /// The same without the analysis, or `None` for a file that needs it.
    fn unanalysed(path: &Path, size: DecodeSize) -> Option<(Outcome, usize)> {
        ffmpeg::init().unwrap();
        let reserved = Cell::new(0);
        let input = open_container(path).unwrap();
        let stream_index = stream_that_analysis_decodes(&input)?;
        let frame = decode_unanalysed(input, stream_index, size, &|| false, &|bytes| {
            reserved.set(bytes);
            Ok(Some(()))
        });
        match frame.unwrap() {
            ControlFlow::Break(frame) => Some((outcome(frame), reserved.get())),
            ControlFlow::Continue(()) => None,
        }
    }

    #[test]
    fn leaving_out_the_analysis_changes_nothing_but_the_padding_reserved() {
        let temp = tempfile::tempdir().unwrap();
        const SOURCE: &str = "testsrc2=s=96x50:r=25:d=0.4";
        let anamorphic = ["-vf", "setsar=2/1"];
        let full_range = ["-vf", "scale=out_range=pc", "-color_range", "pc"];
        let interlaced = ["-flags", "+ildct+ilme", "-bf", "0"];
        let with_audio = ["-f", "lavfi", "-i", "sine=d=0.4"];
        for (name, encoding) in encodings_the_analysis_decodes() {
            let mut paths = vec![
                test_clip(temp.path(), &format!("plain-{name}"), SOURCE, encoding),
                test_clip(
                    temp.path(),
                    &format!("audio-{name}"),
                    SOURCE,
                    &[&with_audio[..], encoding].concat(),
                ),
            ];
            for (kind, options) in [("anamorphic", &anamorphic[..]), ("full-range", &full_range)] {
                let options = [encoding, options].concat();
                paths.push(test_clip(
                    temp.path(),
                    &format!("{kind}-{name}"),
                    SOURCE,
                    &options,
                ));
            }
            if name.starts_with("h264") {
                let options = [encoding, &interlaced].concat();
                paths.push(test_clip(
                    temp.path(),
                    &format!("interlaced-{name}"),
                    "testsrc2=s=96x64:r=25:d=0.4",
                    &options,
                ));
            }
            for path in paths {
                let pane = (40, 40);
                for size in [
                    DecodeSize::Capped(u32::MAX),
                    DecodeSize::Capped(32),
                    DecodeSize::Shown { pane, cap: 3840 },
                ] {
                    let (expected, expected_bytes) = analysed(&path, size);
                    let (actual, bytes) = unanalysed(&path, size).expect("no analysis needed");
                    assert!(actual == expected, "{} {size:?}", path.display());
                    // FFmpeg pads the frame to whole blocks of 16 pixels.
                    let padded = first_frame_decode_bytes(96 * 64 * 3 / 2, 0, 0)
                        - first_frame_decode_bytes(96 * 50 * 3 / 2, 0, 0);
                    assert!(
                        (expected_bytes..=expected_bytes + padded).contains(&bytes),
                        "{} {size:?}: {bytes} for {expected_bytes}",
                        path.display()
                    );
                }
            }
        }
    }

    #[test]
    fn a_file_that_needs_the_analysis_gets_it() {
        const SOURCE: &str = "testsrc2=s=64x48:r=25:d=1";
        let temp = tempfile::tempdir().unwrap();
        let clip = |name: &str, encoding: &[&str]| test_clip(temp.path(), name, SOURCE, encoding);
        for (name, encoding) in encodings_the_analysis_decodes() {
            let whole = clip(name, encoding);
            let whole = whole.to_str().unwrap();
            // The larger of two streams is not the first one.
            let second = ["-f", "lavfi", "-i", "testsrc=s=128x96:r=25:d=1"];
            let both = ["-map", "0", "-map", "1", "-b:v:0", "20k", "-b:v:1", "2M"];
            let two = clip(
                &format!("two-{name}"),
                &[&second[..], &both, encoding].concat(),
            );
            assert!(unanalysed(&two, DecodeSize::Capped(64)).is_none(), "{name}");
            // Copied from the middle on, so that no keyframe comes first.
            let split = ["-i", whole, "-map", "1", "-c", "copy", "-f", "segment"];
            let anywhere = ["-segment_time", "0.4", "-break_non_keyframes", "1"];
            clip(&format!("cut%d-{name}"), &[&split[..], &anywhere].concat());
            let cut = temp.path().join(format!("cut1-{name}"));
            assert!(unanalysed(&cut, DecodeSize::Capped(64)).is_none(), "{name}");

            if name.starts_with("h264") {
                // Any stream may turn up later in a transport stream.
                let broadcast = clip("h264.ts", encoding);
                assert!(unanalysed(&broadcast, DecodeSize::Capped(64)).is_none());
                // An open GOP: the keyframe is followed by frames shown before it.
                let open = ["-x264opts", "open-gop=1:keyint=8:scenecut=0"];
                let split = ["-f", "segment", "-segment_time", "0.3"];
                clip(
                    &format!("open%d-{name}"),
                    &[encoding, &open, &split].concat(),
                );
                let open = temp.path().join(format!("open1-{name}"));
                let packets = |path| {
                    let mut input = format::input(path).unwrap();
                    [0, 1].map(|_| next_video_packet(&mut input, 0, &|| false).unwrap())
                };
                let [first, next] = packets(&open);
                assert!(first.is_key() && next.pts() < first.pts(), "{name}");
                assert!(
                    unanalysed(&open, DecodeSize::Capped(64)).is_none(),
                    "{name}"
                );
            }
            if name.ends_with(".mp4") {
                // Trimmed without encoding anew: the keyframe is kept, hidden.
                let trim = ["-ss", "0.3", "-i", whole, "-map", "1", "-c", "copy"];
                let trimmed = clip(&format!("trimmed-{name}"), &trim);
                let size = DecodeSize::Capped(64);
                assert!(unanalysed(&trimmed, size).is_none(), "{name}");
                let image = decode_first_frame(&trimmed, size).unwrap();
                assert!(image == analysed(&trimmed, size).0.0, "{name}");
                assert!(
                    image != decode_first_frame(Path::new(whole), size).unwrap(),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn memory_is_reserved_once_and_a_refusal_ends_the_decode() {
        let temp = tempfile::tempdir().unwrap();
        let source = "testsrc2=s=64x48:r=25:d=0.2";
        for (name, encoding) in encodings_the_analysis_decodes() {
            let path = test_clip(temp.path(), name, source, encoding);
            let calls = Cell::new(0);
            let decode = |permit: fn() -> Result<Option<()>>| {
                calls.set(0);
                let size = DecodeSize::Capped(64);
                decode_first_frame_rgba_reserving(&path, size, &|| false, |_| {
                    calls.set(calls.get() + 1);
                    permit()
                })
            };
            assert!(decode(|| Ok(Some(()))).unwrap().is_some(), "{name}");
            assert_eq!(calls.get(), 1, "{name}");
            assert!(decode(|| Ok(None)).unwrap().is_none(), "{name}");
            assert_eq!(calls.get(), 1, "{name}");
            let error = decode(|| Err(anyhow!("too large"))).err().unwrap();
            assert_eq!(error.to_string(), "too large", "{name}");
            assert_eq!(calls.get(), 1, "{name}");
        }
    }

    #[test]
    fn a_picture_that_is_refused_memory_is_not_decoded() {
        let temp = tempfile::tempdir().unwrap();
        let path = test_clip(
            temp.path(),
            "clip.mp4",
            "testsrc2=s=64x48:r=25:d=0.2",
            MPEG4_B_FRAMES,
        );
        let mut input = format::input(&path).unwrap();
        let packet = next_video_packet(&mut input, 0, &|| false).unwrap();
        for allowed in [true, false] {
            let mut setup = setup_for(&path, DecodePurpose::FirstFrame);
            let asked = Cell::new(0);
            let may_allocate = |context: &AVCodecContext, frame: &AVFrame| {
                assert_eq!((context.width, context.height), (64, 48));
                assert!(frame.width >= 64 && frame.height >= 48);
                assert!(frame.data[0].is_null());
                asked.set(asked.get() + 1);
                allowed
            };
            let frame = with_allocation_check(&mut setup.decoder, &may_allocate, |decoder| {
                drain_keyframe(decoder, &packet)
            });
            assert_eq!(frame.is_some(), allowed);
            assert!(asked.get() > 0);
        }
    }

    #[test]
    fn a_stream_without_its_headers_is_an_error() {
        let temp = tempfile::tempdir().unwrap();
        test_clip(
            temp.path(),
            "cut%d.ts",
            "testsrc2=s=64x48:r=25:d=0.5",
            &[
                "-c:v",
                "mpeg2video",
                "-f",
                "segment",
                "-segment_time",
                "0.2",
                "-break_non_keyframes",
                "1",
            ],
        );
        // The sequence header came with the first part's keyframe.
        assert!(decode_first_frame_rgba(&temp.path().join("cut1.ts"), 64).is_err());
    }

    #[test]
    fn only_a_keyframe_shown_before_the_next_packet_stands_alone() {
        let packet = |key: bool, pts: Option<i64>| {
            let mut packet = Packet::empty();
            packet.set_pts(pts);
            if key {
                packet.set_flags(codec::packet::Flags::KEY);
            }
            packet
        };
        let key = packet(true, Some(10));

        assert!(first_packet_stands_alone(&key, None));
        assert!(first_packet_stands_alone(
            &key,
            Some(&packet(false, Some(14)))
        ));
        for next in [Some(8), Some(10), None] {
            assert!(!first_packet_stands_alone(&key, Some(&packet(false, next))));
        }
        assert!(!first_packet_stands_alone(
            &packet(true, None),
            Some(&packet(false, Some(14)))
        ));
        assert!(!first_packet_stands_alone(&packet(false, Some(10)), None));

        let mut hidden = packet(true, Some(10));
        // SAFETY: the packet is valid for the duration of the write.
        unsafe { (*hidden.as_mut_ptr()).flags |= ffmpeg::ffi::AV_PKT_FLAG_DISCARD };
        assert!(!first_packet_stands_alone(&hidden, None));
    }

    #[test]
    fn source_size_is_the_uncapped_display_size() {
        let temp = tempfile::tempdir().unwrap();
        let path = test_clip(
            temp.path(),
            "anamorphic.mp4",
            "color=s=64x48:d=0.1,setsar=2/1",
            &["-c:v", "mpeg4"],
        );
        let frame = |size| {
            decode_first_frame_rgba_reserving(&path, size, &|| false, |_| Ok(Some(())))
                .unwrap()
                .unwrap()
        };
        // Fitted into the pane by how it is displayed, 32x12, not 32x24.
        let pane = (32, 100);
        for (size, expected) in [
            (DecodeSize::Capped(32), (32, 12)),
            (DecodeSize::Shown { pane, cap: 3840 }, (48, 18)),
        ] {
            let frame = frame(size);
            assert_eq!(frame.image.dimensions(), expected);
            assert_eq!(frame.source_size, (128, 48));
        }

        let setup = setup_for(&path, DecodePurpose::FirstFrame);
        for (rotation, expected) in [
            (VideoRotation::Clockwise90, (48, 128)),
            (VideoRotation::HalfTurn, (128, 48)),
            (VideoRotation::CounterClockwise90, (48, 128)),
        ] {
            assert_eq!(display_size(&setup.decoder, rotation), expected);
        }
    }

    const FRAME: Duration = Duration::from_millis(16);

    fn pace(clock: u64, lateness: u64, last_shown: u64, decode_load: DecodeLoad) -> FramePace {
        pace_frame(
            Duration::from_millis(clock),
            Duration::from_millis(lateness),
            FRAME,
            Some(Duration::from_millis(last_shown)),
            decode_load,
        )
    }

    #[test]
    fn overdue_frames_are_shown_only_when_the_picture_stands_still() {
        let all = DecodeLoad::default();
        let first = pace_frame(
            Duration::from_secs(5),
            Duration::from_secs(5),
            FRAME,
            None,
            all,
        );
        assert!(first.show);
        assert_eq!(first.decode_load, all);

        assert!(pace(1000, 16, 990, all).show);
        assert!(!pace(1000, 17, 990, all).show);
        assert!(!pace(1000, 900, 901, all).show);
        assert!(pace(1000, 900, 900, all).show);
        // Low frame rates are apart by more than that without being late.
        assert_eq!(pace(1000, 0, 500, all).decode_load, all);
    }

    #[test]
    fn decoder_skips_frames_while_behind_and_until_playback_is_steady() {
        let load = |skips_frames, since, wait| DecodeLoad {
            skips_frames,
            since: Duration::from_millis(since),
            full_decode_wait: Duration::from_millis(wait),
        };
        let start = DecodeLoad::default();
        // Dropping overdue frames is still enough.
        assert_eq!(pace(1000, 50, 950, start).decode_load, start);

        let behind = pace(1000, 50, 900, start).decode_load;
        assert_eq!(behind, load(true, 1000, 250));
        assert_eq!(
            pace(1100, 50, 1090, behind).decode_load,
            load(true, 1100, 250)
        );
        assert_eq!(pace(1249, 0, 1240, behind).decode_load, behind);
        let retry = pace(1250, 0, 1240, behind).decode_load;
        assert_eq!(retry, load(false, 1250, 250));

        // The next wait is longer if that fails, up to a limit, and short
        // again if all went well for a while.
        assert_eq!(
            pace(1500, 50, 1400, retry).decode_load,
            load(true, 1500, 500)
        );
        assert_eq!(
            pace(1500, 50, 1400, load(false, 1250, 4000)).decode_load,
            load(true, 1500, 4000)
        );
        assert_eq!(
            pace(11_250, 50, 11_150, load(false, 1250, 4000)).decode_load,
            load(true, 11_250, 250)
        );
    }

    #[test]
    fn a_still_picture_gets_an_overdue_frame_and_lightens_only_timed_decodes() {
        let handle = PlaybackHandle::test_handle(PathBuf::from("synthetic.mp4"), false);
        let events = PlaybackEvents::default();
        events.activate(handle.id());
        let sink = PlaybackEventSink {
            events: events.clone(),
            request_repaint: Arc::new(|| {}),
        };
        for pts in [None, Some(Duration::from_millis(80))] {
            let mut timeline = PlaybackTimeline {
                start_at: Duration::ZERO,
                playback_start: Instant::now() - Duration::from_secs(2),
                paused_total: Duration::ZERO,
                first_pts: Some(Duration::ZERO),
                fallback_index: 1,
                sent_frames: 1,
                frame_duration: Duration::from_millis(40),
                duration: None,
                last_shown: Some(Duration::from_secs(1)),
                decode_load: DecodeLoad::default(),
            };
            assert!(
                send_playback_frame(
                    handle.id(),
                    handle.path(),
                    pts,
                    &handle.controls,
                    &sink,
                    &mut timeline,
                    || Ok(egui::ColorImage::new([1, 1], egui::Color32::WHITE))
                )
                .unwrap()
            );
            assert_eq!(events.drain().len(), 1);
            assert!(timeline.last_shown >= Some(Duration::from_secs(2)));
            // Frame counting would lose track of time if some were skipped.
            assert_eq!(timeline.decode_load.skips_frames, pts.is_some());
        }
    }

    /// A frame of repeatable noise, so any misplaced pixel shows.
    fn noise_frame(format: Pixel, width: u32, height: u32) -> frame::Video {
        let mut frame = frame::Video::new(format, width, height);
        let mut state = 1_u32;
        for plane in 0..frame.planes() {
            for byte in frame.data_mut(plane) {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *byte = (state >> 24) as u8;
            }
        }
        frame
    }

    fn color_image_through_rgba(
        setup: &mut VideoSetup,
        decoded: &frame::Video,
    ) -> egui::ColorImage {
        let image = scale_video_frame(&mut setup.scaler, setup.rotation, decoded).unwrap();
        egui::ColorImage::from_rgba_unmultiplied(
            [image.width() as usize, image.height() as usize],
            image.as_raw(),
        )
    }

    #[test]
    fn frames_convert_to_the_same_pixels_as_through_an_rgba_image() {
        let temp = tempfile::tempdir().unwrap();
        let path = test_clip(
            temp.path(),
            "any.mp4",
            "color=s=16x16:d=0.1",
            &["-c:v", "mpeg4"],
        );
        let mut setup = setup_for(&path, DecodePurpose::Playback);
        let mut check = |format, rotation, (width, height), (out_width, out_height)| {
            setup.rotation = rotation;
            setup.scaler = ScaleContext::get(
                format,
                width,
                height,
                Pixel::RGBA,
                out_width,
                out_height,
                ScaleFlags::BILINEAR,
            )
            .unwrap();
            let decoded = noise_frame(format, width, height);
            let expected = color_image_through_rgba(&mut setup, &decoded);
            let image = scale_color_frame(&mut setup, &decoded).unwrap();
            assert_eq!(image.size, expected.size);
            assert!(
                image.pixels == expected.pixels,
                "{format:?} {rotation:?} {width}x{height} to {out_width}x{out_height}"
            );
        };

        // Odd widths end in a partial SIMD block.
        for format in [
            Pixel::YUV420P,
            Pixel::YUV422P,
            Pixel::YUV420P10LE,
            Pixel::NV12,
            Pixel::RGB24,
        ] {
            for width in 16..=50 {
                check(format, VideoRotation::None, (width, 18), (width, 18));
                check(format, VideoRotation::None, (64, 36), (width, 21));
            }
        }
        for format in [Pixel::YUVA420P, Pixel::BGRA, Pixel::PAL8] {
            check(format, VideoRotation::None, (33, 18), (33, 18));
            check(format, VideoRotation::None, (64, 36), (33, 21));
        }
        for rotation in [
            VideoRotation::Clockwise90,
            VideoRotation::HalfTurn,
            VideoRotation::CounterClockwise90,
        ] {
            check(Pixel::YUV420P, rotation, (33, 18), (33, 18));
        }
    }

    #[test]
    fn a_frame_that_changed_size_is_an_error_not_a_stray_read() {
        ffmpeg::init().unwrap();
        let mut scaler = ScaleContext::get(
            Pixel::YUV420P,
            64,
            36,
            Pixel::RGBA,
            64,
            36,
            ScaleFlags::BILINEAR,
        )
        .unwrap();
        let smaller = noise_frame(Pixel::YUV420P, 32, 18);
        assert!(scale_opaque_color_frame(&mut scaler, &smaller).is_err());
    }

    #[test]
    fn formats_that_can_be_translucent_are_recognised() {
        for format in [Pixel::YUVA420P, Pixel::RGBA, Pixel::PAL8] {
            assert!(has_alpha(format), "{format:?}");
        }
        for format in [Pixel::YUV420P, Pixel::YUV420P10LE, Pixel::RGB24] {
            assert!(!has_alpha(format), "{format:?}");
        }
    }

    #[test]
    fn first_frame_reservation_follows_the_stream_size() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("small.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=64x32:d=0.2",
                "-frames:v",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-y",
            ])
            .arg(&path)
            .status()
            .expect("FFmpeg is required for the video tests");
        assert!(status.success(), "FFmpeg failed to generate the test video");
        let reserved = Cell::new(None);

        let image =
            decode_first_frame_rgba_reserving(&path, DecodeSize::Capped(16), &|| false, |bytes| {
                reserved.set(Some(bytes));
                Ok(Some(()))
            })
            .unwrap()
            .unwrap()
            .image;

        // One 64x32 yuv420p frame is 64 * 32 * 1.5 bytes.
        assert_eq!(reserved.get(), Some(first_frame_decode_bytes(3072, 16, 8)));
        assert_eq!((image.width(), image.height()), (16, 8));
        // Cancelled while waiting for memory: no frame, no error.
        let waited =
            decode_first_frame_rgba_reserving(&path, DecodeSize::Capped(16), &|| false, |_| {
                Ok(None::<()>)
            });
        assert!(waited.unwrap().is_none());
    }

    #[test]
    fn mailbox_keeps_latest_frame_and_terminal_without_accepting_old_playback() {
        let events = PlaybackEvents::default();
        events.activate(1);
        let event = |id, frame: bool, ended| PlaybackEvent {
            playback_id: id,
            path: PathBuf::from("video.mp4"),
            frame: frame.then(|| egui::ColorImage::new([1, 1], egui::Color32::WHITE)),
            position: Some(Duration::from_secs(id)),
            duration: None,
            ended,
            error: None,
        };
        assert!(events.publish(event(1, false, false)));
        assert!(events.publish(event(1, true, false)));
        let mut latest = event(1, true, false);
        latest.position = Some(Duration::from_secs(5));
        assert!(events.publish(latest));
        assert!(events.publish(event(1, false, true)));
        let batch = events.drain();
        assert_eq!(batch.len(), 3);
        assert!(batch[0].frame.is_none());
        assert_eq!(batch[1].position, Some(Duration::from_secs(5)));
        assert!(batch[2].ended);
        events.activate(2);
        assert!(!events.publish(event(1, true, false)));
        assert!(events.drain().is_empty());
    }

    #[test]
    fn published_events_wake_ui_only_after_acceptance() {
        let events = PlaybackEvents::default();
        events.activate(1);
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let callback_count = count.clone();
        let sink = PlaybackEventSink {
            events,
            request_repaint: Arc::new(move || {
                callback_count.fetch_add(1, Ordering::SeqCst);
            }),
        };
        for id in [1, 2] {
            assert_eq!(
                sink.send(PlaybackEvent {
                    playback_id: id,
                    path: PathBuf::from("video.mp4"),
                    frame: None,
                    position: None,
                    duration: None,
                    ended: false,
                    error: None,
                }),
                id == 1
            );
        }
        assert_eq!(count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn overdue_frames_skip_conversion_but_first_frame_and_missing_pts_are_supported() {
        let handle = PlaybackHandle::test_handle(PathBuf::from("synthetic.mp4"), false);
        let events = PlaybackEvents::default();
        events.activate(handle.id());
        let sink = PlaybackEventSink {
            events: events.clone(),
            request_repaint: Arc::new(|| {}),
        };
        let mut timeline = PlaybackTimeline {
            start_at: Duration::ZERO,
            playback_start: Instant::now() - Duration::from_secs(2),
            paused_total: Duration::ZERO,
            first_pts: None,
            fallback_index: 0,
            sent_frames: 0,
            frame_duration: Duration::from_millis(40),
            duration: None,
            last_shown: None,
            decode_load: DecodeLoad::default(),
        };
        assert!(
            send_playback_frame(
                handle.id(),
                handle.path(),
                None,
                &handle.controls,
                &sink,
                &mut timeline,
                || Ok(egui::ColorImage::new([1, 1], egui::Color32::WHITE))
            )
            .unwrap()
        );
        assert_eq!(events.drain()[0].position, Some(Duration::ZERO));
        for pts in [None, Some(Duration::from_millis(80))] {
            assert!(
                send_playback_frame(
                    handle.id(),
                    handle.path(),
                    pts,
                    &handle.controls,
                    &sink,
                    &mut timeline,
                    || panic!("overdue frame reached conversion")
                )
                .unwrap()
            );
        }
        assert!(events.drain().is_empty());
        assert_eq!(timeline.fallback_index, 3);
        assert_eq!(timeline.sent_frames, 1);
    }

    #[test]
    fn paused_first_frame_and_seek_preroll_keep_their_conversion_rules() {
        let handle = PlaybackHandle::test_handle(PathBuf::from("synthetic.mp4"), true);
        let events = PlaybackEvents::default();
        events.activate(handle.id());
        let sink = PlaybackEventSink {
            events: events.clone(),
            request_repaint: Arc::new(|| {}),
        };
        let mut timeline = PlaybackTimeline {
            start_at: Duration::from_secs(10),
            playback_start: Instant::now(),
            paused_total: Duration::ZERO,
            first_pts: None,
            fallback_index: 0,
            sent_frames: 0,
            frame_duration: Duration::from_millis(40),
            duration: None,
            last_shown: None,
            decode_load: DecodeLoad::default(),
        };
        assert!(
            send_playback_frame(
                handle.id(),
                handle.path(),
                Some(Duration::from_secs(9)),
                &handle.controls,
                &sink,
                &mut timeline,
                || panic!("seek preroll reached conversion")
            )
            .unwrap()
        );
        assert!(
            send_playback_frame(
                handle.id(),
                handle.path(),
                Some(Duration::from_secs(10)),
                &handle.controls,
                &sink,
                &mut timeline,
                || Ok(egui::ColorImage::new([1, 1], egui::Color32::WHITE))
            )
            .unwrap()
        );
        assert_eq!(events.drain()[0].position, Some(Duration::from_secs(10)));
    }

    #[test]
    fn caps_video_dimensions_on_long_edge() {
        assert_eq!(capped_dimensions(4000, 2000, 1000), (1000, 500));
        assert_eq!(capped_dimensions(320, 240, 1000), (320, 240));
        assert!(checked_rgba_buffer_len(100_000, 100_000).is_err());
    }

    #[test]
    fn applies_sample_aspect_ratio_before_capping() {
        assert_eq!(
            capped_dimensions_with_aspect(720, 576, u32::MAX, Rational(16, 15)),
            (768, 576)
        );
        assert_eq!(
            capped_dimensions_with_aspect(720, 576, 400, Rational(16, 15)),
            (400, 300)
        );
    }

    #[test]
    fn display_matrix_degrees_map_to_image_rotations() {
        assert_eq!(
            video_rotation_from_counter_clockwise_degrees(90.0),
            VideoRotation::CounterClockwise90
        );
        assert_eq!(
            video_rotation_from_counter_clockwise_degrees(-90.0),
            VideoRotation::Clockwise90
        );
        assert_eq!(
            video_rotation_from_counter_clockwise_degrees(180.0),
            VideoRotation::HalfTurn
        );
        let image = RgbaImage::new(4, 2);
        assert_eq!(
            apply_video_rotation(image, VideoRotation::Clockwise90).dimensions(),
            (2, 4)
        );
        let mut clockwise_matrix = [0_i32; 9];
        unsafe {
            ffmpeg::ffi::av_display_rotation_set(clockwise_matrix.as_mut_ptr(), 90.0);
        }
        let detected_degrees =
            unsafe { ffmpeg::ffi::av_display_rotation_get(clockwise_matrix.as_ptr()) };
        assert_eq!(
            video_rotation_from_counter_clockwise_degrees(detected_degrees),
            VideoRotation::Clockwise90
        );
    }

    #[test]
    fn decoder_only_swallows_retry_and_eof_errors() {
        assert!(decoder_needs_more_input(ffmpeg::Error::Other {
            errno: ffmpeg::error::EAGAIN,
        }));
        assert!(decoder_needs_more_input(ffmpeg::Error::Eof));
        assert!(!decoder_needs_more_input(ffmpeg::Error::InvalidData));
    }

    #[test]
    fn discards_seek_preroll_before_requested_target() {
        let target = Duration::from_secs(10);

        assert!(should_discard_seek_preroll(
            Some(Duration::from_secs(9)),
            target
        ));
        assert!(!should_discard_seek_preroll(Some(target), target));
        assert!(!should_discard_seek_preroll(
            Some(Duration::from_secs(11)),
            target
        ));
        assert!(!should_discard_seek_preroll(None, target));
        assert!(!should_discard_seek_preroll(
            Some(Duration::ZERO),
            Duration::ZERO
        ));
    }
}
