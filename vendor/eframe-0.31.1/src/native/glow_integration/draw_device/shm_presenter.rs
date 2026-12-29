//! cullr patch: show pictures made by the CPU in winit's Wayland window.
//!
//! Nothing here waits for the compositor. winit's event loop reads the socket
//! that both share, which also delivers the events of this module's queue.

#![allow(unsafe_code)]

use std::{
    fs::File,
    os::fd::AsFd as _,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use memmap2::MmapMut;
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
use rustix::fs::{MemfdFlags, SealFlags};
use wayland_backend::client::{Backend, ObjectId};
use wayland_client::{
    protocol::{
        wl_buffer::{self, WlBuffer},
        wl_callback::{self, WlCallback},
        wl_registry::{self, WlRegistry},
        wl_shm::{self, WlShm},
        wl_shm_pool::{self, WlShmPool},
        wl_surface::WlSurface,
    },
    Connection, Dispatch, EventQueue, Proxy as _, QueueHandle,
};

use super::canvas::BYTES_PER_PIXEL;
use crate::draw_device::{PresentError, Presented};

/// One buffer on the screen, one on its way there, and one to draw.
const MAX_BUFFERS: usize = 3;

/// How long to wait before trying to show a picture that found no free buffer.
/// See [`retry_delay`].
const FIRST_RETRY_DELAY: Duration = Duration::from_millis(4);
const LAST_RETRY_DELAY: Duration = Duration::from_millis(250);

/// Must be dropped before winit's window and event loop: it uses the surface
/// of the one and the connection of the other.
pub(super) struct ShmPresenter {
    // The buffers go first, while the connection is there to tell about it.
    buffers: Vec<Buffer>,
    globals: Globals,
    queue: EventQueue<Globals>,
    connection: Connection,
    surface: WlSurface,

    /// There was a buffer to use when the current picture was begun.
    ready: bool,

    /// When the first picture since the last one shown found no buffer.
    busy_since: Option<Instant>,
}

impl ShmPresenter {
    pub fn new(display: RawDisplayHandle, window: RawWindowHandle) -> Result<Self, String> {
        let (RawDisplayHandle::Wayland(display), RawWindowHandle::Wayland(window)) =
            (display, window)
        else {
            return Err("this needs Wayland".to_owned());
        };
        // SAFETY: winit keeps its connection open while its event loop exists,
        // and the presenter is dropped before that.
        let backend = unsafe { Backend::from_foreign_display(display.display.as_ptr().cast()) };
        let connection = Connection::from_backend(backend);
        // SAFETY: the window's surface exists as long as the window, and the
        // presenter is dropped before that.
        let surface =
            unsafe { ObjectId::from_ptr(WlSurface::interface(), window.surface.as_ptr().cast()) }
                .and_then(|id| WlSurface::from_id(&connection, id))
                .map_err(|err| format!("the window has no Wayland surface: {err}"))?;
        Self::with_surface(connection, surface)
    }

    fn with_surface(connection: Connection, surface: WlSurface) -> Result<Self, String> {
        let queue = connection.new_event_queue();
        let display = connection.display();
        display.get_registry(&queue.handle(), ());
        display.sync(&queue.handle(), ());
        connection
            .flush()
            .or_else(ignore_full_socket)
            .map_err(|err| format!("the Wayland connection is dead: {err}"))?;
        Ok(Self {
            buffers: Vec::new(),
            globals: Globals::default(),
            queue,
            connection,
            surface,
            ready: false,
            busy_since: None,
        })
    }

    /// Call this before drawing a picture. Returns whether [`Self::present`]
    /// can show it, so that drawing it is worthwhile.
    pub fn begin(&mut self) -> bool {
        // Only events that winit, or another user of the connection, has read
        // from the socket. An error is left for `flush` to find.
        if let Err(err) = self.queue.dispatch_pending(&mut self.globals) {
            log::debug!("Dispatching Wayland events: {err}");
        }
        self.ready = (self.globals.shm.is_some() || self.globals.complete)
            && (self.buffers.len() < MAX_BUFFERS
                || self.buffers.iter().any(|buffer| !buffer.is_busy()));
        self.ready
    }

    /// Show the picture of `size` pixels that `read` puts in the slice it gets,
    /// as rows of B, G, R, unused bytes, the top one first.
    ///
    /// Busy if the last [`Self::begin`] returned `false`, even if a buffer has
    /// become free since: the picture was probably not drawn.
    pub fn present(
        &mut self,
        size: [u32; 2],
        read: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<Presented, PresentError> {
        // Fails for good once the connection has, whoever noticed it first.
        self.flush()?;
        if !std::mem::take(&mut self.ready) {
            let since = *self.busy_since.get_or_insert_with(Instant::now);
            return Ok(Presented::Busy(retry_delay(since.elapsed())));
        }

        let shm = self.globals.shm.as_ref().ok_or_else(|| {
            PresentError::Failed("the compositor does not support shared memory".to_owned())
        })?;
        let buffer = free_buffer(&mut self.buffers, shm, &self.queue.handle(), size)
            .map_err(PresentError::Failed)?;
        read(buffer.pixels()).map_err(PresentError::Failed)?;

        buffer.busy.store(true, Ordering::Relaxed);
        self.surface.attach(Some(&buffer.buffer), 0, 0);
        if self.surface.version() >= 4 {
            self.surface.damage_buffer(0, 0, i32::MAX, i32::MAX);
        } else {
            self.surface.damage(0, 0, i32::MAX, i32::MAX);
        }
        self.surface.commit();
        self.flush()?;
        self.busy_since = None;
        Ok(Presented::Shown)
    }

    fn flush(&self) -> Result<(), PresentError> {
        self.connection
            .flush()
            .or_else(ignore_full_socket)
            .map_err(|err| {
                PresentError::Disconnected(format!("the Wayland connection is dead: {err}"))
            })
    }
}

impl Drop for ShmPresenter {
    fn drop(&mut self) {
        self.buffers.clear();
        self.flush().ok();
    }
}

/// Wait as long again as the buffers have been `busy`: a compositor that holds
/// on to all of them for long is probably not showing the window.
///
/// This does not count attempts, since the app may repaint many times while the
/// compositor waits for the next refresh of the monitor. The last picture would
/// then be shown much too late.
pub(super) fn retry_delay(busy: Duration) -> Duration {
    busy.clamp(FIRST_RETRY_DELAY, LAST_RETRY_DELAY)
}

/// The compositor is slow to read, but alive. winit flushes again later.
fn ignore_full_socket(
    err: wayland_backend::client::WaylandError,
) -> Result<(), wayland_backend::client::WaylandError> {
    match err {
        wayland_backend::client::WaylandError::Io(err)
            if err.kind() == std::io::ErrorKind::WouldBlock =>
        {
            Ok(())
        }
        err => Err(err),
    }
}

/// A buffer of `size` that the compositor is not using. The caller has checked
/// that there is one, or room for one.
fn free_buffer<'a>(
    buffers: &'a mut Vec<Buffer>,
    shm: &WlShm,
    queue: &QueueHandle<Globals>,
    size: [u32; 2],
) -> Result<&'a mut Buffer, String> {
    let free = |buffer: &Buffer| !buffer.is_busy();
    let index = if let Some(index) = buffers.iter().position(|b| free(b) && b.size == size) {
        index
    } else if let Some(index) = buffers.iter().position(free) {
        if !buffers[index].resize(queue, size)? {
            buffers[index] = Buffer::new(shm, queue, size)?;
        }
        index
    } else {
        buffers.push(Buffer::new(shm, queue, size)?);
        buffers.len() - 1
    };
    Ok(&mut buffers[index])
}

/// Memory shared with the compositor.
struct Buffer {
    buffer: WlBuffer,
    pool: WlShmPool,
    memory: MmapMut,
    size: [u32; 2],

    /// From when it is committed until the compositor releases it.
    busy: Arc<AtomicBool>,
}

impl Buffer {
    fn new(shm: &WlShm, queue: &QueueHandle<Globals>, size: [u32; 2]) -> Result<Self, String> {
        // Room to grow is free: memory costs nothing until it is written to.
        let bytes = byte_size(size)?;
        let bytes = (bytes + bytes / 2).min(i32::MAX as usize);
        let (file, memory) = shared_memory(bytes)
            .map_err(|err| format!("allocating {bytes} bytes for the window: {err}"))?;
        let pool = shm.create_pool(file.as_fd(), bytes as i32, queue, ());
        let busy = Arc::new(AtomicBool::new(false));
        let buffer = create_buffer(&pool, queue, size, &busy);
        Ok(Self {
            buffer,
            pool,
            memory,
            size,
            busy,
        })
    }

    /// Use the same memory for another size, which saves the kernel from
    /// clearing new memory for every step of a resize. Returns `false` if the
    /// memory is too small, or so large that it should be given back.
    fn resize(&mut self, queue: &QueueHandle<Globals>, size: [u32; 2]) -> Result<bool, String> {
        let bytes = byte_size(size)?;
        if bytes > self.memory.len() || bytes < self.memory.len() / 4 {
            return Ok(false);
        }
        self.buffer.destroy();
        self.buffer = create_buffer(&self.pool, queue, size, &self.busy);
        self.size = size;
        Ok(true)
    }

    fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Relaxed)
    }

    fn pixels(&mut self) -> &mut [u8] {
        let [width, height] = self.size.map(|side| side as usize);
        &mut self.memory[..width * height * BYTES_PER_PIXEL]
    }
}

impl Drop for Buffer {
    /// Allowed even while the compositor shows it, since it maps the memory
    /// itself and nobody writes to it any more.
    fn drop(&mut self) {
        self.buffer.destroy();
        self.pool.destroy();
    }
}

/// Wayland counts bytes in an `i32`.
fn byte_size([width, height]: [u32; 2]) -> Result<usize, String> {
    let bytes = u64::from(width) * u64::from(height) * BYTES_PER_PIXEL as u64;
    if bytes == 0 || bytes > i32::MAX as u64 {
        return Err(format!("a window cannot have {width}x{height} pixels"));
    }
    Ok(bytes as usize)
}

fn create_buffer(
    pool: &WlShmPool,
    queue: &QueueHandle<Globals>,
    [width, height]: [u32; 2],
    busy: &Arc<AtomicBool>,
) -> WlBuffer {
    pool.create_buffer(
        0,
        width as i32,
        height as i32,
        (width as usize * BYTES_PER_PIXEL) as i32,
        // Every compositor has to support this format.
        wl_shm::Format::Xrgb8888,
        queue,
        busy.clone(),
    )
}

fn shared_memory(bytes: usize) -> std::io::Result<(File, MmapMut)> {
    let file = File::from(rustix::fs::memfd_create(
        "eframe-window",
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
    )?);
    file.set_len(bytes as u64)?;
    // Lets the compositor read it without guarding against a crash.
    rustix::fs::fcntl_add_seals(&file, SealFlags::SHRINK | SealFlags::SEAL).ok();
    // SAFETY: nobody shrinks the file, and the compositor only reads it, which
    // it does not do between releasing the buffer and the next commit.
    let memory = unsafe { MmapMut::map_mut(&file)? };
    Ok((file, memory))
}

/// What the compositor offers.
#[derive(Default)]
struct Globals {
    shm: Option<WlShm>,

    /// The compositor has listed everything.
    complete: bool,
}

impl Dispatch<WlRegistry, ()> for Globals {
    fn event(
        globals: &mut Self,
        registry: &WlRegistry,
        event: wl_registry::Event,
        (): &(),
        _: &Connection,
        queue: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name, interface, ..
        } = event
        {
            if interface == WlShm::interface().name && globals.shm.is_none() {
                globals.shm = Some(registry.bind(name, 1, queue, ()));
            }
        }
    }
}

impl Dispatch<WlCallback, ()> for Globals {
    fn event(
        globals: &mut Self,
        _: &WlCallback,
        _: wl_callback::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        globals.complete = true;
    }
}

impl Dispatch<WlBuffer, Arc<AtomicBool>> for Globals {
    fn event(
        _: &mut Self,
        _: &WlBuffer,
        event: wl_buffer::Event,
        busy: &Arc<AtomicBool>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if matches!(event, wl_buffer::Event::Release) {
            busy.store(false, Ordering::Relaxed);
        }
    }
}

impl Dispatch<WlShm, ()> for Globals {
    fn event(
        _: &mut Self,
        _: &WlShm,
        _: wl_shm::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlShmPool, ()> for Globals {
    fn event(
        _: &mut Self,
        _: &WlShmPool,
        _: wl_shm_pool::Event,
        (): &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
