//! A compositor for [`ShmPresenter`], and the part of winit that it relies on.
//! They run on the test's thread, so nothing happens unless a test asks for it.

use std::{
    ffi::CString,
    fs::File,
    os::{
        fd::OwnedFd,
        unix::{fs::FileExt as _, net::UnixStream},
    },
    ptr::NonNull,
    sync::Arc,
};

use raw_window_handle::{
    RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle,
};
use wayland_backend::{
    protocol::{Argument, Message},
    server::{
        Backend, ClientData, ClientId, GlobalHandler, GlobalId, Handle, ObjectData, ObjectId,
    },
};
use wayland_client::{
    globals::{registry_queue_init, GlobalListContents},
    protocol::{
        wl_compositor::WlCompositor, wl_registry::WlRegistry, wl_shm::WlShm, wl_surface::WlSurface,
    },
    Connection, Dispatch, EventQueue, Proxy as _, QueueHandle,
};

use super::super::shm_presenter::ShmPresenter;

/// What a window would show, read as the protocol says: by offset and stride
/// from the client's memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub size: [u32; 2],

    /// `0x00RRGGBB`, the top row first.
    pub pixels: Vec<u32>,
}

#[derive(Clone, Debug)]
struct Buffer {
    id: ObjectId,
    pool: ObjectId,
    memory: Arc<File>,
    offset: u64,
    size: [u32; 2],
    stride: u64,
    format: u32,
    destroyed: bool,
}

impl Buffer {
    fn read(&self) -> Picture {
        const XRGB8888: u32 = 1;
        assert_eq!(self.format, XRGB8888);
        let mut row = vec![0; self.size[0] as usize * 4];
        let mut pixels = Vec::new();
        for y in 0..u64::from(self.size[1]) {
            self.memory
                .read_exact_at(&mut row, self.offset + y * self.stride)
                .unwrap();
            pixels.extend(row.chunks_exact(4).map(|pixel| {
                u32::from_le_bytes([pixel[0], pixel[1], pixel[2], pixel[3]]) & 0x00ff_ffff
            }));
        }
        Picture {
            size: self.size,
            pixels,
        }
    }
}

/// The state of the compositor.
#[derive(Default)]
pub struct State {
    pools: Vec<(ObjectId, Arc<File>)>,
    pub pools_made: usize,
    buffers: Vec<Buffer>,
    attached: Option<ObjectId>,
    damaged: bool,

    /// The buffers that were committed and not released, with what they
    /// showed at that time.
    held: Vec<(Buffer, Picture)>,
    pub commits: usize,
    pub on_screen: Option<Picture>,
    client: Option<ClientId>,
    surface: Option<ObjectId>,
}

/// Stands for any object: its interface says what a request means.
struct Object;

impl ObjectData<State> for Object {
    fn request(
        self: Arc<Self>,
        _: &Handle,
        state: &mut State,
        client: ClientId,
        message: Message<ObjectId, OwnedFd>,
    ) -> Option<Arc<dyn ObjectData<State>>> {
        let interface = message.sender_id.interface();
        let request = interface.requests[message.opcode as usize].name;
        let sender = message.sender_id;
        let mut args = message.args.into_iter();
        match (interface.name, request) {
            ("wl_compositor", "create_surface") => {
                let Some(Argument::NewId(id)) = args.next() else {
                    unreachable!()
                };
                state.client = Some(client);
                state.surface = Some(id);
                return Some(self);
            }
            ("wl_shm", "create_pool") => {
                let (Some(Argument::NewId(id)), Some(Argument::Fd(fd)), Some(Argument::Int(size))) =
                    (args.next(), args.next(), args.next())
                else {
                    unreachable!()
                };
                let file = File::from(fd);
                assert!(file.metadata().unwrap().len() >= size as u64);
                state.pools.push((id, Arc::new(file)));
                state.pools_made += 1;
                return Some(self);
            }
            ("wl_shm_pool", "create_buffer") => {
                let Some(Argument::NewId(id)) = args.next() else {
                    unreachable!()
                };
                let mut int = || match args.next() {
                    Some(Argument::Int(value)) => value as u64,
                    Some(Argument::Uint(value)) => u64::from(value),
                    _ => unreachable!(),
                };
                let (offset, width, height, stride, format) = (int(), int(), int(), int(), int());
                let pool = state.pools.iter().find(|(id, _)| *id == sender).unwrap();
                state.buffers.push(Buffer {
                    id,
                    pool: pool.0.clone(),
                    memory: pool.1.clone(),
                    offset,
                    size: [width as u32, height as u32],
                    stride,
                    format: format as u32,
                    destroyed: false,
                });
                return Some(self);
            }
            ("wl_buffer", "destroy") => {
                state.buffers.retain(|buffer| buffer.id != sender);
                for (held, _) in &mut state.held {
                    held.destroyed |= held.id == sender;
                }
            }
            ("wl_surface", "attach") => {
                let Some(Argument::Object(id)) = args.next() else {
                    unreachable!()
                };
                state.attached = Some(id);
            }
            ("wl_surface", "damage" | "damage_buffer") => state.damaged = true,
            ("wl_surface", "commit") => {
                let id = state.attached.take().unwrap();
                assert!(std::mem::take(&mut state.damaged));
                let buffer = state.buffers.iter().find(|buffer| buffer.id == id).unwrap();
                assert!(
                    state.held.iter().all(|(held, _)| held.pool != buffer.pool),
                    "a buffer was used again before its release"
                );
                let picture = buffer.read();
                state.held.push((buffer.clone(), picture.clone()));
                state.on_screen = Some(picture);
                state.commits += 1;
            }
            _ => {}
        }
        None
    }

    fn destroyed(self: Arc<Self>, _: &Handle, _: &mut State, _: ClientId, _: ObjectId) {}
}

struct Global;

impl GlobalHandler<State> for Global {
    fn bind(
        self: Arc<Self>,
        _: &Handle,
        _: &mut State,
        _: ClientId,
        _: GlobalId,
        _: ObjectId,
    ) -> Arc<dyn ObjectData<State>> {
        Arc::new(Object)
    }
}

struct Client;

impl ClientData for Client {}

/// What winit has: the connection, and the window's surface.
struct Winit;

impl Dispatch<WlRegistry, GlobalListContents> for Winit {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: <WlRegistry as wayland_client::Proxy>::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
wayland_client::delegate_noop!(Winit: ignore WlCompositor);
wayland_client::delegate_noop!(Winit: ignore WlSurface);

pub struct Desktop {
    pub surface: WlSurface,
    _queue: EventQueue<Winit>,
    pub connection: Connection,
    backend: Option<Backend<State>>,
    pub state: State,
}

impl Desktop {
    /// `None` if libwayland is not installed.
    pub fn new() -> Option<Self> {
        Self::with_shm(true)
    }

    pub fn with_shm(shm: bool) -> Option<Self> {
        let (client, server) = UnixStream::pair().unwrap();
        let Ok(connection) = Connection::from_socket(client) else {
            eprintln!("skipped: libwayland-client is not installed");
            return None;
        };
        let mut backend = Backend::<State>::new().unwrap();
        let handle = backend.handle();
        handle
            .clone()
            .insert_client(server, Arc::new(Client))
            .unwrap();
        handle.create_global(WlCompositor::interface(), 6, Arc::new(Global));
        if shm {
            handle.create_global(WlShm::interface(), 1, Arc::new(Global));
        }

        // Only the start of winit waits for the compositor, on another thread.
        let mut state = State::default();
        let (surface, queue) = std::thread::scope(|scope| {
            let winit = scope.spawn(|| {
                let (globals, queue) = registry_queue_init::<Winit>(&connection).unwrap();
                let compositor: WlCompositor = globals.bind(&queue.handle(), 4..=6, ()).unwrap();
                let surface = compositor.create_surface(&queue.handle(), ());
                connection.flush().unwrap();
                (surface, queue)
            });
            while state.surface.is_none() {
                backend.dispatch_all_clients(&mut state).unwrap();
                backend.flush(None).unwrap();
                std::thread::yield_now();
            }
            winit.join().unwrap()
        });
        Some(Self {
            surface,
            _queue: queue,
            connection,
            backend: Some(backend),
            state,
        })
    }

    pub fn presenter(&self) -> ShmPresenter {
        let display = NonNull::new(self.connection.backend().display_ptr()).unwrap();
        let surface = self.surface.id().as_ptr();
        ShmPresenter::new(
            RawDisplayHandle::Wayland(WaylandDisplayHandle::new(display.cast())),
            RawWindowHandle::Wayland(WaylandWindowHandle::new(
                NonNull::new(surface).unwrap().cast(),
            )),
        )
        .unwrap()
    }

    /// The compositor handles what it was sent, and winit's event loop then
    /// reads what the compositor sent.
    pub fn run(&mut self) {
        if let Some(backend) = &mut self.backend {
            backend.dispatch_all_clients(&mut self.state).unwrap();
            backend.flush(None).unwrap();
        }
        self.read_socket();
    }

    pub fn read_socket(&self) {
        // Like winit's event loop, so without waiting.
        if let Some(guard) = self.connection.prepare_read() {
            guard.read().ok();
        }
    }

    pub fn held(&self) -> usize {
        self.state.held.len()
    }

    /// The oldest `count` buffers are not used any more. The client must not
    /// have touched them until now.
    pub fn release(&mut self, count: usize) {
        for (buffer, picture) in self.state.held.drain(..count) {
            assert_eq!(buffer.read(), picture, "a buffer changed while in use");
            if !buffer.destroyed {
                const RELEASE: u16 = 0;
                self.backend
                    .as_ref()
                    .unwrap()
                    .handle()
                    .send_event(Message {
                        sender_id: buffer.id,
                        opcode: RELEASE,
                        args: Default::default(),
                    })
                    .unwrap();
            }
        }
        self.run();
    }

    /// The compositor finds a fatal mistake in what the client sent.
    pub fn complain(&mut self) {
        let surface = self.state.surface.clone().unwrap();
        let backend = self.backend.as_mut().unwrap();
        backend
            .handle()
            .post_error(surface, 3, CString::new("no acquire point").unwrap());
        backend.flush(None).ok();
        self.read_socket();
    }

    pub fn crash(&mut self) {
        self.backend = None;
        self.read_socket();
    }
}
