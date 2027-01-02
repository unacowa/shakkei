//! The session's `org.freedesktop.impl.portal.ScreenCast`: an app asks to see a window, the user
//! picks one in `shakkei-share`, a program shown like any other app of the session, and the app
//! gets a `PipeWire` stream of it. As long as that is there, `shakkei-share` shows that it is, and
//! lets the user end it.
//!
//! An app that asks for a whole screen gets that of the client, as the session has none. If a
//! window will do as well, `shakkei-share` offers both. There
//! the client's own desktop asks the user, shows that the screen is shared, and ends it.
//!
//! What the windows are, and the streams of them, is the business of whoever takes the
//! [`Request`]s, and that of the screen of whoever takes the [`ScreenRequest`]s. A share goes on
//! while its client is away, but none starts then, as nobody could pick.
//!
//! Apps ask twice for what the user sees as one share: for a preview, and for the real thing.
//! The second time they bring the `restore_data` of the first, which for [`RESTORE_TIME`] after
//! that share ended stands for the user's choice.

#![warn(
    unsafe_op_in_unsafe_fn,
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::undocumented_unsafe_blocks,
    clippy::unwrap_used
)]

use std::collections::HashMap;
use std::io::BufRead;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use shakkei_proto::WindowId;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::AbortHandle;
use tracing::{info, warn};
use zbus::zvariant::{ObjectPath, OwnedObjectPath, OwnedValue, Structure, Value};

/// The program that talks with the user, next to the server's own.
const PROGRAM: &str = "shakkei-share";
const VERSION: u32 = 6;
/// Of `AvailableSourceTypes`.
const SOURCE_MONITOR: u32 = 1;
const SOURCE_WINDOW: u32 = 2;
/// Of `AvailableCursorModes`: the stream is without the pointer, or tells where it is.
const CURSOR_HIDDEN: u32 = 1;
const CURSOR_METADATA: u32 = 4;
/// The most that is granted of `persist_mode`: while the app runs.
const PERSIST_WHILE_RUNNING: u32 = 1;
const RESTORE_VENDOR: &str = "SHAKKEI";
const RESTORE_VERSION: u32 = 1;

/// How long after a share ended the app may go on with it without asking the user.
const RESTORE_TIME: Duration = Duration::from_secs(10);
/// How long a stream may take to appear.
const START_TIMEOUT: Duration = Duration::from_secs(5);

/// The `response` of the portal's methods.
const SUCCESS: u32 = 0;
const CANCELLED: u32 = 1;
const FAILED: u32 = 2;

/// A window the user can pick.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Window {
    pub id: WindowId,
    pub title: String,
    pub app_id: String,
}

/// What [`PROGRAM`] is there for: the first line of its standard input, as JSON.
#[derive(Debug, Serialize, Deserialize)]
pub enum Question {
    /// Which window? It writes what the user [`Picked`] as JSON, or nothing. After the question come
    /// [`WindowPicture`]s, for as long as it takes to make them.
    Pick {
        /// Who asks, empty if unknown.
        app_id: String,
        windows: Vec<Window>,
        /// The user may pick the client's screen instead.
        with_screen: bool,
    },
    /// Show that this window is shared. It ends when the user ends the share, or when its
    /// standard input does, as the share is over.
    Sharing { title: String },
}

/// The answer to [`Question::Pick`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Picked {
    Window(WindowId),
    /// The client's. Its desktop asks which one.
    Screen,
}

/// What a window looks like, small.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowPicture {
    pub id: WindowId,
    pub width: u32,
    pub height: u32,
    /// Rows without gaps, with premultiplied alpha. Comes after a line with the rest.
    #[serde(skip)]
    pub bgra: Vec<u8>,
}

impl WindowPicture {
    /// The sides of the largest that is made.
    pub const MAX: (u32, u32) = (256, 144);

    fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = serde_json::to_vec(self)?;
        bytes.push(b'\n');
        bytes.extend_from_slice(&self.bgra);
        Ok(bytes)
    }

    /// The next one, until the input ends.
    pub fn read(input: &mut impl BufRead) -> Option<Self> {
        let mut line = String::new();
        input.read_line(&mut line).ok()?;
        let mut picture: Self = serde_json::from_str(&line).ok()?;
        let (width, height) = (picture.width, picture.height);
        if width > Self::MAX.0 || height > Self::MAX.1 {
            return None;
        }
        picture.bgra = vec![0; usize::try_from(width * height * 4).ok()?];
        input.read_exact(&mut picture.bgra).ok()?;
        Some(picture)
    }
}

/// A `PipeWire` stream that apps can connect to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Node {
    pub id: u32,
    pub serial: Option<u64>,
    pub width: i32,
    pub height: i32,
}

/// What the portal asks of whoever has the windows.
#[derive(Debug)]
pub enum Request {
    Windows {
        reply: oneshot::Sender<Vec<Window>>,
    },
    /// What the windows look like, one after the other, until nobody listens any more.
    Pictures {
        pictures: mpsc::UnboundedSender<WindowPicture>,
    },
    /// Make a stream of a window, and drop `started` if that fails.
    Start {
        window_id: WindowId,
        /// The app wants to know where the pointer is.
        with_pointer: bool,
        started: oneshot::Sender<Node>,
        /// Becomes true when the window is gone, and is dropped with the stream. That is there
        /// until nobody listens here any more, so that the app can be told first.
        ended: watch::Sender<bool>,
    },
}

/// Share the client's screen. `started` is dropped if the user refuses, or if there is no screen to
/// be had. The user is asked, and the screen shared, until nobody listens to `ended` any more.
#[derive(Debug)]
pub struct ScreenRequest {
    /// The pictures show the pointer.
    pub with_pointer: bool,
    pub started: oneshot::Sender<Node>,
    /// Becomes true when the user ended it, and is dropped with the stream, as in
    /// [`Request::Start`].
    pub ended: watch::Sender<bool>,
}

/// The screens of the client.
struct Screens {
    /// Whether there are any to share now.
    there: Box<dyn Fn() -> bool + Send + Sync>,
    ask: Box<dyn Fn(ScreenRequest) + Send + Sync>,
}

/// The answers to [`Request`]s, and how to start a program in the session.
struct Windows {
    ask: Box<dyn Fn(Request) + Send + Sync>,
    session_env: fn(&mut std::process::Command),
}

/// Screen sharing in one session. Clones share one state.
#[derive(Clone, Default)]
pub struct ScreenShare(Arc<Inner>);

#[derive(Default)]
struct Inner {
    state: Mutex<State>,
    windows: OnceLock<Windows>,
    screens: OnceLock<Screens>,
}

#[derive(Default)]
struct State {
    /// The connected client, by its generation.
    client: Option<u64>,
    /// By the object path the frontend gave it.
    sessions: HashMap<OwnedObjectPath, Session>,
    /// What an app may go on with, and when that share ended.
    ended: Vec<(Grant, Instant)>,
}

/// One app's use of the portal, from `CreateSession` to `Close`.
struct Session {
    /// The bus name of the frontend.
    owner: String,
    stage: Stage,
}

enum Stage {
    Created,
    Selected(Selection),
    /// The user is being asked.
    Asking(Task),
    Sharing {
        /// What lets the app go on with the share after it ended.
        grant: Option<Grant>,
        _task: Task,
    },
}

/// What an app asked for with `SelectSources`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Selection {
    /// Windows will do, or screens, or either.
    windows: bool,
    screens: bool,
    with_pointer: bool,
    persist: bool,
    /// The [`Grant::token`] it brought.
    token: Option<String>,
}

#[derive(Debug, Clone)]
struct Grant {
    token: String,
    what: Shared,
}

/// What the user chose to share.
#[derive(Debug, Clone)]
enum Shared {
    Window(WindowId),
    /// It stays open as long as this is there. To ask the client's desktop again would be to ask
    /// the user again.
    Screen(Stream),
}

impl Shared {
    fn source_type(&self) -> u32 {
        match self {
            Self::Window(_) => SOURCE_WINDOW,
            Self::Screen(_) => SOURCE_MONITOR,
        }
    }
}

/// A stream that is there.
#[derive(Debug, Clone)]
struct Stream {
    node: Node,
    /// Becomes true, or an error, when what it shows is gone.
    gone: watch::Receiver<bool>,
}

impl Stream {
    fn is_there(&self) -> bool {
        self.gone.has_changed().is_ok() && !*self.gone.borrow()
    }
}

/// A share that begins.
struct Opened {
    what: Shared,
    stream: Stream,
    /// What shows the user that it is there, if that is not the client's desktop.
    sign: Option<(Child, ChildStdin)>,
}

/// Ends with what keeps it, and with it the picker or the stream.
struct Task(AbortHandle);

impl Drop for Task {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl State {
    fn create(&mut self, path: OwnedObjectPath, owner: String) -> bool {
        if self.sessions.contains_key(&path) {
            return false;
        }
        let stage = Stage::Created;
        self.sessions.insert(path, Session { owner, stage });
        true
    }

    fn select(&mut self, path: &ObjectPath<'_>, selection: Selection) -> bool {
        match self.sessions.get_mut(path) {
            Some(session) if matches!(session.stage, Stage::Created) => {
                session.stage = Stage::Selected(selection);
                true
            }
            _ => false,
        }
    }

    /// What the app selected, if its share may start now.
    fn startable(&self, path: &ObjectPath<'_>) -> Option<Selection> {
        match &self.sessions.get(path)?.stage {
            Stage::Selected(selection) if self.client.is_some() => Some(selection.clone()),
            _ => None,
        }
    }

    /// `task` asks the user and shares from now on.
    fn ask(&mut self, path: &ObjectPath<'_>, task: Task) {
        if let Some(session) = self.sessions.get_mut(path) {
            session.stage = Stage::Asking(task);
        }
    }

    /// Forget the shares that ended too long ago to go on with.
    fn expire(&mut self, now: Instant) {
        self.ended
            .retain(|(_, at)| now.saturating_duration_since(*at) < RESTORE_TIME);
    }

    /// What `token` stands for. It does so once.
    fn restore(&mut self, token: &str, now: Instant) -> Option<Shared> {
        self.expire(now);
        let index = self.ended.iter().position(|(g, _)| g.token == token)?;
        Some(self.ended.swap_remove(index).0.what)
    }

    /// The stream is there. `false` if the session has ended meanwhile.
    fn shared(&mut self, path: &ObjectPath<'_>, grant: Option<Grant>) -> bool {
        let Some(session) = self.sessions.get_mut(path) else {
            return false;
        };
        match std::mem::replace(&mut session.stage, Stage::Created) {
            Stage::Asking(_task) => {
                session.stage = Stage::Sharing { grant, _task };
                true
            }
            other => {
                session.stage = other;
                false
            }
        }
    }

    /// Returns whether there was such a session. If the app is what ended it, at `by_app`, it may
    /// go on for a while.
    fn close(&mut self, path: &ObjectPath<'_>, by_app: Option<Instant>) -> bool {
        let Some(session) = self.sessions.remove(path) else {
            return false;
        };
        if let Stage::Sharing { grant, .. } = session.stage {
            self.ended.extend(grant.zip(by_app));
        }
        true
    }

    /// Stop asking the user, and start nothing.
    fn cancel(&mut self, path: &ObjectPath<'_>) {
        if let Some(session) = self.sessions.get_mut(path) {
            if matches!(session.stage, Stage::Asking(_)) {
                session.stage = Stage::Created;
            }
        }
    }

    fn detach(&mut self, generation: u64) {
        if self.client != Some(generation) {
            return;
        }
        self.client = None;
        let paths: Vec<OwnedObjectPath> = self.sessions.keys().cloned().collect();
        for path in paths {
            self.cancel(&path);
        }
    }
}

impl ScreenShare {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Who answers [`Request`]s from now on. `session_env` points a program at the session.
    /// Before this every share is refused.
    pub fn connect(
        &self,
        ask: impl Fn(Request) + Send + Sync + 'static,
        session_env: fn(&mut std::process::Command),
    ) {
        let ask = Box::new(ask);
        let _ = self.0.windows.set(Windows { ask, session_env });
    }

    /// Who answers [`ScreenRequest`]s from now on, and whether there is a screen to ask for.
    /// Before this every one is refused.
    pub fn connect_screen(
        &self,
        there: impl Fn() -> bool + Send + Sync + 'static,
        ask: impl Fn(ScreenRequest) + Send + Sync + 'static,
    ) {
        let (there, ask) = (Box::new(there), Box::new(ask));
        let _ = self.0.screens.set(Screens { there, ask });
    }

    fn has_screen(&self) -> bool {
        self.0
            .screens
            .get()
            .is_some_and(|screens| (screens.there)())
    }

    pub(crate) fn attach(&self, generation: u64) {
        self.state().client = Some(generation);
    }

    pub(crate) fn detach(&self, generation: u64) {
        self.state().detach(generation);
    }

    /// What answers the portal's frontend. Needs a Tokio runtime.
    pub(crate) fn backend(&self) -> Result<impl zbus::object_server::Interface> {
        Ok(Backend {
            share: self.clone(),
            runtime: tokio::runtime::Handle::try_current().context("no Tokio runtime")?,
        })
    }

    /// End the shares of a frontend that left the bus, which nobody could end any more.
    pub(crate) fn watch_frontend(&self, conn: &zbus::Connection) {
        let (share, conn) = (self.clone(), conn.clone());
        tokio::spawn(async move {
            let Ok(dbus) = zbus::fdo::DBusProxy::new(&conn).await else {
                return;
            };
            let Ok(mut owners) = dbus.receive_name_owner_changed().await else {
                return;
            };
            while let Some(change) = owners.next().await {
                let Ok(args) = change.args() else {
                    continue;
                };
                if args.new_owner().is_some() {
                    continue;
                }
                let name = args.name().as_str();
                let orphans: Vec<OwnedObjectPath> = {
                    let state = share.state();
                    let sessions = state.sessions.iter();
                    let orphans = sessions.filter(|(_, session)| session.owner == name);
                    orphans.map(|(path, _)| path.clone()).collect()
                };
                for path in orphans {
                    share.end(&conn, &path).await;
                }
            }
        });
    }

    /// End session `path`, which its app did not.
    async fn end(&self, conn: &zbus::Connection, path: &ObjectPath<'_>) {
        if self.state().close(path, None) {
            let _ = conn.object_server().remove::<SessionObject, _>(path).await;
        }
    }

    /// Ask whoever has the windows.
    async fn ask<T>(&self, request: impl FnOnce(oneshot::Sender<T>) -> Request) -> Option<T> {
        let (reply, answer) = oneshot::channel();
        (self.0.windows.get()?.ask)(request(reply));
        tokio::time::timeout(START_TIMEOUT, answer).await.ok()?.ok()
    }

    async fn windows(&self) -> Result<Vec<Window>> {
        let windows = self.ask(|reply| Request::Windows { reply }).await;
        windows.context("the compositor did not answer")
    }

    /// [`PROGRAM`], as an app of the session.
    fn program(&self) -> Result<Command> {
        let path = program_path().with_context(|| format!("{PROGRAM} is not installed"))?;
        let mut command = std::process::Command::new(path);
        if let Some(windows) = self.0.windows.get() {
            (windows.session_env)(&mut command);
        }
        Ok(command.into())
    }

    /// Show the user that `window_id` is shared, until the input returned with it is dropped.
    async fn show_sharing(&self, window_id: WindowId) -> Result<(Child, ChildStdin)> {
        let windows = self.windows().await?;
        let window = windows.into_iter().find(|window| window.id == window_id);
        let title = window.context("the window is gone")?.title;
        start(self.program()?, &Question::Sharing { title }).await
    }

    /// Let the user pick a window for the app `app_id`, or the client's screen. Dropping this takes
    /// the question back.
    async fn pick(&self, app_id: String, with_screen: bool) -> Result<Option<Picked>> {
        let windows = self.windows().await?;
        let ids: Vec<WindowId> = windows.iter().map(|w| w.id).collect();
        let mut command = self.program()?;
        command.stdout(Stdio::piped()).kill_on_drop(true);
        let question = Question::Pick {
            app_id,
            windows,
            with_screen,
        };
        let (picker, mut input) = start(command, &question).await?;
        // The user need not wait for them.
        let (pictures, mut made) = mpsc::unbounded_channel();
        if let Some(windows) = self.0.windows.get() {
            (windows.ask)(Request::Pictures { pictures });
        }
        let show = async move {
            while let Some(picture) = made.recv().await {
                input.write_all(&picture.to_bytes()?).await?;
            }
            anyhow::Ok(())
        };
        let mut answer = std::pin::pin!(picker.wait_with_output());
        let answer = tokio::select! {
            answer = &mut answer => answer,
            _ = show => answer.await,
        };
        let picked = serde_json::from_slice(&answer?.stdout).ok();
        Ok(picked.filter(|picked| match picked {
            Picked::Window(id) => ids.contains(id),
            Picked::Screen => with_screen,
        }))
    }

    /// Share a window. An error is the portal's response.
    async fn open_window(&self, window_id: WindowId, with_pointer: bool) -> Result<Opened, u32> {
        let (ended, gone) = watch::channel(false);
        let start = |started| Request::Start {
            window_id,
            with_pointer,
            started,
            ended,
        };
        let Some(node) = self.ask(start).await else {
            warn!("no stream of the window to share");
            return Err(FAILED);
        };
        // Nothing is shared that the user could not end.
        let sign = self.show_sharing(window_id).await.map_err(|err| {
            warn!(error = %format!("{err:#}"), "cannot show that a window is shared");
            FAILED
        })?;
        Ok(Opened {
            what: Shared::Window(window_id),
            stream: Stream { node, gone },
            sign: Some(sign),
        })
    }

    /// Share the client's screen: the one that is still open, or the one the user chooses now.
    async fn open_screen(&self, with_pointer: bool, open: Option<Stream>) -> Result<Opened, u32> {
        let stream = match open.filter(Stream::is_there) {
            Some(stream) => stream,
            None => {
                let (started, node) = oneshot::channel();
                let (ended, gone) = watch::channel(false);
                let screens = self.0.screens.get().ok_or(FAILED)?;
                (screens.ask)(ScreenRequest {
                    with_pointer,
                    started,
                    ended,
                });
                // The user may take as long as it takes.
                let Ok(node) = node.await else {
                    info!("the client shares no screen");
                    return Err(CANCELLED);
                };
                Stream { node, gone }
            }
        };
        Ok(Opened {
            what: Shared::Screen(stream.clone()),
            stream,
            sign: None,
        })
    }

    /// Share what the user chose `before`, or what they choose now.
    async fn open(
        &self,
        app_id: String,
        selection: &Selection,
        before: Option<Shared>,
    ) -> Result<Opened, u32> {
        let with_pointer = selection.with_pointer;
        match before {
            Some(Shared::Window(window_id)) if selection.windows => {
                return self.open_window(window_id, with_pointer).await;
            }
            Some(Shared::Screen(stream)) if selection.screens => {
                return self.open_screen(with_pointer, Some(stream)).await;
            }
            _ => {}
        }
        let picked = if selection.windows {
            let with_screen = selection.screens && self.has_screen();
            let picked = self.pick(app_id, with_screen).await.map_err(|err| {
                warn!(error = %format!("{err:#}"), "cannot ask what to share");
                FAILED
            })?;
            picked.ok_or_else(|| {
                info!("the user shares nothing");
                CANCELLED
            })?
        } else {
            Picked::Screen
        };
        match picked {
            Picked::Window(window_id) => self.open_window(window_id, with_pointer).await,
            Picked::Screen => self.open_screen(with_pointer, None).await,
        }
    }

    /// Start to share for session `path`, tell `reply`, and stay until the share ends.
    async fn run(
        self,
        conn: zbus::Connection,
        path: OwnedObjectPath,
        app_id: String,
        selection: Selection,
        reply: oneshot::Sender<Result<Results, u32>>,
    ) {
        let token = selection.token.as_deref();
        let before = token.and_then(|token| self.state().restore(token, Instant::now()));
        let restored = before.is_some();
        let opened = self.open(app_id, &selection, before).await;
        let Opened { what, stream, sign } = match opened {
            Ok(opened) => opened,
            Err(response) => {
                let _ = reply.send(Err(response));
                return;
            }
        };
        let Stream { node, mut gone } = stream;
        let source_type = what.source_type();
        let token = selection.persist.then(new_token).flatten();
        let token_to_tell = token.clone();
        let grant = token.map(|token| Grant { token, what });
        if !self.state().shared(&path, grant) {
            return;
        }
        info!(
            source_type,
            width = node.width,
            height = node.height,
            restored,
            "sharing"
        );
        let _ = reply.send(Ok(started(node, source_type, token_to_tell)));

        let (mut sign, _input) = sign.unzip();
        let sign_ended = async {
            match &mut sign {
                Some(sign) => sign.wait().await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            // An error is the end of the stream.
            _ = gone.wait_for(|gone| *gone) => {
                info!("a share ends, as what it shows or its stream is gone");
            }
            status = sign_ended => {
                let by_user = status.is_ok_and(|status| status.success());
                info!(by_user, "a share ends, as nothing shows it any more");
            }
        }
        // Without this the app would show the last picture forever.
        let _ = conn
            .emit_signal(None::<()>, &path, SESSION_INTERFACE, "Closed", &())
            .await;
        // On another task: this one ends with the session.
        tokio::spawn(async move { self.end(&conn, &path).await });
    }
}

/// Start [`PROGRAM`] with `question`. Its input ends with what is returned.
async fn start(mut command: Command, question: &Question) -> Result<(Child, ChildStdin)> {
    let mut program = command
        .stdin(Stdio::piped())
        .spawn()
        .with_context(|| format!("{PROGRAM} did not start"))?;
    let mut input = program.stdin.take().context("no standard input")?;
    let mut question = serde_json::to_vec(question)?;
    question.push(b'\n');
    input.write_all(&question).await?;
    Ok((program, input))
}

/// One that no other app can guess.
fn new_token() -> Option<String> {
    let mut bytes = [0; 16];
    let flags = rustix::rand::GetRandomFlags::empty();
    let filled = rustix::rand::getrandom(&mut bytes, flags).ok()?;
    (filled == bytes.len()).then(|| format!("{:032x}", u128::from_ne_bytes(bytes)))
}

/// Where [`PROGRAM`] is installed.
fn program_path() -> Option<PathBuf> {
    let path = std::env::current_exe().ok()?.with_file_name(PROGRAM);
    path.is_file().then_some(path)
}

/// What `options` of `SelectSources` ask for; `None` if that is not to be had.
fn selection(options: &HashMap<String, OwnedValue>) -> Option<Selection> {
    let number = |key| options.get(key).and_then(|v| u32::try_from(v).ok());
    let types = number("types").unwrap_or(SOURCE_MONITOR);
    let (windows, screens) = (types & SOURCE_WINDOW != 0, types & SOURCE_MONITOR != 0);
    if !windows && !screens {
        return None;
    }
    Some(Selection {
        windows,
        screens,
        with_pointer: number("cursor_mode") == Some(CURSOR_METADATA),
        persist: number("persist_mode").unwrap_or_default() >= PERSIST_WHILE_RUNNING,
        token: options.get("restore_data").and_then(restore_token),
    })
}

/// The token in a `restore_data` of ours.
fn restore_token(data: &OwnedValue) -> Option<String> {
    let data: &Structure<'_> = data.downcast_ref().ok()?;
    let [vendor, version, value] = data.fields() else {
        return None;
    };
    let ours = vendor.downcast_ref::<&str>().ok()? == RESTORE_VENDOR
        && version.downcast_ref::<u32>().ok()? == RESTORE_VERSION;
    let Value::Value(value) = value else {
        return None;
    };
    ours.then(|| value.downcast_ref::<String>().ok()).flatten()
}

type Results = HashMap<&'static str, Value<'static>>;

/// The results of a `Start` that succeeded. With `token` the app can go on with the share later.
fn started(node: Node, source_type: u32, token: Option<String>) -> Results {
    let mut stream = HashMap::from([
        ("size", Value::from((node.width, node.height))),
        ("source_type", Value::from(source_type)),
    ]);
    if let Some(serial) = node.serial {
        stream.insert("pipewire-serial", Value::from(serial));
    }
    let mut results = HashMap::from([("streams", Value::from(vec![(node.id, stream)]))]);
    let mut persist_mode = 0u32;
    if let Some(token) = token {
        persist_mode = PERSIST_WHILE_RUNNING;
        let token = Value::Value(Box::new(Value::from(token)));
        let data = (RESTORE_VENDOR, RESTORE_VERSION, token);
        results.insert("restore_data", Value::from(data));
    }
    results.insert("persist_mode", Value::from(persist_mode));
    results
}

struct Backend {
    share: ScreenShare,
    runtime: tokio::runtime::Handle,
}

#[zbus::interface(name = "org.freedesktop.impl.portal.ScreenCast")]
impl Backend {
    async fn create_session(
        &self,
        #[zbus(header)] header: zbus::message::Header<'_>,
        #[zbus(connection)] conn: &zbus::Connection,
        _handle: OwnedObjectPath,
        session_handle: OwnedObjectPath,
        _app_id: String,
        _options: HashMap<String, OwnedValue>,
    ) -> (u32, Results) {
        let owner = header.sender().map(ToString::to_string);
        let created = self
            .share
            .state()
            .create(session_handle.clone(), owner.unwrap_or_default());
        if !created {
            return (FAILED, Results::new());
        }
        let object = SessionObject {
            share: self.share.clone(),
            runtime: self.runtime.clone(),
        };
        let id = session_handle.to_string();
        if let Err(err) = conn.object_server().at(session_handle, object).await {
            warn!(error = %err, "no object for a screen sharing session");
            return (FAILED, Results::new());
        }
        (SUCCESS, HashMap::from([("session_id", Value::from(id))]))
    }

    fn select_sources(
        &self,
        _handle: OwnedObjectPath,
        session_handle: OwnedObjectPath,
        _app_id: String,
        options: HashMap<String, OwnedValue>,
    ) -> (u32, Results) {
        let Some(selection) = selection(&options) else {
            info!("an app asks for something else than a window or a screen");
            return (FAILED, Results::new());
        };
        let selected = self.share.state().select(&session_handle, selection);
        (if selected { SUCCESS } else { FAILED }, Results::new())
    }

    async fn start(
        &self,
        #[zbus(connection)] conn: &zbus::Connection,
        handle: OwnedObjectPath,
        session_handle: OwnedObjectPath,
        app_id: String,
        _parent_window: String,
        _options: HashMap<String, OwnedValue>,
    ) -> (u32, Results) {
        let started_or_not = {
            let mut state = self.share.state();
            let Some(selection) = state.startable(&session_handle) else {
                info!(
                    connected = state.client.is_some(),
                    "a request to share is refused"
                );
                return (FAILED, Results::new());
            };
            let (reply, started_or_not) = oneshot::channel();
            let path = session_handle.clone();
            let run = self
                .share
                .clone()
                .run(conn.clone(), path, app_id, selection, reply);
            // It waits for the lock if it gets to change the session's stage before this does.
            let task = Task(self.runtime.spawn(run).abort_handle());
            state.ask(&session_handle, task);
            started_or_not
        };
        let request = RequestObject {
            share: self.share.clone(),
            session: session_handle,
        };
        let objects = conn.object_server();
        let _ = objects.at(&handle, request).await;
        // No answer: the app or the client went away while the user was asked.
        let answer = started_or_not.await.unwrap_or(Err(CANCELLED));
        let _ = objects.remove::<RequestObject, _>(&handle).await;
        match answer {
            Ok(results) => (SUCCESS, results),
            Err(response) => (response, Results::new()),
        }
    }

    #[zbus(property)]
    fn available_source_types(&self) -> u32 {
        if program_path().is_some() {
            SOURCE_MONITOR | SOURCE_WINDOW
        } else {
            SOURCE_MONITOR
        }
    }

    #[zbus(property)]
    fn available_cursor_modes(&self) -> u32 {
        CURSOR_HIDDEN | CURSOR_METADATA
    }

    #[zbus(property, name = "version")]
    fn version(&self) -> u32 {
        VERSION
    }
}

const SESSION_INTERFACE: &str = "org.freedesktop.impl.portal.Session";

/// A session on the bus. Its signal `Closed` is sent by [`ScreenShare::run`].
struct SessionObject {
    share: ScreenShare,
    runtime: tokio::runtime::Handle,
}

#[zbus::interface(name = "org.freedesktop.impl.portal.Session")]
impl SessionObject {
    fn close(
        &self,
        #[zbus(header)] header: zbus::message::Header<'_>,
        #[zbus(connection)] conn: &zbus::Connection,
    ) {
        let Some(path) = header.path().map(|path| path.to_owned()) else {
            return;
        };
        // At once, as the app may go on with the share right after.
        self.share.state().close(&path, Some(Instant::now()));
        let (share, conn) = (self.share.clone(), conn.clone());
        // Not here: the object would wait for its own call to end.
        self.runtime.spawn(async move {
            let _ = conn.object_server().remove::<SessionObject, _>(&path).await;
            tokio::time::sleep(RESTORE_TIME).await;
            share.state().expire(Instant::now());
        });
    }

    #[zbus(signal)]
    async fn closed(emitter: &zbus::object_server::SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(property, name = "version")]
    fn version(&self) -> u32 {
        1
    }
}

/// The question a `Start` puts to the user.
struct RequestObject {
    share: ScreenShare,
    session: OwnedObjectPath,
}

#[zbus::interface(name = "org.freedesktop.impl.portal.Request")]
impl RequestObject {
    fn close(&self) {
        self.share.state().cancel(&self.session);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(name: &str) -> OwnedObjectPath {
        OwnedObjectPath::try_from(format!("/session/{name}")).unwrap()
    }

    fn grant(token: &str, window_id: WindowId) -> Grant {
        let (token, what) = (token.into(), Shared::Window(window_id));
        Grant { token, what }
    }

    /// The window that `token` brings back.
    fn restored(state: &mut State, token: &str, now: Instant) -> Option<WindowId> {
        state.restore(token, now).map(|what| match what {
            Shared::Window(window_id) => window_id,
            Shared::Screen(_) => panic!("a screen"),
        })
    }

    /// A task that only ends when it is aborted.
    fn task() -> (Task, tokio::task::JoinHandle<()>) {
        let run = tokio::spawn(std::future::pending());
        (Task(run.abort_handle()), run)
    }

    /// The state with a client, and a session in which the user is asked.
    fn asking(name: &str) -> (State, tokio::task::JoinHandle<()>) {
        let mut state = State {
            client: Some(1),
            ..State::default()
        };
        assert!(state.create(path(name), "frontend".into()));
        assert!(state.select(&path(name), Selection::default()));
        let (task, run) = task();
        state.ask(&path(name), task);
        (state, run)
    }

    fn options(list: &[(&str, Value<'_>)]) -> HashMap<String, OwnedValue> {
        let owned = |(key, value): &(&str, Value<'_>)| {
            (String::from(*key), OwnedValue::try_from(value).unwrap())
        };
        list.iter().map(owned).collect()
    }

    #[tokio::test]
    async fn a_share_starts_once_and_in_order() {
        let mut state = State::default();
        let (a, b) = (path("a"), path("b"));
        assert!(!state.select(&a, Selection::default()), "no such session");
        assert!(state.create(a.clone(), "frontend".into()));
        assert!(!state.create(a.clone(), "frontend".into()));
        assert_eq!(state.startable(&a), None, "nothing selected");
        assert!(state.select(&a, Selection::default()));
        assert!(!state.select(&a, Selection::default()));
        assert_eq!(state.startable(&b), None);

        assert_eq!(state.startable(&a), None, "nobody there to ask");
        state.client = Some(1);
        assert!(state.startable(&a).is_some());
        assert!(!state.shared(&a, None), "the user was not asked");
        let (task, _run) = task();
        state.ask(&a, task);
        assert_eq!(state.startable(&a), None, "twice");
        assert!(state.shared(&a, None));
        assert_eq!(state.startable(&a), None, "twice");

        assert!(state.close(&a, None));
        assert!(!state.close(&a, None));
    }

    #[tokio::test]
    async fn the_question_goes_with_the_client_but_not_the_share() {
        let (mut state, asked) = asking("asking");
        let sharing = path("sharing");
        assert!(state.create(sharing.clone(), "frontend".into()));
        assert!(state.select(&sharing, Selection::default()));
        let (task, mut shared) = task();
        state.ask(&sharing, task);
        assert!(state.shared(&sharing, None));

        // Another client took over before the old one was gone.
        state.client = Some(2);
        state.detach(1);
        assert!(!asked.is_finished());
        state.detach(2);
        assert!(asked.await.unwrap_err().is_cancelled());
        let soon = Duration::from_millis(50);
        assert!(tokio::time::timeout(soon, &mut shared).await.is_err());
        assert!(!state.shared(&path("asking"), None));

        state.close(&sharing, None);
        assert!(shared.await.unwrap_err().is_cancelled());
    }

    #[tokio::test]
    async fn an_app_may_go_on_with_a_share_for_a_while() {
        let end = Instant::now();
        let ended = |by_app| {
            let (mut state, _run) = asking("a");
            assert!(state.shared(&path("a"), Some(grant("token", 7))));
            let running = restored(&mut state, "token", end);
            assert_eq!(running, None, "the share has not ended");
            state.close(&path("a"), by_app);
            state
        };
        let in_time = end + RESTORE_TIME - Duration::from_millis(1);
        let mut state = ended(Some(end));
        assert_eq!(restored(&mut state, "other", in_time), None);
        assert_eq!(restored(&mut state, "token", in_time), Some(7));
        assert_eq!(restored(&mut state, "token", in_time), None, "twice");
        let (mut late, mut closed) = (ended(Some(end)), ended(None));
        assert_eq!(restored(&mut late, "token", end + RESTORE_TIME), None);
        assert_eq!(restored(&mut closed, "token", end), None, "window closed");
    }

    #[test]
    fn an_app_gets_the_kinds_it_asked_for() {
        let kinds = |list: &[_]| selection(&options(list)).map(|s| (s.windows, s.screens));
        let types = |types: u32| kinds(&[("types", types.into())]);
        assert_eq!(kinds(&[]), Some((false, true)), "the portal's default");
        assert_eq!(types(SOURCE_MONITOR), Some((false, true)));
        assert_eq!(types(SOURCE_WINDOW), Some((true, false)));
        assert_eq!(types(SOURCE_MONITOR | SOURCE_WINDOW), Some((true, true)));
        assert_eq!(types(4), None, "a virtual screen");
    }

    #[test]
    fn a_screen_stays_open_only_as_long_as_the_app_may_go_on_with_it() {
        let node = Node {
            id: 5,
            serial: None,
            width: 7,
            height: 8,
        };
        let (ended, gone) = watch::channel(false);
        let what = Shared::Screen(Stream { node, gone });
        let token = String::from("token");
        let end = Instant::now();
        let mut state = State {
            ended: vec![(Grant { token, what }, end)],
            ..State::default()
        };
        state.expire(end + RESTORE_TIME / 2);
        assert!(!ended.is_closed());
        let Some(Shared::Screen(stream)) = state.restore("token", end) else {
            panic!("the screen is not open any more");
        };
        assert!(stream.is_there());
        ended.send_replace(true);
        assert!(!stream.is_there(), "the user ended it");

        let (ended, gone) = watch::channel(false);
        let what = Shared::Screen(Stream { node, gone });
        let token = String::from("token");
        state.ended.push((Grant { token, what }, end));
        state.expire(end + RESTORE_TIME);
        assert!(ended.is_closed());
    }

    #[tokio::test]
    async fn a_screen_that_is_still_open_serves_an_app_that_takes_either() {
        let share = ScreenShare::default();
        assert!(!share.has_screen());
        let asked = Arc::new(Mutex::new(Vec::new()));
        let asks = Arc::clone(&asked);
        share.connect_screen(|| true, move |request| asks.lock().unwrap().push(request));
        assert!(share.has_screen());
        let node = Node {
            id: 5,
            serial: None,
            width: 7,
            height: 8,
        };
        let (_ended, gone) = watch::channel(false);
        let before = Some(Shared::Screen(Stream { node, gone }));
        let either = Selection {
            windows: true,
            screens: true,
            ..Selection::default()
        };
        let opened = share.open(String::new(), &either, before).await;
        let opened = opened.ok().unwrap();
        assert_eq!(opened.stream.node, node);
        assert_eq!(opened.what.source_type(), SOURCE_MONITOR);
        assert!(asked.lock().unwrap().is_empty(), "asked again");
    }

    #[test]
    fn pictures_follow_the_question() {
        let picture = |id, width: u32, height: u32| WindowPicture {
            id,
            width,
            height,
            // Line ends among the pixels are no line ends.
            bgra: vec![b'\n'; (width * height * 4) as usize],
        };
        let sent = [picture(1, 3, 2), picture(2, 1, 1)];
        let bytes: Vec<u8> = sent.iter().flat_map(|p| p.to_bytes().unwrap()).collect();
        let mut input = bytes.as_slice();
        let read = std::iter::from_fn(|| WindowPicture::read(&mut input));
        assert_eq!(read.collect::<Vec<_>>(), sent);
        // One that is cut off is none.
        assert_eq!(
            WindowPicture::read(&mut &bytes[..bytes.len() - 1][..40]),
            None
        );
        let large = picture(3, WindowPicture::MAX.0 + 1, 1).to_bytes().unwrap();
        assert_eq!(WindowPicture::read(&mut large.as_slice()), None);
    }

    #[test]
    fn what_a_share_returns_restores_it_later() {
        let node = Node {
            id: 5,
            serial: Some(6),
            width: 7,
            height: 8,
        };
        let mut results = started(node, SOURCE_WINDOW, Some("token".into()));
        // Not for longer than the app runs, even if it asked for that.
        assert_eq!(results["persist_mode"], Value::from(1u32));
        let data = results.remove("restore_data").unwrap();
        let again = [
            ("types", Value::from(SOURCE_WINDOW)),
            ("persist_mode", Value::from(2u32)),
            ("cursor_mode", Value::from(CURSOR_METADATA)),
            ("restore_data", data),
        ];
        let expected = Selection {
            windows: true,
            screens: false,
            with_pointer: true,
            persist: true,
            token: Some("token".into()),
        };
        assert_eq!(selection(&options(&again)), Some(expected));

        let results = started(node, SOURCE_MONITOR, None);
        assert_eq!(results["persist_mode"], Value::from(0u32));
        assert!(!results.contains_key("restore_data"));
        for (vendor, version) in [("KDE", 1u32), (RESTORE_VENDOR, 2)] {
            let token = Value::Value(Box::new("token".into()));
            let data = OwnedValue::try_from(Value::from((vendor, version, token))).unwrap();
            assert_eq!(restore_token(&data), None, "{vendor} {version}");
        }
        assert_eq!(restore_token(&OwnedValue::from(1u32)), None);
    }
}
