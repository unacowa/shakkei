# Architecture

One server process per Unix user is that user's graphical session: a Wayland compositor that
has no screen, and sends each window to a client, which shows it as an ordinary local window.
Server and client are always the same version.

## Crates

| Crate | Does | Must not know |
|---|---|---|
| `shakkei-codec` | Pixels in, packets out, and back | Wayland, the network, windows, the settings file |
| `shakkei-proto` | What server and client say to each other; file transfer, settings, tracing | the codec, Smithay |
| `shakkei-desktop` | What a desktop's shell does for apps over D-Bus: notifications, settings, password store, app list, tray, media players, staying awake, and asking which window or screen to share. The session's end, and the end that shows them on the client's own bus | Smithay, the network (quinn), windows (more than their ids and names) |
| `shakkei-server` | The compositor, the session around it, and sending | the client |
| `shakkei-client` | Local windows, input, and receiving | the server, Smithay |

"Must not know" is the reason a crate is separate: a change that breaks it is a design change.
A part that cannot say in a line what it must not know is a module, not a crate.

## Rules

- **The compositor is one thread that owns its state.** No locks around it and no second thread
  that reads it. Other work gets values over a channel.
- **Compositor and sending meet in few places.** The compositor emits events and pictures and
  takes commands. It does not know quinn. Nothing of Smithay crosses except handles to frames.
- **Protocol handlers connect, they do not decide.** Smithay needs them all on one type; what
  they decide lives in parts that can be tested without a Wayland connection.
- **Time and settings are passed in** to whatever decides quality, pacing or rate, so that a
  simulated link can test it.
- **What was sent can be sent again.** Every event is either state, which a snapshot for a new
  or lagging client carries, or a one-off request, which is never dropped while one is pending.
  `CompositorEvent::replay` sorts every event into one of the two, `windows.rs` (the ledger)
  makes both the events of a change and the snapshot from the same state, and `resync.rs`
  holds back what must wait for a snapshot. That a window is maximized or fullscreen is state,
  as a client last had it, and the next client opens it so. That an app asks for it is a request.
- **No layer for one implementation.** No trait, process or crate without a second user.
- **No rules for single applications.**

## Inside the server

- `compositor.rs` has the state, `AppState`, and one file under `compositor/` for each role, which
  has that role's part of the state (a struct), what Smithay asks of it, and what the client's
  commands do to it. `handle_command` only says whose a command is. `AppState::new` starts
  nothing: `run.rs` lets apps in and keeps time, and `tests.rs` does without it, with real apps
  on a socket pair.
- `quic/` lets clients in (`accept`, `credentials`, `pending`), gives the display to one of them
  (`display`), and has that one's session: `session` is its loop, `bus` and `forward` are the
  way out, `inbox` the way in. `messages` is what is the same on both sides.
- `video/` sends the pictures of windows and popups, each on a stream of its own.
- Sharing a window in a call stays inside the session: the portal (`shakkei-desktop`'s `share`)
  asks the user with a small program of its own, `shakkei-share`, and the compositor's `share`
  draws the window it is told into a PipeWire stream. That happens on the compositor's thread,
  which has the windows, after their pictures went to the encoder, and on the GPU, which it does not
  wait for. A share ends when either side lets go of what joins them, or when the `shakkei-share`
  that shows it ends: nothing is shared that the user could not stop.
- A shared screen is the client's, and takes the way of a camera: the client asks its desktop's own
  portal, and sends H.264 on a stream of its own (`screen` on both sides). When it falls behind, it
  leaves pictures out before they are encoded. The server decodes them on a thread per share, into a
  PipeWire stream like that of a window.
- At the end the hosted password store goes first, then the compositor with the apps' display,
  then what the session put on the user's computer, and the connections last.

## The way of a picture

commit → take in → composite → newest per window → encode → QUIC → decode → pace →
newest per window → local commit. Popups go the same way: the control stream carries no
pictures but cursors, so that keys and messages do not wait behind one. A picture can arrive
before the message that opens its window, and waits for it in the client's mailbox. Each added step or thread switch costs latency: measure it.

An app's GPU buffer is taken in where it is: the encoder reads the app's memory, and the app gets
the buffer back when the last reader has dropped the frame. `gpu.rs` copies it first if the encoder
cannot read it, or if the app would have to wait for it (`app_frames.rs`).
