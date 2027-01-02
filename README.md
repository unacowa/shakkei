# Shakkei

**Use the windows of apps running on another Linux machine as if they were local, with low delay.**

*Shakkei* (借景, "borrowed scenery") is the art of making a distant view part of your own garden.
Shakkei does that with windows: each app on the remote machine appears as its own window on your
desktop, next to your local ones, instead of inside a picture of a whole remote desktop. It is
made for desktop work (browsers, editors, terminals, CAD), not for games.

- Apps keep running when you disconnect, close the laptop or change networks, and their windows
  come back when you connect again.
- Small changes and scrolling go as exact tiles (SmartTile), large changes as H.264.
- Clipboard, drag and drop, notifications, sound, microphone, cameras and input methods work across the two.
- Remote apps can share a window of the session in a call, whose picture goes to them directly, or
  a whole screen of the client.
- One server per Unix user, which acts as that user's graphical session.

## Status

Early, and used daily by its author on one pair of machines: a server with an AMD GPU and a
client with an Intel GPU, both on Arch Linux with KDE Plasma (Wayland). Other combinations,
and running the Nix or `aarch64` builds, are untested. The protocol changes without notice, so
install the same version on both sides.

Known gaps: touchpad pinch, syncing Caps Lock and Num Lock,
input methods in X11 apps.

## Origin

Shakkei is a fork of [Oriel](https://github.com/KnollSigil/Oriel) by Knoll Sigil, whose design and
code it is built on. The name follows from Oriel's: an oriel is a window that juts out from the
wall for a better view. The two are separate projects now and do not talk to each other;
please report problems with Shakkei here, not there.

## Architecture

What each part must not know, and why, is in [ARCHITECTURE.md](ARCHITECTURE.md).

- **`shakkei-codec`**: The picture codec (SmartTile and H.264): pixels in, packets out.
- **`shakkei-proto`**: Shared wire protocol, stream framing, and ephemeral TLS/token handshake types.
- **`shakkei-server`**: Headless Wayland compositor (`smithay`) with embedded `Xwayland` (`X11Wm`) for remote X11 apps, SmartTile and H.264 encoding, virtual sink and source in the user's PipeWire, and QUIC server. Apps get GPU acceleration (OpenGL, Vulkan, Xwayland glamor) through `linux-dmabuf` on the first hardware render node EGL reports; pick another with `--render-node /dev/dri/renderD129` or turn it off with `--no-gpu` (both also accepted by `attach` when it starts a new server). Explicit sync (`linux-drm-syncobj`) is offered when the kernel driver supports it. Without `libEGL` or a usable GPU, apps fall back to software rendering.
  The server is the user's graphical session, as other compositors are ([systemd's description](https://systemd.io/DESKTOP_ENVIRONMENTS/)): it uses their D-Bus session bus, runtime directory and services, and refuses to start next to another graphical session. On the bus it serves `org.freedesktop.Notifications` itself: remote apps' notifications show on the client's desktop (the most recent wait for the next client while none is connected), and clicking one or its actions reaches the app. A click raises the app's window: the one it activates (`xdg-activation`, with the token it gets with the click or one of its own), else for a click on the notification itself its most recently focused window.
- **`shakkei-client`**: Rootless multi-window & unbounded `xdg_popup` Wayland client (`smithay-client-toolkit`), the matching decoders, and local PipeWire/PulseAudio bridge.

## Building

### Cargo

Install the system libraries first:

- **Arch Linux:** `sudo pacman -S --needed base-devel rust clang cmake wayland libxkbcommon gtk4 pipewire opus ffmpeg x264 xorg-xwayland`
- **Fedora / RHEL:** `sudo dnf install wayland-devel libxkbcommon-devel gtk4-devel pipewire-devel clang-devel cmake pulseaudio-utils xorg-x11-server-Xwayland mesa-libEGL`, and the headers of FFmpeg's `libavcodec` and `libavutil` and of `x264`
- **Ubuntu / Debian:** `sudo apt install libwayland-dev libxkbcommon-dev libgtk-4-dev libpipewire-0.3-dev libspa-0.2-dev libclang-dev libavcodec-dev libavutil-dev libx264-dev cmake pulseaudio-utils xwayland libegl1`

*(Pass `--no-default-features` to `shakkei-client` to build without GTK4, which reads the icons of windows and notifications and draws the statistics.)*

```bash
# Build all crates
cargo build --workspace

# Run all tests, including the loopback client/server tests in crates/shakkei-server/tests
cargo test --workspace
```

`shakkei-share`, which `shakkei-server` starts from its own directory to ask which window to share
and to show that one is, is part of `shakkei-desktop` and needs GTK4. Without it remote apps cannot share windows. The Nix
build of the server does not include it yet.

`shakkei-codec` builds the SmartTile encoder's GPU compute paths (wgpu, Vulkan) only with its
`gpu-encoder` feature, which the server enables. Built on its own
(`cargo build -p shakkei-client`, as the flake does), the client leaves them out; a
workspace build shares one `shakkei-codec`, so its client includes them.

### Nix / Lix

[`flake.nix`](flake.nix) builds both `shakkei-client` and `shakkei-server` using `nixos-26.11`
and `crane`, including native `x86_64-linux` / `aarch64-linux` outputs and `x86_64` → `aarch64`
cross-compilation without QEMU. Once dependencies are cached in `/nix/store`, rebuilds run
with `--offline`. Sources are scoped to `Cargo.toml`, `Cargo.lock`, and `crates` so
edits to docs or scripts do not invalidate build hashes.

```bash
# Native x86_64 builds
nix build --offline --no-link .#shakkei-client
nix build --offline --no-link .#shakkei-server

# Cross-compiled aarch64 builds (from x86_64, no QEMU)
nix build --offline --no-link .#shakkei-client-aarch64
nix build --offline --no-link .#shakkei-server-aarch64

# Dev shell (cargo, rustc, clippy, rustfmt, libclang, C deps)
nix develop
```

Runtime notes on non-NixOS hosts:
- `shakkei-server` links Nix's `libglvnd`, `vulkan-loader`, `mesa`, `libgbm`, and `libdrm` via
  `RUNPATH` (never `LD_LIBRARY_PATH`). When `/run/opengl-driver` is absent, its wrapper sets
  `__EGL_VENDOR_LIBRARY_DIRS`, `VK_DRIVER_FILES`, and `LIBGL_DRIVERS_PATH` and records them in
  `SHAKKEI_WRAPPER_UNSET_ENV` so `session.rs` strips them before spawning `Xwayland` or launched
  apps, keeping host apps on their native GPU drivers.
- Server tests spawn isolated PipeWire/WirePlumber/Xwayland daemons, so `doCheck = false` is
  set on `shakkei-server` in the flake; run them via CI or `nix develop`.
- `shakkei-server` still runs the host's `Xwayland` and `libEGL`-backed client apps on the host
  (so `Xwayland` and GPU drivers should be installed on the server host).

To deploy pushed builds to a remote host (such as immutable SteamOS), copy the signed closure
and flip a dedicated profile atomically (sign pre-existing closures once with
`sudo nix store sign -r -k <key> <path>` if you enable `secret-key-files` after building):

```bash
OUT=$(nix path-info --offline .#shakkei-client-aarch64)
nix copy --to 'ssh-ng://steamos@frame?remote-program=/nix/var/nix/profiles/default/bin/nix-daemon' "$OUT"
ssh steamos@frame "/nix/var/nix/profiles/default/bin/nix-env --profile ~/.local/state/nix/profiles/shakkei --set '$OUT'"
```

## Usage

Install `shakkei-server` on the machine whose apps you want to use, and `shakkei-client` where you
sit. The client reaches the server over SSH once, to get a connection URI, and then talks to
it directly over QUIC (UDP).

```bash
# Connect, optionally launching an app right away
shakkei-client connect user@host -- gnome-text-editor

# Without the client's SSH support: get a URI yourself and pass it on stdin
ssh user@host shakkei-server attach --host host | shakkei-client --uri -
```

### The server daemon

`shakkei-server attach` starts a per-user server daemon on first use and keeps it, with its
apps, running between connections; later `attach` calls reuse it. Its log is
`$XDG_RUNTIME_DIR/shakkei-server.log` on the server. Better start it from a systemd user unit
(`Type=notify`, `BindsTo=graphical-session.target`), which ends what the session started too.

- `shakkei-server stop` stops the daemon and closes its apps.
- After upgrading, a daemon from the old install may speak another protocol version than
  the new client. `attach` refuses to hand out a URI for a daemon that reports another
  version (daemons from before this check only get a warning, since they can't say);
  `shakkei-server attach --replace` stops it and starts the installed version.
- `--listen IP[:PORT[-END]]` on `attach` (or `shakkei-client connect --port`) picks the
  address and UDP port(s) a new daemon listens on; by default it is any free UDP port on
  all interfaces.

### Settings

Both sides read `~/.config/shakkei/config.toml` when they start; `shakkei-server config` and
`shakkei-client config` show every item with its value and what is wrong with the file. The
server reads `[presence]` and `[performance]`, the client `[client]`. Limits of the client, for
example:

```toml
[client]
max_scale = 0            # draw at most at 1, 1.5 or 2 times the size (0: as the display is)
max_quality = 90         # highest picture quality while something moves, 22 to 95
stream_limit_mbs = 0     # MB/s for windows (0: no limit)
transfer_limit_mbs = 0   # MB/s for copied and dragged files, each way (0: no limit)
camera = false           # let remote apps use the cameras of this computer
share_screen = false     # let remote apps ask to share a screen of this computer
max_screen_side = 2560   # longest side of a shared screen's picture in pixels, 640 to 3840
```

With `camera`, each camera of the client appears in the session under its own name, as a PipeWire
camera. It is open only while an app there uses it. Browsers look for PipeWire cameras when told
to: Chrome with `--enable-features=WebRtcPipeWireCamera`, Firefox with
`media.webrtc.camera.allow-pipewire` in `about:config`.

### Sharing windows and screens

`xdg-desktop-portal` has to know that Shakkei answers `ScreenCast`, with these two files in
`~/.local/share/xdg-desktop-portal` (or `/usr/share/xdg-desktop-portal`) on the server:

```ini
# portals/shakkei.portal
[portal]
DBusName=org.freedesktop.impl.portal.desktop.shakkei
Interfaces=org.freedesktop.impl.portal.Settings;org.freedesktop.impl.portal.ScreenCast;
```

```ini
# shakkei-portals.conf
[preferred]
default=kde;gtk;
org.freedesktop.impl.portal.Settings=shakkei;gtk;kde;
org.freedesktop.impl.portal.ScreenCast=shakkei;
```

An app that asks to share a window gets the one you pick, with its menus and nothing that lies over
it. Meanwhile there is an icon in the tray; a click on it shows which window it is and a button that
ends the share. The share goes on while the client is away, and ends with the window. If the app
takes a screen as well, and the client has one to share (see below), you can pick that instead.

An app that asks for a whole screen gets one of the client, with everything on it, if the client has
`share_screen`. The desktop of the client asks which one, shows that it is shared and can end that,
so it needs a `ScreenCast` portal as KDE and GNOME have. While the client is away, the app keeps the
last picture. The share goes on when the same client is back, and ends when another one comes, or
none within ten minutes. Chrome asks a second time as the share begins; so that you are asked only
once, the screen stays open for up to ten seconds after such an app is done with it. A larger
`max_screen_side` makes small text clearer, and costs the client more CPU time.

### Security model

- Every connection needs a single-use token that `attach` mints over SSH. Tokens expire
  after 60 seconds and, when the client asks for it (`connect` always does), only work from the client's TLS certificate.
- The client pins the server's ephemeral certificate by the SHA-256 fingerprint in the
  URI, so it only ever talks to the server that SSH vouched for.
- Tokens never appear in process arguments: the client takes URIs on stdin or from
  `$SHAKKEI_URI`.
- The server listens on all interfaces by default. A peer that has not authenticated must
  do so within 10 seconds, on a single stream with a 4 KiB request, and the server buffers
  at most 64 KiB from it until then. At most 32 such peers are served at a time, and a
  new one evicts the oldest from the address holding the most, so slow or stalled peers
  cannot keep honest clients out; one address (IPv6: /64) may hold at most 8. Peers must
  first prove their source address (a QUIC Retry) once half the slots are taken, or when
  their address already has one. Restrict `--listen` or firewall the port if the server
  should not be reachable from the network.
- An authenticated client can do whatever the server's user can: it can launch any
  command.

## License

MIT or Apache-2.0, at your option, as Oriel declares: see [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE). Both sides link [x264](https://www.videolan.org/developers/x264.html),
which is under the GPL, so binaries that include it must be distributed under the GPL's terms.
