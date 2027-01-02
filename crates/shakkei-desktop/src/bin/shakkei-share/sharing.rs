//! The sign that a window is shared: an item in the tray for as long as it is, and a notification
//! at the start. Both lead to a small window with a button that ends it.

use anyhow::{Context, Result};
use futures_util::StreamExt;
use gtk4::prelude::*;
use gtk4::{glib, pango};
use tokio::sync::mpsc;
use zbus::zvariant::Value;

const ITEM_PATH: &str = "/StatusNotifierItem";
const WATCHER: &str = "org.kde.StatusNotifierWatcher";
const WATCHER_PATH: &str = "/StatusNotifierWatcher";
const NOTIFICATIONS: &str = "org.freedesktop.Notifications";
const NOTIFICATIONS_PATH: &str = "/org/freedesktop/Notifications";
/// The one KDE and GNOME show for it.
const ICON: &str = "media-record";
/// The actions of the notification: a click on it, and its button.
const OPEN: &str = "default";
const STOP: &str = "stop";

struct Texts {
    title: &'static str,
    body: &'static str,
    open: &'static str,
    stop: &'static str,
}

const ENGLISH: Texts = Texts {
    title: "Sharing a Window",
    body: "Others can see this window, even while this computer is not connected.",
    open: "Show",
    stop: "Stop Sharing",
};

const JAPANESE: Texts = Texts {
    title: "ウィンドウを共有中",
    body: "このウィンドウは相手に見えています。手元との接続が切れている間も続きます。",
    open: "表示",
    stop: "共有を停止",
};

enum Event {
    /// The user clicked on the item in the tray.
    Open,
    /// What allows the next window to come to the front.
    Token(String),
    Stop,
    /// The share is over.
    Ended,
}

/// Show that the window `title` is shared until the share ends, which closes standard input, or
/// the user ends it, which ends this.
pub(crate) async fn show(title: &str, japanese: bool) -> Result<()> {
    let texts = if japanese { &JAPANESE } else { &ENGLISH };
    let (sender, mut events) = mpsc::unbounded_channel();
    let ended = sender.clone();
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
        let _ = ended.send(Event::Ended);
    });
    let item = Item {
        events: sender.clone(),
        title: texts.title,
        window: title.to_owned(),
    };
    let conn = zbus::connection::Builder::session()?
        .serve_at(ITEM_PATH, item)?
        .build()
        .await?;
    // Without it the user could not end the share, so that must not go on.
    conn.call_method(
        Some(WATCHER),
        WATCHER_PATH,
        Some(WATCHER),
        "RegisterStatusNotifierItem",
        &ITEM_PATH,
    )
    .await
    .context("no tray")?;

    let proxy = zbus::Proxy::new(&conn, NOTIFICATIONS, NOTIFICATIONS_PATH, NOTIFICATIONS).await?;
    let mut signals = proxy.receive_all_signals().await?;
    // The tray has it too, so it is no loss if there are no notifications.
    let notification = notify(&proxy, texts, title).await.ok();

    let window = Window::new(texts, title, sender);
    loop {
        let event = tokio::select! {
            event = events.recv() => event,
            Some(signal) = signals.next() => match of_notification(&signal, notification) {
                None => continue,
                event => event,
            },
        };
        match event {
            Some(Event::Open) => window.0.present(),
            Some(Event::Token(token)) => window.0.set_startup_id(&token),
            Some(Event::Stop | Event::Ended) | None => break,
        }
    }
    window.0.set_visible(false);
    if let Some(id) = notification {
        let _ = proxy.call_method("CloseNotification", &id).await;
    }
    Ok(())
}

async fn notify(proxy: &zbus::Proxy<'_>, texts: &Texts, title: &str) -> zbus::Result<u32> {
    // Services with the capability `body-markup` read it.
    let body = format!("{}\n{}", glib::markup_escape_text(title), texts.body);
    let actions = vec![OPEN, texts.open, STOP, texts.stop];
    let hints = std::collections::HashMap::<&str, Value<'_>>::new();
    let arguments = (
        "Shakkei",
        0u32,
        ICON,
        texts.title,
        body,
        actions,
        hints,
        -1i32,
    );
    proxy.call("Notify", &arguments).await
}

/// What the user did with the notification `ours`.
fn of_notification(signal: &zbus::Message, ours: Option<u32>) -> Option<Event> {
    let body = signal.body();
    let (id, text): (u32, String) = body.deserialize().ok()?;
    if Some(id) != ours {
        return None;
    }
    match (signal.header().member()?.as_str(), text.as_str()) {
        ("ActivationToken", _) => Some(Event::Token(text)),
        ("ActionInvoked", STOP) => Some(Event::Stop),
        ("ActionInvoked", OPEN) => Some(Event::Open),
        _ => None,
    }
}

struct Window(gtk4::Window);

impl Window {
    fn new(texts: &Texts, title: &str, events: mpsc::UnboundedSender<Event>) -> Self {
        let label = |text: &str| {
            gtk4::Label::builder()
                .label(text)
                .wrap(true)
                .wrap_mode(pango::WrapMode::WordChar)
                .max_width_chars(40)
                .xalign(0.0)
                .build()
        };
        let name = label(title);
        name.add_css_class("heading");
        let stop = gtk4::Button::builder()
            .label(texts.stop)
            .css_classes(["destructive-action"])
            .build();
        stop.connect_clicked(move |_| {
            let _ = events.send(Event::Stop);
        });
        let content = crate::column();
        content.append(&name);
        content.append(&label(texts.body));
        content.append(&stop);
        let window = gtk4::Window::builder()
            .title(texts.title)
            .child(&content)
            .resizable(false)
            .hide_on_close(true)
            .build();
        Self(window)
    }
}

/// The item in the tray.
struct Item {
    events: mpsc::UnboundedSender<Event>,
    title: &'static str,
    /// The name of the shared window.
    window: String,
}

impl Item {
    fn send(&self, event: Event) {
        let _ = self.events.send(event);
    }
}

type Pixmaps = Vec<(i32, i32, Vec<u8>)>;

#[zbus::interface(name = "org.kde.StatusNotifierItem")]
impl Item {
    fn activate(&self, _x: i32, _y: i32) {
        self.send(Event::Open);
    }

    fn secondary_activate(&self, _x: i32, _y: i32) {
        self.send(Event::Open);
    }

    fn context_menu(&self, _x: i32, _y: i32) {
        self.send(Event::Open);
    }

    fn provide_xdg_activation_token(&self, token: String) {
        self.send(Event::Token(token));
    }

    #[zbus(property)]
    fn category(&self) -> &str {
        "SystemServices"
    }

    #[zbus(property)]
    fn id(&self) -> &str {
        "shakkei-share"
    }

    #[zbus(property)]
    fn title(&self) -> &str {
        self.title
    }

    #[zbus(property)]
    fn status(&self) -> &str {
        "Active"
    }

    #[zbus(property)]
    fn icon_name(&self) -> &str {
        ICON
    }

    #[zbus(property)]
    fn tool_tip(&self) -> (&str, Pixmaps, &str, &str) {
        (ICON, Vec::new(), self.title, &self.window)
    }

    #[zbus(property)]
    fn item_is_menu(&self) -> bool {
        false
    }
}
