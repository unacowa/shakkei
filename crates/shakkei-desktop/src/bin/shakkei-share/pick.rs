//! Asks the user which window to share, or the whole screen.

use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;

use gtk4::prelude::*;
use gtk4::{gdk, gio, glib, graphene, pango};
use shakkei_desktop::share::{Picked, Window, WindowPicture};
use shakkei_proto::WindowId;
use tokio::sync::mpsc;

use crate::MARGIN;

const ICON_SIZE: i32 = 32;
/// Of a [`WindowPicture`] per logical one, so that it is sharp on most screens.
const PIXELS: u32 = 2;

struct Texts {
    title: &'static str,
    /// Before and after the name of the app that asks.
    asks: (&'static str, &'static str),
    /// The same two if the screen is there to pick as well.
    title_either: &'static str,
    asks_either: (&'static str, &'static str),
    /// The name of the client's screen, and what it means to pick it.
    screen: (&'static str, &'static str),
    unknown_app: &'static str,
    no_windows: &'static str,
    cancel: &'static str,
    share: &'static str,
}

const ENGLISH: Texts = Texts {
    title: "Share a Window",
    asks: ("Choose the window to show in ", "."),
    title_either: "Share a Window or the Screen",
    asks_either: ("Choose what to show in ", "."),
    screen: (
        "Whole screen of this computer",
        "Everything on the screen in front of you",
    ),
    unknown_app: "an app of unknown name",
    no_windows: "No window is open.",
    cancel: "Cancel",
    share: "Share",
};

const JAPANESE: Texts = Texts {
    title: "ウィンドウの共有",
    asks: ("", "に見せるウィンドウを選んでください。"),
    title_either: "ウィンドウか画面の共有",
    asks_either: ("", "に見せるものを選んでください。"),
    screen: (
        "手元のパソコンの画面全体",
        "目の前の画面に映るものがすべて見えます。",
    ),
    unknown_app: "名前の分からないアプリ",
    no_windows: "開いているウィンドウがありません。",
    cancel: "キャンセル",
    share: "共有",
};

/// Ask, for the app `app_id`, until the user has decided.
pub(crate) fn ask(
    app_id: &str,
    windows: &[Window],
    with_screen: bool,
    japanese: bool,
) -> Option<Picked> {
    let texts = if japanese { &JAPANESE } else { &ENGLISH };
    let (title, asks) = if with_screen {
        (texts.title_either, texts.asks_either)
    } else {
        (texts.title, texts.asks)
    };
    let apps = gio::AppInfo::all();

    let asking = app_info(&apps, app_id).map(|app| app.display_name().to_string());
    let asking = asking.or_else(|| Some(app_id.to_owned()).filter(|id| !id.is_empty()));
    let asking = asking.as_deref().unwrap_or(texts.unknown_app);
    let heading = gtk4::Label::builder()
        .label(format!("{}{asking}{}", asks.0, asks.1))
        .wrap(true)
        .xalign(0.0)
        .build();

    let list = gtk4::ListBox::builder()
        .selection_mode(gtk4::SelectionMode::Single)
        .activate_on_single_click(false)
        .css_classes(["boxed-list"])
        .build();
    list.set_placeholder(Some(&gtk4::Label::new(Some(texts.no_windows))));
    let mut choices = Vec::new();
    if with_screen {
        let icon = gtk4::Image::from_icon_name("video-display");
        let (name, meaning) = texts.screen;
        list.append(&row(&picture_area(), &icon, name, meaning));
        choices.push(Picked::Screen);
    }
    let mut pictures = HashMap::new();
    for window in windows {
        let picture = picture_area();
        list.append(&window_row(window, &picture, &apps));
        choices.push(Picked::Window(window.id));
        pictures.insert(window.id, picture);
    }
    fill(pictures);
    let scrolled = gtk4::ScrolledWindow::builder()
        .child(&list)
        .vexpand(true)
        .hscrollbar_policy(gtk4::PolicyType::Never)
        .build();

    let content = crate::column();
    content.append(&heading);
    content.append(&scrolled);

    let cancel = gtk4::Button::with_label(texts.cancel);
    let share = gtk4::Button::builder()
        .label(texts.share)
        .sensitive(false)
        .css_classes(["suggested-action"])
        .build();
    let header = gtk4::HeaderBar::builder().show_title_buttons(false).build();
    header.pack_start(&cancel);
    header.pack_end(&share);
    let dialog = gtk4::Window::builder()
        .title(title)
        .titlebar(&header)
        .child(&content)
        .default_width(560)
        .default_height(480)
        .build();

    let main_loop = glib::MainLoop::new(None, false);
    let picked = Rc::new(Cell::new(None));
    let pick = {
        let (picked, dialog) = (Rc::clone(&picked), dialog.clone());
        move |row: Option<gtk4::ListBoxRow>| {
            let index = row.and_then(|row| usize::try_from(row.index()).ok());
            picked.set(index.and_then(|index| choices.get(index).copied()));
            dialog.close();
        }
    };
    let button = share.clone();
    list.connect_selected_rows_changed(move |list| {
        button.set_sensitive(list.selected_row().is_some());
    });
    let on_share = pick.clone();
    let of = list.clone();
    share.connect_clicked(move |_| on_share(of.selected_row()));
    list.connect_row_activated(move |_, row| pick(Some(row.clone())));
    let closing = dialog.clone();
    cancel.connect_clicked(move |_| closing.close());
    let keys = gtk4::EventControllerKey::new();
    let closing = dialog.clone();
    keys.connect_key_pressed(move |_, key, _, _| {
        if key == gdk::Key::Escape {
            closing.close();
            return glib::Propagation::Stop;
        }
        glib::Propagation::Proceed
    });
    dialog.add_controller(keys);
    let quit = main_loop.clone();
    dialog.connect_close_request(move |_| {
        quit.quit();
        glib::Propagation::Proceed
    });

    // Typing that was meant for another window must not share one.
    gtk4::prelude::GtkWindowExt::set_focus(&dialog, Some(&cancel));
    dialog.present();
    main_loop.run();
    picked.get()
}

/// The installed app that the windows with `app_id` belong to.
fn app_info<'a>(apps: &'a [gio::AppInfo], app_id: &str) -> Option<&'a gio::AppInfo> {
    let file = format!("{app_id}.desktop");
    apps.iter()
        .find(|app| app.id().is_some_and(|id| id.eq_ignore_ascii_case(&file)))
}

/// Room for a [`WindowPicture`], so that nothing moves when that comes.
fn picture_area() -> gtk4::Picture {
    let (width, height) = WindowPicture::MAX;
    let logical = |side: u32| i32::try_from(side / PIXELS).unwrap_or_default();
    gtk4::Picture::builder()
        .content_fit(gtk4::ContentFit::ScaleDown)
        .width_request(logical(width))
        .height_request(logical(height))
        .build()
}

/// Show what the windows look like, which comes on standard input.
fn fill(pictures: HashMap<WindowId, gtk4::Picture>) {
    let (sender, mut made) = mpsc::unbounded_channel();
    std::thread::spawn(move || {
        let mut input = std::io::stdin().lock();
        while let Some(picture) = WindowPicture::read(&mut input) {
            if sender.send(picture).is_err() {
                return;
            }
        }
    });
    glib::spawn_future_local(async move {
        while let Some(made) = made.recv().await {
            let sides = (i32::try_from(made.width), i32::try_from(made.height));
            let (Some(area), (Ok(width), Ok(height))) = (pictures.get(&made.id), sides) else {
                continue;
            };
            let texture = gdk::MemoryTexture::new(
                width,
                height,
                gdk::MemoryFormat::B8g8r8a8Premultiplied,
                &glib::Bytes::from_owned(made.bgra),
                made.width as usize * 4,
            );
            let logical = |side: u32| (side / PIXELS).max(1) as f32;
            let size = graphene::Size::new(logical(made.width), logical(made.height));
            let snapshot = gtk4::Snapshot::new();
            let place = graphene::Rect::new(0.0, 0.0, size.width(), size.height());
            snapshot.append_texture(&texture, &place);
            area.set_paintable(snapshot.to_paintable(Some(&size)).as_ref());
        }
    });
}

fn window_row(window: &Window, picture: &gtk4::Picture, apps: &[gio::AppInfo]) -> gtk4::Box {
    let app = app_info(apps, &window.app_id);
    let icon = match app.and_then(AppInfoExt::icon) {
        Some(icon) => gtk4::Image::from_gicon(&icon),
        None => gtk4::Image::from_icon_name("application-x-executable"),
    };
    let name = app.map_or_else(|| window.app_id.clone(), |app| app.display_name().into());
    row(picture, &icon, &window.title, &name)
}

fn row(picture: &gtk4::Picture, icon: &gtk4::Image, title: &str, detail: &str) -> gtk4::Box {
    icon.set_pixel_size(ICON_SIZE);
    let label = |text: &str| {
        gtk4::Label::builder()
            .label(text)
            .xalign(0.0)
            .ellipsize(pango::EllipsizeMode::End)
            .build()
    };
    let names = gtk4::Box::new(gtk4::Orientation::Vertical, 2);
    names.set_valign(gtk4::Align::Center);
    names.append(&label(title));
    let detail = label(detail);
    detail.add_css_class("dim-label");
    names.append(&detail);

    let row = gtk4::Box::new(gtk4::Orientation::Horizontal, MARGIN);
    row.set_margin_top(MARGIN / 2);
    row.set_margin_bottom(MARGIN / 2);
    row.set_margin_start(MARGIN / 2);
    row.set_margin_end(MARGIN / 2);
    row.append(picture);
    row.append(icon);
    row.append(&names);
    row
}
