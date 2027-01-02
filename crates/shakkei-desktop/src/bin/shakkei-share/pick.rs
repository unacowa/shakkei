//! Asks the user which window to share.

use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;

use gtk4::prelude::*;
use gtk4::{gdk, gio, glib, graphene, pango};
use shakkei_desktop::share::{Window, WindowPicture};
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
    unknown_app: &'static str,
    no_windows: &'static str,
    cancel: &'static str,
    share: &'static str,
}

const ENGLISH: Texts = Texts {
    title: "Share a Window",
    asks: ("Choose the window to show in ", "."),
    unknown_app: "an app of unknown name",
    no_windows: "No window is open.",
    cancel: "Cancel",
    share: "Share",
};

const JAPANESE: Texts = Texts {
    title: "ウィンドウの共有",
    asks: ("", "に見せるウィンドウを選んでください。"),
    unknown_app: "名前の分からないアプリ",
    no_windows: "開いているウィンドウがありません。",
    cancel: "キャンセル",
    share: "共有",
};

/// Ask, for the app `app_id`, until the user has decided.
pub(crate) fn ask(app_id: &str, windows: &[Window], japanese: bool) -> Option<WindowId> {
    let texts = if japanese { &JAPANESE } else { &ENGLISH };
    let apps = gio::AppInfo::all();

    let asking = app_info(&apps, app_id).map(|app| app.display_name().to_string());
    let asking = asking.or_else(|| Some(app_id.to_owned()).filter(|id| !id.is_empty()));
    let asking = asking.as_deref().unwrap_or(texts.unknown_app);
    let heading = gtk4::Label::builder()
        .label(format!("{}{asking}{}", texts.asks.0, texts.asks.1))
        .wrap(true)
        .xalign(0.0)
        .build();

    let list = gtk4::ListBox::builder()
        .selection_mode(gtk4::SelectionMode::Single)
        .activate_on_single_click(false)
        .css_classes(["boxed-list"])
        .build();
    list.set_placeholder(Some(&gtk4::Label::new(Some(texts.no_windows))));
    let mut pictures = HashMap::new();
    for window in windows {
        let picture = picture_area();
        list.append(&row(window, &picture, &apps));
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
        .title(texts.title)
        .titlebar(&header)
        .child(&content)
        .default_width(560)
        .default_height(480)
        .build();

    let main_loop = glib::MainLoop::new(None, false);
    let picked = Rc::new(Cell::new(None));
    let ids: Vec<WindowId> = windows.iter().map(|w| w.id).collect();
    let pick = {
        let (picked, dialog) = (Rc::clone(&picked), dialog.clone());
        move |row: Option<gtk4::ListBoxRow>| {
            let index = row.and_then(|row| usize::try_from(row.index()).ok());
            picked.set(index.and_then(|index| ids.get(index).copied()));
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

fn row(window: &Window, picture: &gtk4::Picture, apps: &[gio::AppInfo]) -> gtk4::Box {
    let app = app_info(apps, &window.app_id);
    let icon = match app.and_then(AppInfoExt::icon) {
        Some(icon) => gtk4::Image::from_gicon(&icon),
        None => gtk4::Image::from_icon_name("application-x-executable"),
    };
    icon.set_pixel_size(ICON_SIZE);
    let name = app.map_or_else(|| window.app_id.clone(), |app| app.display_name().into());
    let label = |text: &str| {
        gtk4::Label::builder()
            .label(text)
            .xalign(0.0)
            .ellipsize(pango::EllipsizeMode::End)
            .build()
    };
    let names = gtk4::Box::new(gtk4::Orientation::Vertical, 2);
    names.set_valign(gtk4::Align::Center);
    names.append(&label(&window.title));
    let name = label(&name);
    name.add_css_class("dim-label");
    names.append(&name);

    let row = gtk4::Box::new(gtk4::Orientation::Horizontal, MARGIN);
    row.set_margin_top(MARGIN / 2);
    row.set_margin_bottom(MARGIN / 2);
    row.set_margin_start(MARGIN / 2);
    row.set_margin_end(MARGIN / 2);
    row.append(picture);
    row.append(&icon);
    row.append(&names);
    row
}
