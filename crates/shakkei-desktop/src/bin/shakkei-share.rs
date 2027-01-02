//! Asks the user which window to share (see `shakkei_desktop::share`): the question comes on
//! standard input, and the id of the window goes to standard output. Ending without one is a no.

#![warn(
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used
)]

use std::cell::Cell;
use std::rc::Rc;

use anyhow::{Context, Result};
use gtk4::prelude::*;
use gtk4::{gdk, gio, glib, pango};
use shakkei_desktop::share::{Question, Window};
use shakkei_proto::WindowId;

/// The app id of its window, which the icon goes by.
const APP_ID: &str = "io.github.unacowa.Shakkei";
const ICON_SIZE: i32 = 32;
const MARGIN: i32 = 12;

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

fn main() -> Result<()> {
    let question: Question =
        serde_json::from_reader(std::io::stdin()).context("no question on standard input")?;
    glib::set_prgname(Some(APP_ID));
    gtk4::init().context("no display")?;
    if let Some(id) = ask(&question) {
        println!("{id}");
    }
    Ok(())
}

/// Show the question until the user has decided.
fn ask(question: &Question) -> Option<WindowId> {
    let japanese = glib::language_names()
        .first()
        .is_some_and(|name| name.starts_with("ja"));
    let texts = if japanese { &JAPANESE } else { &ENGLISH };
    let apps = gio::AppInfo::all();

    let asking = app_info(&apps, &question.app_id).map(|app| app.display_name().to_string());
    let asking = asking.or_else(|| Some(question.app_id.clone()).filter(|id| !id.is_empty()));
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
    for window in &question.windows {
        list.append(&row(window, &apps));
    }
    let scrolled = gtk4::ScrolledWindow::builder()
        .child(&list)
        .vexpand(true)
        .hscrollbar_policy(gtk4::PolicyType::Never)
        .build();

    let content = gtk4::Box::new(gtk4::Orientation::Vertical, MARGIN);
    content.set_margin_top(MARGIN);
    content.set_margin_bottom(MARGIN);
    content.set_margin_start(MARGIN);
    content.set_margin_end(MARGIN);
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
        .default_width(480)
        .default_height(420)
        .build();

    let main_loop = glib::MainLoop::new(None, false);
    let picked = Rc::new(Cell::new(None));
    let ids: Vec<WindowId> = question.windows.iter().map(|w| w.id).collect();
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

fn row(window: &Window, apps: &[gio::AppInfo]) -> gtk4::Box {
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
    names.append(&label(&window.title));
    let name = label(&name);
    name.add_css_class("dim-label");
    names.append(&name);

    let row = gtk4::Box::new(gtk4::Orientation::Horizontal, MARGIN);
    row.set_margin_top(MARGIN / 2);
    row.set_margin_bottom(MARGIN / 2);
    row.set_margin_start(MARGIN / 2);
    row.set_margin_end(MARGIN / 2);
    row.append(&icon);
    row.append(&names);
    row
}
