//! What the user sees of screen sharing (see `shakkei_desktop::share`, which says how the two
//! talk): the window that asks which window to share, and the sign that one is shared.

#![warn(
    clippy::allow_attributes,
    clippy::allow_attributes_without_reason,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used
)]

mod pick;
mod sharing;

use std::io::BufRead;

use anyhow::{Context, Result};
use gtk4::glib;
use shakkei_desktop::share::Question;

/// The app id of the windows, which their icon goes by.
const APP_ID: &str = "io.github.unacowa.Shakkei";
/// Around and between what is in a window.
const MARGIN: i32 = 12;

fn main() -> Result<()> {
    let mut question = String::new();
    std::io::stdin().lock().read_line(&mut question)?;
    let question = serde_json::from_str(&question).context("no question on standard input")?;
    glib::set_prgname(Some(APP_ID));
    gtk4::init().context("no display")?;
    let japanese = glib::language_names()
        .first()
        .is_some_and(|name| name.starts_with("ja"));
    match question {
        Question::Pick {
            app_id,
            windows,
            with_screen,
        } => {
            if let Some(picked) = pick::ask(&app_id, &windows, with_screen, japanese) {
                println!("{}", serde_json::to_string(&picked)?);
            }
            Ok(())
        }
        Question::Sharing { title } => {
            glib::MainContext::default().block_on(sharing::show(&title, japanese))
        }
    }
}

/// A column with room around it.
fn column() -> gtk4::Box {
    gtk4::Box::builder()
        .orientation(gtk4::Orientation::Vertical)
        .spacing(MARGIN)
        .margin_top(MARGIN)
        .margin_bottom(MARGIN)
        .margin_start(MARGIN)
        .margin_end(MARGIN)
        .build()
}
