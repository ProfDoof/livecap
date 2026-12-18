//! Choosing languages from a list that can be searched by name or code:
//! radio buttons where one language is chosen, check boxes where several are.
//! The choice is kept as typed codes, as the settings save it: "es", or
//! "es, fr" for several.

use eframe::egui::{self, RichText};

use crate::translate::Lang;

/// How tall a list may grow before it scrolls.
const LIST_HEIGHT: f32 = 120.0;

/// A link under a list, such as "For more languages…".
pub type More<'a> = Option<&'a str>;

/// One language from `options`, as radio buttons, the chosen one first. A
/// choice not among the options (its model since deleted, say) is still
/// shown, marked as such.
/// Returns the search, as typed, when the `more` link was clicked.
pub fn one(ui: &mut egui::Ui, id: &str, chosen: &mut String, options: &[Lang], more: More<'_>) -> Option<String> {
    let current = Lang::find(chosen);
    let mut shown: Vec<Lang> = options.to_vec();
    if let Some(lang) = &current {
        shown.retain(|l| l != lang);
        shown.insert(0, lang.clone());
    }
    ui.vertical(|ui| {
        let (typed, query) = search(ui, id);
        list(ui, id, |ui| {
            if shown.is_empty() {
                ui.label(RichText::new("None downloaded yet").weak());
            }
            for lang in shown.iter().filter(|l| l.matches(&query)) {
                let on = current.as_ref() == Some(lang);
                if ui.radio(on, label(lang, options)).clicked() {
                    *chosen = lang.to_string();
                }
            }
        });
        more_link(ui, more).then_some(typed)
    })
    .inner
}

/// Any number of languages from `options`, as check boxes, the chosen ones
/// first. Returns the search, as typed, when the `more` link was clicked.
pub fn many(ui: &mut egui::Ui, id: &str, chosen: &mut String, options: &[Lang], more: More<'_>) -> Option<String> {
    let mut picked: Vec<Lang> = Vec::new();
    for lang in chosen.split(',').filter_map(Lang::find) {
        if !picked.contains(&lang) {
            picked.push(lang);
        }
    }
    let others: Vec<&Lang> = options.iter().filter(|l| !picked.contains(l)).collect();
    let before = picked.clone();
    ui.vertical(|ui| {
        let (typed, query) = search(ui, id);
        list(ui, id, |ui| {
            if before.is_empty() && options.is_empty() {
                ui.label(RichText::new("None downloaded yet").weak());
            }
            for lang in before.iter().filter(|l| l.matches(&query)) {
                let mut on = true;
                if ui.checkbox(&mut on, label(lang, options)).changed() {
                    picked.retain(|l| l != lang);
                }
            }
            for lang in others.into_iter().filter(|l| l.matches(&query)) {
                let mut on = false;
                if ui.checkbox(&mut on, lang.label()).changed() {
                    picked.push(lang.clone());
                }
            }
        });
        if picked != before {
            *chosen = picked.iter().map(Lang::to_string).collect::<Vec<_>>().join(", ");
        }
        more_link(ui, more).then_some(typed)
    })
    .inner
}

/// The search box above a list, kept in egui's memory under the list's id.
/// Returns the search as typed, and in lower case for matching.
fn search(ui: &mut egui::Ui, id: &str) -> (String, String) {
    let key = ui.make_persistent_id(("lang-search", id));
    let mut text: String = ui.data_mut(|d| d.get_temp(key)).unwrap_or_default();
    ui.add(egui::TextEdit::singleline(&mut text).hint_text("Find by name or code").desired_width(180.0));
    let query = text.trim().to_lowercase();
    ui.data_mut(|d| d.insert_temp(key, text.clone()));
    (text, query)
}

fn list(ui: &mut egui::Ui, id: &str, rows: impl FnOnce(&mut egui::Ui)) {
    egui::ScrollArea::vertical()
        .id_salt(("lang-list", id))
        .min_scrolled_height(LIST_HEIGHT)
        .max_height(LIST_HEIGHT)
        .auto_shrink([false, true])
        .show(ui, rows);
}

/// A language's label, noting when it is not among the options.
fn label(lang: &Lang, options: &[Lang]) -> RichText {
    if options.contains(lang) {
        RichText::new(lang.label())
    } else {
        RichText::new(format!("{} (not downloaded)", lang.label())).weak()
    }
}

fn more_link(ui: &mut egui::Ui, more: More<'_>) -> bool {
    more.is_some_and(|text| ui.link(text).clicked())
}
