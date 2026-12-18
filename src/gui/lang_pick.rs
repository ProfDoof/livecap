//! Choosing languages from a drop-down that can be searched by name or code:
//! radio buttons where one language is chosen, check boxes where several
//! are. The choice is kept as typed codes, as the settings save it: "es", or
//! "es, fr" for several.

use eframe::egui::{self, Popup, PopupCloseBehavior, RichText, TextWrapMode, accesskit};

use crate::translate::Lang;

/// How tall the list in a drop-down may grow before it scrolls.
const LIST_HEIGHT: f32 = 220.0;
/// The width of the drop-down's button.
const WIDTH: f32 = 200.0;

/// A link at the foot of a drop-down, such as "For more languages…".
pub type More<'a> = Option<&'a str>;

/// One language from `options`, as radio buttons, the chosen one first. A
/// choice not among the options (its model since deleted, say) is still
/// shown, marked as such. `label` names the drop-down for screen readers.
/// Returns the search, as typed, when the `more` link was clicked.
pub fn one(
    ui: &mut egui::Ui,
    id: &str,
    label: &egui::Response,
    chosen: &mut String,
    options: &[Lang],
    more: More<'_>,
) -> Option<String> {
    let current = Lang::find(chosen);
    let mut shown: Vec<Lang> = options.to_vec();
    if let Some(lang) = &current {
        shown.retain(|l| l != lang);
        shown.insert(0, lang.clone());
    }
    let summary = current.as_ref().map_or_else(|| "Choose…".to_owned(), Lang::label);
    let rows = |ui: &mut egui::Ui, query: &str| {
        if shown.is_empty() {
            ui.label(RichText::new("None downloaded yet").weak());
        }
        for lang in shown.iter().filter(|l| l.matches(query)) {
            let on = current.as_ref() == Some(lang);
            if ui.radio(on, label_text(lang, options)).clicked() {
                *chosen = lang.to_string();
                ui.close();
            }
        }
    };
    drop_down(ui, id, label, summary, rows, more)
}

/// Any number of languages from `options`, as check boxes, the chosen ones
/// first. `label` names the drop-down for screen readers. Returns the
/// search, as typed, when the `more` link was clicked.
pub fn many(
    ui: &mut egui::Ui,
    id: &str,
    label: &egui::Response,
    chosen: &mut String,
    options: &[Lang],
    more: More<'_>,
) -> Option<String> {
    let mut picked: Vec<Lang> = Vec::new();
    for lang in chosen.split(',').filter_map(Lang::find) {
        if !picked.contains(&lang) {
            picked.push(lang);
        }
    }
    let summary = if picked.is_empty() {
        "None".to_owned()
    } else {
        let names: Vec<String> =
            picked.iter().map(|l| l.english_name().map_or_else(|| l.to_string(), str::to_owned)).collect();
        names.join(", ")
    };
    let others: Vec<&Lang> = options.iter().filter(|l| !picked.contains(l)).collect();
    let before = picked.clone();
    let rows = |ui: &mut egui::Ui, query: &str| {
        if before.is_empty() && options.is_empty() {
            ui.label(RichText::new("None downloaded yet").weak());
        }
        for lang in before.iter().filter(|l| l.matches(query)) {
            let mut on = true;
            if ui.checkbox(&mut on, label_text(lang, options)).changed() {
                picked.retain(|l| l != lang);
            }
        }
        for lang in others.into_iter().filter(|l| l.matches(query)) {
            let mut on = false;
            if ui.checkbox(&mut on, lang.label()).changed() {
                picked.push(lang.clone());
            }
        }
    };
    let clicked = drop_down(ui, id, label, summary, rows, more);
    if picked != before {
        *chosen = picked.iter().map(Lang::to_string).collect::<Vec<_>>().join(", ");
    }
    clicked
}

/// A drop-down whose button shows `summary`, holding a search box, the list
/// `rows` draws for the search (in lower case), and the `more` link.
fn drop_down(
    ui: &mut egui::Ui,
    id: &str,
    label: &egui::Response,
    summary: String,
    rows: impl FnOnce(&mut egui::Ui, &str),
    more: More<'_>,
) -> Option<String> {
    let search_key = ui.make_persistent_id(("lang-search", id));
    let open_key = ui.make_persistent_id(("lang-open", id));
    let shown = egui::ComboBox::from_id_salt(("lang", id))
        .selected_text(summary)
        .width(WIDTH)
        // Room for the search box and the link as well as the list.
        .height(LIST_HEIGHT + 90.0)
        .wrap_mode(TextWrapMode::Truncate)
        .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
        .show_ui(ui, |ui| {
            // Typing goes to the search as soon as the drop-down opens.
            let opening = !ui.data(|d| d.get_temp::<bool>(open_key).unwrap_or(false));
            ui.data_mut(|d| d.insert_temp(open_key, true));
            let mut text: String = ui.data_mut(|d| d.get_temp(search_key)).unwrap_or_default();
            let search =
                ui.add(egui::TextEdit::singleline(&mut text).hint_text("Find by name or code").desired_width(WIDTH));
            if opening {
                search.request_focus();
            }
            ui.ctx().accesskit_node_builder(search.id, |node| node.set_label("Find a language by name or code"));
            let query = text.trim().to_lowercase();
            ui.data_mut(|d| d.insert_temp(search_key, text.clone()));
            egui::ScrollArea::vertical().id_salt(("lang-list", id)).max_height(LIST_HEIGHT).show(ui, |ui| rows(ui, &query));
            let clicked = more.is_some_and(|link| {
                ui.separator();
                ui.link(link).clicked()
            });
            if clicked {
                ui.close();
            }
            clicked.then_some(text)
        });
    let button = shown.response.labelled_by(label.id);
    expandable(ui, &button);
    match shown.inner {
        Some(clicked) => clicked,
        None => {
            // Closed: the next opening starts with an empty search.
            ui.data_mut(|d| {
                d.insert_temp(open_key, false);
                d.remove::<String>(search_key);
            });
            None
        }
    }
}

/// Lets screen readers see whether the drop-down is open, and open or close
/// it, which egui's drop-downs leave out: they open only by click or key.
fn expandable(ui: &egui::Ui, button: &egui::Response) {
    let popup = button.id.with("popup"); // as egui's ComboBox names its popup
    let open = Popup::is_id_open(ui.ctx(), popup);
    if ui.input(|i| i.has_accesskit_action_request(button.id, accesskit::Action::Expand)) && !open {
        Popup::open_id(ui.ctx(), popup);
        ui.ctx().request_repaint();
    }
    if ui.input(|i| i.has_accesskit_action_request(button.id, accesskit::Action::Collapse)) && open {
        Popup::close_id(ui.ctx(), popup);
        ui.ctx().request_repaint();
    }
    ui.ctx().accesskit_node_builder(button.id, |node| {
        node.set_expanded(open);
        node.add_action(if open { accesskit::Action::Collapse } else { accesskit::Action::Expand });
    });
}

/// A language's label, noting when it is not among the options.
fn label_text(lang: &Lang, options: &[Lang]) -> RichText {
    if options.contains(lang) {
        RichText::new(lang.label())
    } else {
        RichText::new(format!("{} (not downloaded)", lang.label())).weak()
    }
}
