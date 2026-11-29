//! The Settings tab "Clean up" (`ms_rec::cleanup`): rate copies of difficulties (user 2026-11-26), then whole sets by
//! thresholds with suggested defaults; a live count of what goes and the space it frees, the backup's days, and each
//! Delete behind a second confirmation (user 2026-11-21).
use crate::app::App;
use crate::theme::{self, DIM};
use eframe::egui::{self, RichText, ScrollArea, Ui};
use ms_data::store::{kv_get, kv_set};
use ms_rec::cleanup::{Rules, Why};
use ms_rec::worker::{Cleanup, Task};
use serde_json::json;

const SAVED: &str = "cleanup_rules";
const DEFAULT_DAYS: f64 = 14.;
const RULESETS: [&str; 3] = ["osu!", "taiko", "catch"];
const STATUSES: [&str; 3] = ["ranked", "loved", "unranked"];

pub struct CleanupView {
    pub state: Option<Cleanup>,
    pub(crate) rules: Rules,
    days: f64,
    loaded: bool,
    confirm: bool,
    confirm_copies: bool,
    picked: Option<(Rules, Vec<usize>, (usize, usize, u64))>, // the selection the counts are for
}

impl Default for CleanupView {
    fn default() -> Self {
        CleanupView { state: None, rules: Rules::default(), days: DEFAULT_DAYS, loaded: false, confirm: false, confirm_copies: false, picked: None }
    }
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

fn reason(why: Why) -> String {
    match why {
        Why::Easy(share) => format!("too easy ({:.0}% of your level at your fastest rate)", 100. * share),
        Why::Broken => "broken".into(),
        Why::Keys => "keymode not offered".into(),
        Why::Other(r) => format!("{} difficulty", RULESETS[r as usize]),
        Why::Unknown => "not rated yet".into(),
    }
}

impl App {
    pub fn cleanup_ui(&mut self, ui: &mut Ui) {
        let v = &mut self.cleanup;
        if !v.loaded {
            v.loaded = true;
            if let Some(s) = kv_get(&self.db, SAVED) {
                let d = Rules::default();
                let flags = |k: &str, d: [bool; 3]| std::array::from_fn(|i| s[k][i].as_bool().unwrap_or(d[i]));
                v.rules = Rules { easy: s["easy"].as_f64().unwrap_or(d.easy), broken: s["broken"].as_bool().unwrap_or(d.broken), keys: s["keys"].as_bool().unwrap_or(d.keys), other: s["other"].as_bool().unwrap_or(d.other),
                                  rulesets: flags("rulesets", d.rulesets), statuses: flags("statuses", d.statuses), ranked_rates: s["ranked_rates"].as_bool().unwrap_or(d.ranked_rates) };
                v.days = s["days"].as_f64().unwrap_or(DEFAULT_DAYS);
            }
            v.state = Some(Cleanup::Scanning(0, 0));
            self.q.put(Task::CleanupScan);
        }
        match &v.state {
            Some(Cleanup::Scanning(n, total)) if *total > 0 => {
                ui.add(egui::ProgressBar::new(*n as f32 / *total as f32).text(format!("Reading your library: {} / {} sets…", ms_rec::engine::commas(*n), ms_rec::engine::commas(*total))));
            }
            Some(Cleanup::Scanning(..)) | None => {
                ui.label("Reading your library…");
            }
            Some(Cleanup::Progress(n, total)) => {
                ui.add(egui::ProgressBar::new(*n as f32 / (*total).max(1) as f32).text(format!("Working on {n} / {total} sets…")));
                return;
            }
            Some(Cleanup::Done(text)) => {
                ui.label(text);
                if ui.button("Read the library again").clicked() {
                    v.state = Some(Cleanup::Scanning(0, 0));
                    v.picked = None;
                    self.q.put(Task::CleanupScan);
                }
                return;
            }
            Some(Cleanup::Failed(text)) => {
                ui.label(RichText::new(text).color(crate::theme::CHIP_OFF));
                if ui.button("Try again").clicked() {
                    v.state = Some(Cleanup::Scanning(0, 0));
                    v.picked = None;
                    self.q.put(Task::CleanupScan);
                }
                return;
            }
            Some(Cleanup::Scan(_)) => {}
        }
        let before = (v.rules, v.days);
        let scan = match &v.state { Some(Cleanup::Scan(s)) => Some(s.clone()), _ => None };
        let c = ms_rec::engine::commas;
        // osu! is reachable, whatever map it shows: `game` stays false on a non-mania map (lazer's menu song), which left
        // the rate copies blocked with osu! open (user 2026-11-26)
        let running = self.obs.client.is_some();
        let warn = |ui: &mut Ui, text: &str| ui.label(RichText::new(text).color(crate::theme::CHIP_OFF));
        if let Some(scan) = scan.as_ref() {
            ui.label(RichText::new(format!("Your beatmaps use {}.", gb(scan.total))).strong());
        }
        theme::section(ui, "Rate copies");
        ui.add(egui::Label::new("Difficulties that are another one sped up or slowed down, with their own audio: a rate mod does the same. The 1× stays.").wrap());
        ui.add(egui::Label::new(RichText::new("osu! must be open: it re-imports each set without its copies. Space is freed when osu! restarts.").color(DIM)).wrap())
            .on_hover_text("Each set is backed up first. Those sets lose their per-map offsets and date added.");
        // osu! imports each trimmed set over the old one, so it must run
        let blocked = (!running).then_some("osu! isn't running: start it to delete rate copies.");
        ui.checkbox(&mut v.rules.ranked_rates, "Ranked and loved sets too").on_hover_text("Off: only unranked sets lose their rate copies");
        if let Some(scan) = scan.as_ref() {
            let (sets, copies, bytes) = scan.copies_freed(&v.rules);
            ui.label(RichText::new(format!("{} rate copies in {} sets, freeing {}.", c(copies), c(sets), gb(bytes))).strong());
            egui::CollapsingHeader::new("The sets").id_salt("copies").show(ui, |ui| {
                let taken: Vec<_> = scan.copies_taken(&v.rules).collect();
                ScrollArea::vertical().id_salt("copies").max_height(220.).show_rows(ui, 18., taken.len(), |ui, rows| {
                    for s in &taken[rows] {
                        let tip: Vec<String> = s.copies.iter().map(|(copy, original, rate)| format!("[{copy}] = [{original}] at {rate:.2}×")).collect();
                        ui.label(&s.title).on_hover_text(tip.join("\n"));
                    }
                });
            });
            if let Some(b) = blocked.filter(|_| copies > 0) {
                warn(ui, b);
            }
            if !v.confirm_copies {
                if ui.add_enabled(copies > 0 && blocked.is_none(), egui::Button::new(format!("Delete {} rate copies…", c(copies)))).on_disabled_hover_text(blocked.unwrap_or("Nothing to delete")).clicked() {
                    v.confirm_copies = true;
                }
            } else {
                ui.label(RichText::new(format!("Delete {} rate copies? Backups stay {:.0} days.", c(copies), v.days)).color(crate::theme::CHIP_OFF));
                ui.horizontal(|ui| {
                    if ui.add_enabled(blocked.is_none(), egui::Button::new("Yes, delete")).on_disabled_hover_text(blocked.unwrap_or_default()).clicked() {
                        self.q.put(Task::CleanupCopies { scan: scan.clone(), rules: v.rules.clone(), keep_days: v.days });
                        v.state = Some(Cleanup::Progress(0, sets));
                        v.confirm_copies = false;
                    }
                    if ui.button("Cancel").clicked() {
                        v.confirm_copies = false;
                    }
                });
            }
        }
        theme::section(ui, "Sets you can't use");
        ui.add(egui::Label::new("Whole sets never played and in no collection where every difficulty is unusable. Sets with mania go only when unranked.").wrap());
        ui.add(egui::Label::new(RichText::new("osu! must be closed: ManiaScope marks them deleted in its database. Space is freed when osu! starts.").color(DIM)).wrap())
            .on_hover_text("Each set is backed up first.");
        ui.horizontal(|ui| {
            let label = ui.label("Too easy: under");
            ui.add(egui::Slider::new(&mut v.rules.easy, 0.2..=0.9).custom_formatter(|x, _| format!("{:.0}%", 100. * x)).custom_parser(|t| t.trim_end_matches('%').trim().parse::<f64>().ok().map(|x| x / 100.))).labelled_by(label.id);
            ui.label(format!("of your level, even at {}×", scan.as_ref().map_or("your fastest rate".into(), |s| format!("{:.2}", s.max_rate))));
        }).response.on_hover_text(scan.as_ref().map_or_else(String::new, |s| {
            let cuts: Vec<String> = s.levels.iter().map(|(k, level)| format!("{k}K under {:.1}★", ms_rec::shown::stars(*k, level * v.rules.easy / s.max_rate))).collect();
            format!("Suggested 55%: nothing under it is ever offered. At 1×: {}", cuts.join(", "))
        }));
        ui.checkbox(&mut v.rules.broken, "Broken: unreadable, under 50 notes, or no audio");
        ui.checkbox(&mut v.rules.keys, "Keymodes ManiaScope can't offer (1K–3K, over 10K)");
        ui.checkbox(&mut v.rules.other, "Difficulties of other rulesets (osu!, taiko, catch)").on_hover_text("Off: a set with any of them stays");
        if v.rules.other {
            let toggles = |ui: &mut Ui, label: &str, names: [&str; 3], on: &mut [bool; 3], tip: &str| {
                ui.horizontal(|ui| {
                    ui.add_space(24.);
                    ui.label(RichText::new(label).color(DIM)).on_hover_text(tip);
                    for (name, on) in names.iter().zip(on.iter_mut()) {
                        if ui.add(theme::Btn::new(*name).selected(*on)).clicked() {
                            *on = !*on;
                        }
                    }
                });
            };
            toggles(ui, "Rulesets", RULESETS, &mut v.rules.rulesets, "Which rulesets' difficulties count as unusable");
            toggles(ui, "Sets", STATUSES, &mut v.rules.statuses, "A set with no mania difficulty goes when its status is picked. A set with a mania difficulty goes only when it is unranked.");
        }
        ui.horizontal(|ui| {
            let label = ui.label("Keep the backup for");
            ui.add(egui::Slider::new(&mut v.days, 1.0..=60.0).step_by(1.).fixed_decimals(0).suffix(" days")).labelled_by(label.id);
        }).response.on_hover_text("Each deleted set is saved as an .osz, with a copy of client.realm, and deleted when the days are up.");
        if (v.rules, v.days) != before {
            let _ = kv_set(&self.db, SAVED, &json!({"easy": v.rules.easy, "broken": v.rules.broken, "keys": v.rules.keys, "other": v.rules.other, "rulesets": v.rules.rulesets, "statuses": v.rules.statuses, "ranked_rates": v.rules.ranked_rates, "days": v.days}));
            v.confirm = false;
        }
        ui.separator();
        let Some(scan) = scan else { return };
        if v.picked.as_ref().is_none_or(|p| p.0 != v.rules) {
            let picked = scan.select(&v.rules);
            let counts = scan.freed(&picked);
            v.picked = Some((v.rules, picked, counts));
        }
        let (_, picked, (sets, maps, bytes)) = v.picked.as_ref().unwrap();
        ui.label(RichText::new(format!("Deletes {} sets ({} difficulties), freeing {}.", c(*sets), c(*maps), gb(*bytes))).strong());
        ui.label(RichText::new(format!("{} sets stay (played, collected, ranked or loved mania); {} more have something usable.", c(scan.kept), c(scan.sets.len() - sets))).color(DIM));
        egui::CollapsingHeader::new("The sets").id_salt("sets").show(ui, |ui| {
            ScrollArea::vertical().max_height(220.).show_rows(ui, 18., picked.len(), |ui, rows| {
                for &i in &picked[rows] {
                    let s = &scan.sets[i];
                    let tip: Vec<String> = s.diffs.iter().map(|(name, why)| format!("[{name}] {}", reason(*why))).collect();
                    ui.label(&s.title).on_hover_text(tip.join("\n"));
                }
            });
        });
        if running && *sets > 0 {
            warn(ui, "osu! is running: close it to delete these sets.");
        }
        if !v.confirm {
            let label = format!("Delete {} sets…", c(*sets));
            if ui.add_enabled(*sets > 0 && !running, egui::Button::new(label)).on_disabled_hover_text(if running { "Close osu! first" } else { "Nothing to delete" }).clicked() {
                v.confirm = true;
            }
        } else {
            ui.label(RichText::new(format!("Delete {} sets? Backups stay {:.0} days.", c(*sets), v.days)).color(crate::theme::CHIP_OFF));
            ui.horizontal(|ui| {
                if ui.add_enabled(!running, egui::Button::new("Yes, delete")).on_disabled_hover_text("Close osu! first").clicked() {
                    self.q.put(Task::Cleanup { scan: scan.clone(), picked: picked.clone(), keep_days: v.days });
                    v.state = Some(Cleanup::Progress(0, *sets));
                    v.confirm = false;
                }
                if ui.button("Cancel").clicked() {
                    v.confirm = false;
                }
            });
        }
    }
}
