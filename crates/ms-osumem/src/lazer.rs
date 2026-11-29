//! osu!lazer: 64-bit .NET. The game object is found from a byte pattern, then everything is a field offset. Those move with
//! every game release (13 of tosu's 184 between August and October 2026), so they are computed from the game's DLLs at attach.
use crate::layout::Layouts;
use crate::process::{Pattern, Process};
use crate::Seen;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const ANCHOR: &str = "01 01 00 00 00 00 80 44 00 00 40 44"; // OsuGame's ScalingContainerTargetDrawSize
const ASSEMBLIES: [&str; 4] = ["osu!", "osu.Game", "osu.Framework", "osu.Game.Rulesets.Mania"];
// The mods whose settings change the chart, and the two bindable shapes their values sit in (a number; a nullable number).
const WIND_UP: &str = "osu.Game.Rulesets.Mods.ModWindUp";
const WIND_DOWN: &str = "osu.Game.Rulesets.Mods.ModWindDown";
const RANDOM: &str = "osu.Game.Rulesets.Mods.ModRandom";
const ADJUST: &str = "osu.Game.Rulesets.Mania.Mods.ManiaModDifficultyAdjust";
const NUMBER: &str = "osu.Framework.Bindables.BindableDouble";
const NULLABLE: &str = "osu.Game.Rulesets.Mods.DifficultyBindable";
const GAME_CLASS: &str = "osu.Desktop.OsuGameDesktop";
const CLASSES: [&str; 34] = [GAME_CLASS, WIND_UP, WIND_DOWN, RANDOM, ADJUST, NUMBER, NULLABLE, "osu.Framework.Audio.Track.Track", "osu.Framework.Platform.Storage", "osu.Framework.Screens.ScreenStack", "osu.Framework.Timing.DecouplingFramedClock",
    "osu.Framework.Timing.FramedClock", "osu.Game.Beatmaps.BeatmapInfo", "osu.Game.Beatmaps.FramedBeatmapClock", "osu.Game.Beatmaps.WorkingBeatmapCache+BeatmapManagerWorkingBeatmap",
    "osu.Game.IO.WrappedStorage", "osu.Game.Models.RealmUser", "osu.Game.Online.API.APIAccess", "osu.Game.Online.API.LocalUserState", "osu.Game.Online.API.Requests.Responses.APIUser",
    "osu.Game.Online.Chat.ExternalLinkOpener", "osu.Game.OsuGame", "osu.Game.OsuGameBase", "osu.Game.Rulesets.RulesetInfo", "osu.Game.Scoring.ScoreInfo", "osu.Game.Screens.Edit.Editor",
    "osu.Game.Screens.OsuScreen", "osu.Game.Screens.Play.Player", "osu.Game.Screens.Play.PlayerLoader", "osu.Game.Screens.Play.SubmittingPlayer", "osu.Game.Screens.Ranking.SoloResultsScreen",
    "osu.Game.Screens.Select.SoloSongSelect", "osu.Game.Screens.SelectV2.SoloSongSelect", "osu.Game.Screens.Select.SongSelect"];

/// mania's mods in the game's category order. The game's lists hold them by type, so position gives the acronym.
const CATEGORIES: [&[&str]; 6] = [
    &["EZ", "NF", "HT", "DC", "NR"],
    &["HR", "SD", "PF", "DT", "NC", "FI", "HD", "CO", "FL", "AC"],
    &["RD", "DS", "MR", "DA", "CL", "IN", "CS", "HO", "1K", "2K", "3K", "4K", "5K", "6K", "7K", "8K", "9K", "10K"],
    &["AT", "CN"],
    &["WU", "WD", "MU", "AS"],
    &["TD", "SV2"],
];

pub struct Lazer {
    p: Process,
    o: HashMap<&'static str, HashMap<String, u32>>,
    size: i64, // the game object's size, the upper half of the first word of its method table
    base: u64,
    scanned: Option<Instant>,
    wait: Duration,
    mods: HashMap<u64, &'static str>,
    menu_mods: Value,
    memo: Option<PathBuf>, // "pid address" of the game object last found: a restart beside a running game skips the scan
}

/// The program's folder. /proc/<pid>/root: flatpak's program path is its own.
fn dlls(pid: u32, exe: &Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    Some(if cfg!(unix) { PathBuf::from(format!("/proc/{pid}/root")).join(dir.strip_prefix("/").ok()?) } else { dir.to_path_buf() })
}

impl Lazer {
    pub fn new(p: Process, exe: &Path, memo: Option<PathBuf>) -> Option<Lazer> {
        let t = Instant::now();
        let mut layouts = Layouts::new(&dlls(p.pid, exe)?);
        let size = layouts.class(&ASSEMBLIES, GAME_CLASS)?.base_size() as i64;
        let o = CLASSES.iter().filter_map(|c| Some((*c, layouts.class(&ASSEMBLIES, c)?.fields))).collect();
        eprintln!("osu!lazer layouts read in {:.2} s", t.elapsed().as_secs_f64());
        // Only a hint: game() checks it is still the game object before use.
        let base = memo.as_ref().and_then(|m| std::fs::read_to_string(m).ok()).and_then(|s| {
            let (pid, at) = s.trim().split_once(' ')?;
            (pid.parse() == Ok(p.pid)).then(|| at.parse().ok()).flatten()
        }).unwrap_or(0);
        Some(Lazer { p, o, size, base, scanned: None, wait: crate::SCAN_WAIT, mods: HashMap::new(), menu_mods: json!({"array": [], "name": ""}), memo })
    }

    pub fn alive(&self) -> bool {
        self.p.alive()
    }

    fn off(&self, class: &str, field: &str) -> Option<u64> {
        self.o.get(class)?.get(field).map(|v| *v as u64)
    }

    fn at(&self, address: u64, class: &str, field: &str) -> Option<u64> {
        self.p.ptr(address + self.off(class, field)?)
    }

    fn is_game(&self, address: u64) -> bool {
        self.p.ptr(address).filter(|v| *v != 0).and_then(|v| self.p.i64(v)).is_some_and(|word| word >> 32 == self.size)
    }

    /// The field's distance from the anchor shifts between game builds; the vtable check picks the right one.
    fn from_anchor(&self, anchor: u64) -> Option<u64> {
        [0x24, 0x28, 0x2c, 0x20, 0x30, 0x1c, 0x34].iter().find_map(|delta| {
            let opener = self.p.ptr(anchor - delta)?;
            let api = self.at(opener, "osu.Game.Online.Chat.ExternalLinkOpener", "<api>k__BackingField")?;
            self.at(api, "osu.Game.Online.API.APIAccess", "game").filter(|g| self.is_game(*g))
        })
    }

    fn game(&mut self) -> Option<u64> {
        if !self.is_game(self.base) && self.scanned.is_none_or(|t| t.elapsed() > self.wait) {
            self.wait = if self.scanned.is_some() { (self.wait * 2).min(crate::SCAN_WAIT_MAX) } else { self.wait };
            let t = Instant::now();
            self.scanned = Some(t);
            let mut found = 0;
            self.p.scan_each(&Pattern::new(ANCHOR), |a| {
                found = self.from_anchor(a).unwrap_or(0);
                found == 0 // the first anchor that leads to the game ends the scan
            });
            self.base = found;
            eprintln!("osu!lazer game object {} after {:.2} s", if found != 0 { "found" } else { "not found" }, t.elapsed().as_secs_f64());
            if let Some(m) = self.memo.as_ref().filter(|_| found != 0) {
                let _ = std::fs::write(m, format!("{} {found}", self.p.pid));
            }
        }
        (self.base != 0 && self.is_game(self.base)).then_some(self.base)
    }

    fn items(&self, list: u64) -> Option<Vec<u64>> {
        // tosu's check: an array keeps its method table where a List keeps its count
        let array = self.p.i32(list + 0x10)? > 10_000_000;
        let (size, items) = if array { (self.p.i32(list + 8)?, list) } else { (self.p.i32(list + 0x10)?, self.p.ptr(list + 8)?) };
        (0..size.clamp(0, 256) as u64).map(|i| self.p.ptr(items + 0x10 + 8 * i)).collect()
    }

    fn mod_types(&self, list: u64) -> Option<Vec<u64>> {
        let mut types = Vec::new();
        for item in self.items(list)? {
            let t = self.p.ptr(item)?;
            if self.p.i32(t)? == 0x1000000 && self.p.i32(t + 3)? == 8193 { // MultiMod: its members count by position
                let inner = self.p.ptr(item + 0x10)?;
                for i in 0..self.p.i32(inner + 8)?.clamp(0, 64) as u64 {
                    types.push(self.p.ptr(self.p.ptr(inner + 0x10 + 8 * i)?)?);
                }
            } else {
                types.push(t);
            }
        }
        Some(types)
    }

    fn map_mods(&mut self, game: u64) -> Option<()> {
        let dict = self.p.ptr(self.at(game, "osu.Desktop.OsuGameDesktop", "AvailableMods")? + 0x20)?;
        let (entries, count) = (self.p.ptr(dict + 0x10)?, self.p.i32(dict + 0x38)?);
        for (i, names) in CATEGORIES.iter().enumerate().take(count.max(0) as usize) {
            let types = self.mod_types(self.p.ptr(entries + 0x10 + 0x18 * i as u64)?)?;
            self.mods.extend(types.into_iter().zip(names.iter().copied()));
        }
        Some(())
    }

    fn selected_mods(&mut self, game: u64) -> Option<()> {
        if self.mods.is_empty() {
            self.map_mods(game)?;
        }
        let bindable = self.at(game, "osu.Desktop.OsuGameDesktop", "SelectedMods")?;
        if self.p.u8(bindable + 0x50)? == 1 {
            return Some(()); // disabled in gameplay: the list keeps what the score's mods say
        }
        let mut items = Vec::new();
        for item in self.items(self.p.ptr(bindable + 0x20)?)? {
            items.push((item, self.p.ptr(item)?));
        }
        // The map is of the ruleset it was read under: a mod type it lacks means the ruleset changed since (seen live
        // 2026-11-19: a reader attached before the switch to mania read no mods at all).
        if items.iter().any(|(_, t)| !self.mods.contains_key(t)) {
            self.mods.clear();
            self.map_mods(game)?;
        }
        let mut list = Vec::new();
        for (item, class) in items {
            let Some(name) = self.mods.get(&class).copied() else { continue };
            let mut entry = json!({"acronym": name});
            if matches!(name, "DT" | "NC" | "HT" | "DC") {
                entry["settings"] = json!({"speed_change": self.p.f64(self.p.ptr(item + 0x10)? + 0x40)?});
            } else if let Some(settings) = self.settings(name, item) {
                entry["settings"] = settings;
            }
            list.push(entry);
        }
        let name: String = list.iter().filter_map(|m| m["acronym"].as_str()).collect();
        self.menu_mods = json!({"array": list, "name": name});
        Some(())
    }

    /// What the player set on a chart-changing mod in song select, as a score would store it (user 2026-11-19: "maniascope
    /// should track the customize too, it does that for DT"). The offsets come from the DLLs; a value outside what the
    /// game's sliders allow is not a setting (the mod then counts with its defaults). Live on lazer 2026.1117.0: Wind Up's rates
    /// and a typed Random seed read as shown; the Difficulty Adjust sliders were not exercised.
    fn settings(&self, name: &str, item: u64) -> Option<Value> {
        let number = |class: &str, field: &str| self.p.f64(self.at(item, class, field)? + self.off(NUMBER, "value")?);
        // a nullable: one byte "has a value", the value 4 bytes on
        let nullable = |class: &str, field: &str| Some(self.at(item, class, field)? + self.off(NULLABLE, "value")?).filter(|a| self.p.u8(*a) == Some(1)).map(|a| a + 4);
        match name {
            "WU" | "WD" => {
                let class = if name == "WU" { WIND_UP } else { WIND_DOWN };
                let (from, to) = (number(class, "<InitialRate>k__BackingField")?, number(class, "<FinalRate>k__BackingField")?);
                ((0.4..=2.1).contains(&from) && (0.4..=2.1).contains(&to)).then(|| json!({"initial_rate": from, "final_rate": to}))
            }
            "RD" => self.p.i32(nullable(RANDOM, "<Seed>k__BackingField")?).filter(|s| *s >= 0).map(|s| json!({"seed": s})),
            "DA" => self.p.i32(nullable(ADJUST, "<OverallDifficulty>k__BackingField")?).map(|bits| f32::from_bits(bits as u32)).filter(|od| (0.0..=11.0).contains(od))
                .map(|od| json!({"overall_difficulty": (f64::from(od) * 10.).round() / 10.})),
            _ => None,
        }
    }

    fn score_mods(&self, info: u64) -> Option<Value> {
        let text = self.p.string(self.at(info, "osu.Game.Scoring.ScoreInfo", "<ModsJson>k__BackingField")?)?;
        let list: Vec<Value> = serde_json::from_str(&text).unwrap_or_default();
        let name: String = list.iter().filter_map(|m| m["acronym"].as_str()).collect();
        Some(json!({"array": list, "name": name}))
    }

    fn hits(&self, info: u64) -> Option<Value> {
        let mut hits = json!({"300": 0, "geki": 0, "100": 0, "katu": 0, "50": 0, "0": 0});
        let dict = self.at(info, "osu.Game.Scoring.ScoreInfo", "statistics")?;
        if dict == 0 {
            return Some(hits);
        }
        let (entries, count) = (self.p.ptr(dict + 0x10)?, self.p.i32(dict + 0x38)?);
        for i in 0..count.clamp(0, 64) as u64 {
            let item = entries + 0x10 + 0x10 * i;
            let name = match self.p.i32(item + 8)? {
                1 => "0",
                2 => "50",
                3 => "100",
                4 => "katu",
                5 => "300",
                6 => "geki",
                _ => continue,
            };
            hits[name] = json!(self.p.i32(item + 0xc)?);
        }
        Some(hits)
    }

    fn results(&self, screen: u64) -> Option<Value> {
        let info = self.p.ptr(self.at(screen, "osu.Game.Screens.Ranking.SoloResultsScreen", "SelectedScore")? + 0x20)?;
        let (class, date) = ("osu.Game.Scoring.ScoreInfo", self.off("osu.Game.Scoring.ScoreInfo", "<Date>k__BackingField")?);
        let date = crate::net_date(self.p.i32(info + date + 0xc)?, self.p.i32(info + date + 8)?)?;
        let user = self.at(info, class, "<RealmUser>k__BackingField")?;
        let ruleset = self.at(info, class, "<Ruleset>k__BackingField")?;
        let mode = self.p.i32(ruleset + self.off("osu.Game.Rulesets.RulesetInfo", "<OnlineID>k__BackingField")?)?;
        let accuracy = self.p.f64(info + self.off(class, "<Accuracy>k__BackingField")?)? * 100.;
        let mods = self.score_mods(info)?;
        let silver = mods["array"].as_array().is_some_and(|a| a.iter().any(|m| matches!(m["acronym"].as_str(), Some("HD" | "FL"))));
        Some(json!({"playerName": self.p.string(self.at(user, "osu.Game.Models.RealmUser", "<Username>k__BackingField")?)?, "mode": {"number": mode, "name": if mode == 3 { "mania" } else { "" }},
                    "score": self.p.i64(info + self.off(class, "<TotalScore>k__BackingField")?)?, "accuracy": accuracy, "hits": self.hits(info)?, "mods": mods,
                    "maxCombo": self.p.i32(info + self.off(class, "<MaxCombo>k__BackingField")?)?, "rank": crate::grade(accuracy, silver), "createdAt": date}))
    }

    fn user(&self, game: u64) -> Option<String> {
        let api = self.at(game, "osu.Game.OsuGameBase", "<API>k__BackingField")?;
        let state = self.at(api, "osu.Game.Online.API.APIAccess", "localUserState")?;
        let user = self.p.ptr(self.at(state, "osu.Game.Online.API.LocalUserState", "localUser")? + 0x20)?;
        self.p.string(self.at(user, "osu.Game.Online.API.Requests.Responses.APIUser", "<Username>k__BackingField")?)
    }

    fn same(&self, screen: u64, class: &str, field: &str, game: u64, base_class: &str, base_field: &str) -> bool {
        self.at(screen, class, field).is_some_and(|a| Some(a) == self.at(game, base_class, base_field))
    }

    fn state(&self, game: u64, screen: u64) -> (&'static str, bool) {
        const GAME: &str = "osu.Game.OsuGameBase";
        let api = |class: &str| self.same(screen, class, "<api>k__BackingField", game, GAME, "<API>k__BackingField");
        let logo = self.same(screen, "osu.Game.Screens.OsuScreen", "<logo>k__BackingField", game, "osu.Game.OsuGame", "osuLogo");
        let player = api("osu.Game.Screens.Play.SubmittingPlayer") && self.same(screen, "osu.Game.Screens.Play.SubmittingPlayer", "<spectatorClient>k__BackingField", game, GAME, "<SpectatorClient>k__BackingField")
            || api("osu.Game.Screens.Play.Player") && self.same(screen, "osu.Game.Screens.Play.Player", "<scoreManager>k__BackingField", game, GAME, "<ScoreManager>k__BackingField");
        let loader = logo && self.same(screen, "osu.Game.Screens.Play.PlayerLoader", "<leaderboardManager>k__BackingField", game, GAME, "<LeaderboardManager>k__BackingField");
        if player || loader {
            return ("play", player);
        }
        if api("osu.Game.Screens.Ranking.SoloResultsScreen") && logo {
            return ("resultScreen", false);
        }
        let select = ["osu.Game.Screens.Select.SoloSongSelect", "osu.Game.Screens.SelectV2.SoloSongSelect", "osu.Game.Screens.Select.SongSelect"].into_iter().find(|c| self.o.contains_key(c));
        if select.is_some_and(|c| self.at(screen, c, "<game>k__BackingField") == Some(game)) {
            return ("selectPlay", false);
        }
        if api("osu.Game.Screens.Edit.Editor") && self.same(screen, "osu.Game.Screens.Edit.Editor", "<realm>k__BackingField", game, GAME, "realm") {
            return ("edit", false);
        }
        ("menu", false)
    }

    pub fn frame(&mut self) -> Option<Seen> {
        const GAME: &str = "osu.Game.OsuGameBase";
        const WORKING: &str = "osu.Game.Beatmaps.WorkingBeatmapCache+BeatmapManagerWorkingBeatmap";
        let game = self.game()?;
        let stack_field = if self.off("osu.Game.OsuGame", "ScreenStack").is_some() { "ScreenStack" } else { "<ScreenStack>k__BackingField" };
        let stack = self.at(self.at(game, "osu.Game.OsuGame", stack_field)?, "osu.Framework.Screens.ScreenStack", "stack")?;
        let count = self.p.i32(stack + 0x10)? as i64;
        let at = |i: i64| self.p.ptr(self.p.ptr(stack + 8)? + (0x10 + 8 * i) as u64);
        let mut screen = at(count - 1)?;
        let (mut state, mut in_player) = self.state(game, screen);
        // A pushed screen is on the stack before it loads: its injected fields read null, so the results screen read as
        // "menu" for a frame and a finished play became an abort (G835LX 2026-11-27). Only the results screen goes over a
        // player, so an unknown screen over one is that results screen still loading: the player holds the frame until then.
        if state == "menu" && count >= 2 {
            if let Some(below) = at(count - 2).filter(|&b| self.state(game, b) == ("play", true)) {
                (screen, state, in_player) = (below, "play", true);
            }
        }
        self.selected_mods(game);
        let working = self.p.ptr(self.at(game, GAME, "<Beatmap>k__BackingField")? + 0x20)?;
        let info = self.at(working, WORKING, "BeatmapInfo")?;
        let hash = self.p.string(self.at(info, "osu.Game.Beatmaps.BeatmapInfo", "<Hash>k__BackingField")?)?;
        let clock = self.at(game, GAME, "beatmapClock")?;
        let source = self.at(clock, "osu.Game.Beatmaps.FramedBeatmapClock", "finalClockSource")?;
        let time = self.p.f64(source + self.off("osu.Framework.Timing.FramedClock", "<CurrentTime>k__BackingField")?)?.round();
        let storage = self.at(self.at(game, GAME, "<Storage>k__BackingField")?, "osu.Game.IO.WrappedStorage", "<UnderlyingStorage>k__BackingField")?;
        let songs = Path::new(&self.p.string(self.at(storage, "osu.Framework.Platform.Storage", "<BasePath>k__BackingField")?)?).join("files");
        let mut seen = Seen { state, time, mods: self.menu_mods.clone(), songs: songs.to_string_lossy().into_owned(), id: self.p.i32(info + self.off("osu.Game.Beatmaps.BeatmapInfo", "<OnlineID>k__BackingField")?)? as i64, ..Seen::default() };
        if hash.len() > 2 {
            seen.file = Path::new(&hash[..1]).join(&hash[..2]).join(&hash).to_string_lossy().into_owned();
        }
        if in_player {
            let score = self.at(screen, "osu.Game.Screens.Play.Player", "<Score>k__BackingField")?;
            let info = self.p.ptr(score + 8).filter(|i| score != 0 && *i != 0)?;
            // Empty for a moment after the player loads (the old tosu feed showed nomod there): the selection still holds.
            seen.mods = Some(self.score_mods(info)?).filter(|m| m["array"].as_array().is_some_and(|a| !a.is_empty())).unwrap_or(seen.mods);
            seen.hits = self.hits(info)?;
            seen.replay = false; // a replay's result names its player, which the watcher compares
            let track = self.at(self.at(clock, "osu.Game.Beatmaps.FramedBeatmapClock", "decoupledTrack")?, "osu.Framework.Timing.DecouplingFramedClock", "<Source>k__BackingField")?;
            seen.length = self.p.f64(track + self.off("osu.Framework.Audio.Track.Track", "length")?)?.round();
        }
        if state == "resultScreen" {
            seen.results = self.results(screen).unwrap_or(Value::Null);
            seen.profile = self.user(game).unwrap_or_default();
        }
        Some(seen)
    }
}
