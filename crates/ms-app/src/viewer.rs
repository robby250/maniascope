//! The selected chart: its own analysis, independent of the recommender. The newest request replaces pending ones.
use ms_calc::card::{card_top, describe, display_name};
use ms_calc::chart::{parse, Chart};
use ms_calc::features::compute_selected;
use ms_calc::params::Params;
use ms_calc::val::{Dict, Val};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

const REMEMBERED: usize = 64;

pub struct Entry {
    pub name: String,
    pub rating: f64,
    pub parts: Vec<String>,
    pub tags: Vec<String>, // modifier tags beside the name (Tech, Stamina, Mash)
}

impl Analysis {
    /// The dan of the chart as shown (`ms_rec::dans::label`).
    pub fn dan(&self) -> Option<String> {
        let secs = self.span.filter(|_| self.dan_course).map(|(a, b)| (b - a) / 1000. / self.rate);
        ms_rec::dans::label(self.keys, self.overall, self.press, self.ln_notes / self.notes.max(1) as f64, secs, Some(&self.dan_mix).filter(|m| !m.is_empty()).map(Vec::as_slice), Some(&self.dan_vibro), self.course)
    }

    /// The O2Jam level, on the charts that read on the LN dans (`dans::ln_shown`).
    pub fn o2jam_shown(&self) -> Option<f64> {
        self.o2jam.filter(|_| ms_rec::dans::ln_shown(self.keys, self.overall, self.press))
    }
}

pub struct Tech {
    pub t: f64,
    pub pattern: f64,
    pub rhythm: f64,
    pub why: String,
}

/// One analysis, in display form: frames read this, never the result dictionary.
pub struct Analysis {
    pub path: PathBuf,
    pub rate: f64,
    /// The mods the analysis includes: their tag (`ms_calc::mods`), "" for the chart as written.
    pub mods: String,
    pub keys: i64,
    pub title: String,
    pub artist: String,
    pub version: String,
    pub creator: String,
    pub overall: f64,
    pub press: f64, // overall with holds as taps: the regular dans read it
    pub notes: usize,
    pub ln_notes: f64,
    pub nps: Option<f64>,
    pub span: Option<(f64, f64)>, // first note, last end, ms
    pub timeline: Vec<f64>,
    pub entries: Vec<Entry>,
    pub tags: Vec<String>,
    pub also: Vec<(&'static str, Vec<&'static str>)>, // "also" families; the card names those off its shown rows
    pub bars: Vec<(String, String, f64)>, // skill key, display name, value: this keymode's skills
    pub peak_nps: Option<(f64, f64)>, // the densest 2 s at this rate: NPS, where it starts (ms of chart time)
    pub bid: Option<i64>, // the chart's BeatmapID, for its website page
    pub names: Vec<(String, String)>, // key, display name
    pub tech: Vec<Tech>,
    pub dan_vibro: ms_rec::dans::Vibro,
    pub dan_mix: ms_rec::dans::Mix, // the skill mix its dans are read with (`dans::mix`)
    pub o2jam: Option<f64>, // O2Jam level (7K), from the scores above
    pub dan_course: bool, // the file is a dan course, any set (`dans::is_course`): its dan reads with the length discount
    pub course: Option<(&'static str, &'static str)>, // a tier's newest dan course at 1.0× without mods: (series, tier) (`dans::course`)
}

/// recdata.raw_nps: chord-inclusive heads over first-to-last head seconds.
pub fn raw_nps(c: &Chart, rate: f64) -> Option<f64> {
    let span = c.t.last()? - c.t.first()?;
    (rate.is_finite() && rate > 0. && span > 0.).then(|| c.len() as f64 * rate * 1000. / span)
}

/// The densest 2 s of real time at `rate`: (NPS, chart ms where that window starts).
pub fn peak_nps(c: &Chart, rate: f64) -> Option<(f64, f64)> {
    let window = 2000. * rate;
    let mut t = c.t.clone();
    t.sort_by(f64::total_cmp);
    let (mut from, mut best) = (0, None::<(usize, f64)>);
    for (i, x) in t.iter().enumerate() {
        while x - t[from] >= window {
            from += 1;
        }
        if best.is_none_or(|b| i + 1 - from > b.0) {
            best = Some((i + 1 - from, t[from]));
        }
    }
    best.map(|(n, at)| (n as f64 / 2., at))
}

/// `BeatmapID:` of the .osu text, when it has one.
fn beatmap_id(data: &[u8]) -> Option<i64> {
    String::from_utf8_lossy(data).lines().find_map(|l| l.trim().strip_prefix("BeatmapID:")).and_then(|v| v.trim().parse().ok()).filter(|b| *b > 0)
}

fn strings(v: Option<&Val>) -> Vec<String> {
    match v {
        Some(Val::List(l) | Val::Tuple(l)) => l.iter().filter_map(|x| if let Val::Str(s) = x { Some(s.clone()) } else { None }).collect(),
        _ => Vec::new(),
    }
}

fn text(d: &Dict, k: &str) -> String {
    if let Some(Val::Str(s)) = d.get(k) { s.clone() } else { String::new() }
}

/// One bar per shown name (7K Stream and Delay are both "Stream": the stronger).
fn bars(names: &[(String, String)], sc: &Dict) -> Vec<(String, String, f64)> {
    let mut out: Vec<(String, String, f64)> = Vec::new();
    for (k, n) in names {
        let v = sc.fget(k, 0.);
        match out.iter_mut().find(|b| b.1 == *n) {
            Some(b) => b.2 = b.2.max(v),
            None => out.push((k.clone(), n.clone(), v)),
        }
    }
    out
}

/// The viewer's mods suffix for Random before its seed is drawn (`App::mods`).
pub const RANDOM_ESTIMATE: &str = "RD?";

pub fn analyse(path: &Path, rate: f64, mods: &str, prm: &Params) -> Result<Analysis, String> {
    let plain = std::fs::read(path).map_err(|e| e.to_string())?;
    let sha: String = sha2::Digest::finalize(<sha2::Sha256 as sha2::Digest>::new_with_prefix(&plain)).iter().map(|b| format!("{b:02x}")).collect();
    // `RANDOM_ESTIMATE` (Random before its seed): the mean over the three fixed shuffles (plan 2026-11-20 D)
    let tags: Vec<String> = match mods.strip_suffix(RANDOM_ESTIMATE) {
        Some(rest) => ms_calc::mods::RANDOM_SEEDS.iter().map(|&s| ms_calc::mods::Mods { random: Some(Some(s)), ..ms_calc::mods::Mods::from_tag(rest.trim_end_matches('+')) }.tag()).collect(),
        None => vec![mods.to_string()],
    };
    let mut all = Vec::new();
    for tag in &tags {
        // the chart as played with the mods: its own file
        let data = if tag.is_empty() { plain.clone() } else { ms_calc::mods::tagged(&plain, tag) };
        let chart = parse(&data).map_err(|e| format!("{e:?}"))?;
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| compute_selected(&data, &chart, rate, true, prm))).map_err(|_| "internal error (see crash.log)".to_string())??;
        all.push((data, chart, res));
    }
    let res = if all.len() == 1 { all[0].2.clone() } else {
        let vals: Vec<Val> = all.iter().map(|x| Val::Dict((*x.2).clone())).collect();
        match ms_calc::val::mean(&vals.iter().collect::<Vec<_>>()) {
            Val::Dict(d) => std::sync::Arc::new(d),
            _ => unreachable!("a mean of dicts is a dict"),
        }
    };
    let (data, chart) = (&all[0].0, &all[0].1);
    let sc = res.dict("scores").ok_or("no scores")?;
    let keys = chart.keys as i64;
    let names: Vec<(String, String)> = ms_calc::taxonomy::rated(chart.keys).iter().filter(|s| ms_calc::taxonomy::shown(**s)).map(|s| (s.name().to_string(), display_name(*s).to_string())).collect();
    let entries = card_top(&res, crate::windows::MAX_SKILLS).iter().filter_map(|e| if let Val::Dict(e) = e { Some(Entry { name: text(e, "name"), rating: e.f("rating"), parts: strings(e.get("parts")), tags: strings(e.get("tags")) }) } else { None }).collect();
    let tech = match res.get("tech_where") {
        Some(Val::List(l)) => l.iter().filter_map(|w| if let Val::Dict(w) = w { Some(Tech { t: w.f("t"), pattern: w.f("pattern"), rhythm: w.f("rhythm"), why: text(w, "why") }) } else { None }).collect(),
        _ => Vec::new(),
    };
    Ok(Analysis {
        path: path.to_path_buf(), rate, mods: mods.to_string(), keys, overall: sc.f("overall"), press: res.fget("press_overall", sc.f("overall")), notes: res.fget("notes", 0.) as usize, ln_notes: res.fget("ln_notes", 0.), nps: raw_nps(&chart, rate), peak_nps: peak_nps(&chart, rate), bid: beatmap_id(&data),
        span: (chart.len() >= 2).then(|| (chart.t[0], chart.last_end())), timeline: res.get("timeline").map_or_else(Vec::new, Val::list_f), entries, tags: describe(&res, &prm.k).1.into_iter().filter(|t| !t.starts_with("also ")).collect(), also: ms_calc::card::also(&res),
        bars: bars(&names, sc), names, tech,
        dan_mix: ms_rec::dans::mix(|k| sc.fget(k, 0.)),
        dan_vibro: ms_rec::dans::Vibro { rating: sc.fget("vibro", 0.), ..ms_rec::dans::vibro_runs(&chart, rate, &prm.k) }, title: chart.title.clone(), artist: chart.artist.clone(), version: chart.version.clone(), creator: chart.creator.clone(),
        o2jam: ms_rec::o2jam::level(keys, |k| sc.fget(k, 0.), res.fget("ln_notes", 0.) / res.fget("notes", 1.).max(1.), if chart.len() >= 2 { (chart.last_end() - chart.t[0]) / 1000. / rate } else { 0. }, res.fget("notes", 0.)),
        dan_course: mods.is_empty() && ms_rec::dans::is_course(&sha),
        course: (rate == 1. && mods.is_empty()).then(|| ms_rec::dans::course(&sha)).flatten(),
    })
}

#[derive(Clone, PartialEq)]
pub struct Request {
    pub generation: u64,
    pub path: PathBuf,
    pub rate: f64,
    pub mods: String,
}

pub struct Done {
    pub request: Request,
    pub result: Result<Arc<Analysis>, String>,
}

#[derive(Default)]
struct Slot {
    pending: Option<Request>,
    stopped: bool,
}

#[derive(Default)]
pub struct Viewer {
    slot: Mutex<Slot>,
    wake: Condvar,
    memory: Mutex<VecDeque<(Option<std::time::SystemTime>, Arc<Analysis>)>>,
}

fn stamp(p: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(p).ok()?.modified().ok()
}

impl Viewer {
    pub fn cached(&self, r: &Request) -> Option<Arc<Analysis>> {
        let mut memory = self.memory.lock().unwrap();
        let now = stamp(&r.path);
        let at = memory.iter().position(|(at, a)| a.path == r.path && a.rate == r.rate && a.mods == r.mods && *at == now)?;
        let hit = memory.remove(at)?;
        memory.push_back(hit.clone());
        Some(hit.1)
    }

    pub fn request(&self, r: Option<Request>) {
        self.slot.lock().unwrap().pending = r;
        self.wake.notify_one();
    }

    pub fn stop(&self) {
        self.slot.lock().unwrap().stopped = true;
        self.wake.notify_one();
    }

    /// Runs on its own thread until `stop`.
    pub fn run(&self, prm: &Params, done: impl Fn(Done)) {
        loop {
            let request = {
                let mut slot = self.slot.lock().unwrap();
                while slot.pending.is_none() && !slot.stopped {
                    slot = self.wake.wait(slot).unwrap();
                }
                if slot.stopped {
                    return;
                }
                slot.pending.take().unwrap()
            };
            let before = stamp(&request.path);
            let result = analyse(&request.path, ms_calc::py::round_digits(request.rate, 4), &request.mods, prm).map(Arc::new);
            if before != stamp(&request.path) {
                continue; // the chart changed under the analysis: a later observation asks again
            }
            if let Ok(a) = &result {
                let mut memory = self.memory.lock().unwrap();
                memory.push_back((before, a.clone()));
                if memory.len() > REMEMBERED {
                    memory.pop_front();
                }
            }
            done(Done { request, result });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ms_calc::features::standard_params;
    use std::sync::mpsc::channel;

    /// Plan 2026-11-20 D: a one-hand trill (columns 1–2 of 4K) under Random is one hand's trill only for the shuffles that keep
    /// both columns on a hand: the three-shuffle mean rates it apart from the chart as written, the same every time.
    #[test]
    fn random_before_its_seed_is_the_mean_of_three_shuffles() {
        let dir = std::env::temp_dir().join(format!("ms-random-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("trill.osu");
        let mut text = "osu file format v14\n\n[General]\nMode: 3\n\n[Difficulty]\nCircleSize:4\nOverallDifficulty:8\n\n[HitObjects]\n".to_string();
        for i in 0..600 {
            text.push_str(&format!("{},192,{},1,0,0:0:0:0:\n", [64, 192][i % 2], 1000 + i * 70));
        }
        std::fs::write(&path, text).unwrap();
        let prm = standard_params();
        let plain = analyse(&path, 1., "", &prm).unwrap();
        let (a, b) = (analyse(&path, 1., RANDOM_ESTIMATE, &prm).unwrap(), analyse(&path, 1., RANDOM_ESTIMATE, &prm).unwrap());
        assert_eq!((a.overall, &a.bars), (b.overall, &b.bars));
        assert!((a.overall / plain.overall - 1.).abs() > 0.01, "{} {}", a.overall, plain.overall);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// User 2026-11-22: "the regular dan should show for LN maps as if there are no holds", without a second analysis; 2026-12-06:
    /// "regular to follow the difficulty rating BUT without LNs": the chart's rating with its hold load taken out of the same
    /// analysis, under the chart's own families correction and the note model's reading of it as taps: at its Hold Off chart's
    /// rating or slightly over ("very slightly harder than hold-off on average", 11-22).
    #[test]
    fn the_regular_dan_of_a_chart_with_holds_reads_its_rating_without_the_holds_from_one_analysis() {
        let dir = std::env::temp_dir().join(format!("ms-press-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ln.osu");
        let mut text = "osu file format v14\n\n[General]\nMode: 3\n\n[Difficulty]\nCircleSize:4\nOverallDifficulty:8\n\n[HitObjects]\n".to_string();
        for i in 0..600 {
            let t = 1000 + i * 90;
            // every third note a hold: the same hand presses under it (all-hold stairs, every press under three holds, read +12 %)
            text.push_str(&if i % 3 == 0 { format!("{},192,{t},128,0,{}:0:0:0:0:\n", (i % 4) * 128 + 64, t + 300) } else { format!("{},192,{t},1,0,0:0:0:0:\n", (i % 4) * 128 + 64) });
        }
        std::fs::write(&path, text).unwrap();
        let prm = standard_params();
        let (held, off) = (analyse(&path, 1., "", &prm).unwrap(), analyse(&path, 1., "HO", &prm).unwrap());
        assert_eq!(off.press, off.overall, "no holds: the press rating is the rating");
        assert!(held.press < held.overall, "the holds' load out: {} {}", held.press, held.overall);
        assert!((-0.01..0.06).contains(&(held.press / off.overall - 1.)), "at the Hold Off chart's rating or slightly over: {} {}", held.press, off.overall);
        assert!((held.overall / held.press - 1.).abs() > 0.01, "holds change the rating: {} {}", held.overall, held.press);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn write(path: &Path, gap: i64) {
        let mut text = "osu file format v14\n\n[General]\nMode: 3\n\n[Difficulty]\nCircleSize:4\nOverallDifficulty:8\n\n[TimingPoints]\n0,500,4,1,0,100,1,0\n\n[HitObjects]\n".to_string();
        for i in 0..300 {
            text.push_str(&format!("{},192,{},1,0,0:0:0:0:\n", (i % 4) * 128 + 64, 1000 + i * gap));
        }
        std::fs::write(path, text).unwrap();
    }

    #[test]
    fn content_rate_and_sv_each_miss_the_memory_and_the_latest_request_wins() {
        let dir = std::env::temp_dir().join(format!("ms-viewer-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (old, new) = (dir.join("old.osu"), dir.join("new.osu"));
        write(&old, 80);
        write(&new, 90);
        let viewer = Arc::new(Viewer::default());
        let request = |path: &PathBuf, generation| Request { generation, path: path.clone(), rate: 1., mods: String::new() };
        viewer.request(Some(request(&old, 1)));
        viewer.request(Some(request(&new, 2))); // the viewer never got to the old one
        let (tx, rx) = channel();
        let thread = { let v = viewer.clone(); std::thread::spawn(move || { let prm = standard_params(); v.run(&prm, |d| tx.send(d).unwrap()); }) };
        let done = rx.recv().unwrap();
        assert_eq!(done.request.generation, 2);
        let hit = request(&new, 3);
        assert!(viewer.cached(&hit).is_some());
        assert!(viewer.cached(&Request { rate: 1.1, ..hit.clone() }).is_none());
        assert!(viewer.cached(&Request { mods: "CS".into(), ..hit.clone() }).is_none());
        std::thread::sleep(std::time::Duration::from_millis(20));
        write(&new, 70);
        assert!(viewer.cached(&hit).is_none(), "an edited chart is not the analysed one");
        viewer.stop();
        thread.join().unwrap();
        let _ = std::fs::remove_dir_all(dir);
    }
}
