//! Map images off the UI thread: the selected map's, blurred and dimmed behind the main and playlist windows (user
//! 2026-11-21: "the background image changes with the selected map"; the newest selection wins), and each playlist
//! card's own (user 2026-12-21, from the DanLens fork). One worker, one lazer index: the selection goes first.
use crate::app::{Mail, Msg};
use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions};
use ms_data::paths;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Sender};
use std::time::{Instant, SystemTime};

const FADE: f64 = 0.3; // seconds a new image takes to come in
const CARD_W: u32 = 480; // a card image's width: a list row at 1.5× scale
const CARD_KEEP: usize = 96; // card images held; the oldest go first
/// One map's image, blurred, at its own brightness (the window dims it by how bright the part it shows is);
/// `lum`: its brightness on a GRID × GRID raster.
pub struct Images {
    pub light: ColorImage,
    pub lum: Vec<f32>,
    pub card: ColorImage, // sharp, for the main window's title card (user 2026-12-21)
}

pub const GRID: usize = 16;

/// The background file a chart names: its `[Events]` line `0,0,"file",…`.
pub fn named(chart: &str) -> Option<String> {
    let events = chart.split("[Events]").nth(1)?;
    events.lines().take_while(|l| !l.starts_with('[')).find_map(|l| {
        let mut parts = l.splitn(3, ',');
        (parts.next()?.trim() == "0" && parts.next().is_some()).then(|| parts.next())?.map(|rest| rest.split(',').next().unwrap_or("").trim().trim_matches('"').replace('\\', "/"))
    }).filter(|n| !n.is_empty())
}

/// lazer keeps files by hash: every chart's image hash, read from its database when a chart is new to us.
/// stable's charts reach us as stable_store links, which have no image beside them: their Songs folder comes from
/// osu!.db by md5. Each database is read again only when it changed, a minute apart at most.
#[derive(Default)]
struct Index {
    by_chart: HashMap<String, String>,
    read: Option<(Option<SystemTime>, Instant)>,
    stable: HashMap<String, PathBuf>, // md5 → the chart in stable's Songs folder
    stable_read: Option<(Option<SystemTime>, Instant)>,
}

fn stale(read: Option<(Option<SystemTime>, Instant)>, stamp: Option<SystemTime>) -> bool {
    read.is_none_or(|(at, when)| at != stamp && when.elapsed().as_secs() >= 60)
}

impl Index {
    fn file(&mut self, chart: &str) -> Option<PathBuf> {
        let root = paths::lazer_data();
        let realm = root.join("client.realm");
        let stamp = std::fs::metadata(&realm).ok().and_then(|m| m.modified().ok());
        if !self.by_chart.contains_key(chart) && stale(self.read, stamp) {
            if let Ok(found) = ms_data::imports::with_copy(&realm, ms_data::realm::backgrounds) {
                self.by_chart = found;
            }
            self.read = Some((stamp, Instant::now()));
        }
        paths::local_file(self.by_chart.get(chart)?, &root).filter(|p| p.is_file())
    }

    fn stable_chart(&mut self, md5: &str) -> Option<PathBuf> {
        let root = paths::stable_data();
        let db = root.join("osu!.db");
        let stamp = std::fs::metadata(&db).ok().and_then(|m| m.modified().ok());
        if !self.stable.contains_key(md5) && stale(self.stable_read, stamp) {
            if let Some((_, charts)) = std::fs::read(&db).ok().and_then(|b| ms_data::stable::library(&b).ok()) {
                let songs = ms_data::imports::stable_songs(&root);
                self.stable = charts.into_iter().map(|c| (c.md5.to_ascii_lowercase(), songs.join(c.folder).join(c.file))).collect();
            }
            self.stable_read = Some((stamp, Instant::now()));
        }
        self.stable.get(md5).cloned()
    }
}

/// The Songs folder of a set osu!.db doesn't list yet: stable names it "<set id> <artist> - <title>".
fn stable_set(id: i64) -> Option<PathBuf> {
    let songs = ms_data::imports::stable_songs(&paths::stable_data());
    let prefix = format!("{id} ");
    std::fs::read_dir(paths::long_path(&songs)).ok()?.flatten()
        .find(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(&prefix) || n == prefix.trim_end()))
        .map(|e| e.path())
}

/// A map's image in its stable Songs folder `dir` (Windows: past MAX_PATH): the file the chart names, in any letter case
/// (archives made on Windows), else one named bg/background, else the folder's largest picture (a chart without its
/// `[Events]` line, user 2026-12-21 from the DanLens fork). Never in a content store, whose folders hold other maps' files.
fn in_folder(dir: &Path, name: Option<&str>) -> Option<PathBuf> {
    let exact = name.map(|n| paths::long_path(&dir.join(n))).filter(|p| p.is_file());
    if exact.is_some() {
        return exact;
    }
    let pictures: Vec<PathBuf> = std::fs::read_dir(paths::long_path(dir)).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| ["jpg", "jpeg", "png"].contains(&e.to_ascii_lowercase().as_str())) && p.is_file())
        .collect();
    let lower = |p: &Path, part: fn(&Path) -> Option<&std::ffi::OsStr>| part(p).and_then(|s| s.to_str()).map(str::to_ascii_lowercase);
    let named = name.map(|n| n.rsplit('/').next().unwrap_or(n).to_ascii_lowercase()).and_then(|n| pictures.iter().find(|p| lower(p, Path::file_name).as_deref() == Some(n.as_str())));
    named.or_else(|| pictures.iter().find(|p| matches!(lower(p, Path::file_stem).as_deref(), Some("bg" | "background"))))
        .cloned()
        .or_else(|| pictures.into_iter().max_by_key(|p| std::fs::metadata(p).map_or(0, |m| m.len())))
}

/// A chart file under its sha256: lazer's store or stable_store.
fn in_store(chart: &Path) -> bool {
    chart.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.len() == 64 && n.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// `BeatmapSetID:` of a chart, when it has one.
fn set_id(chart: &str) -> Option<i64> {
    chart.lines().find_map(|l| l.trim().strip_prefix("BeatmapSetID:")).and_then(|v| v.trim().parse().ok()).filter(|id| *id > 0)
}

fn find(chart: &Path, index: &mut Index) -> Option<PathBuf> {
    let data = std::fs::read(paths::long_path(chart)).ok()?;
    let text = String::from_utf8_lossy(&data);
    let name = named(&text);
    if !in_store(chart) {
        return in_folder(chart.parent()?, name.as_deref()); // stable's Songs folder
    }
    index.file(chart.file_name()?.to_str()?)
        .or_else(|| {
            // a stable chart: its folder from osu!.db, else (stable writes osu!.db when it closes) by its set's folder name
            let folder = index.stable_chart(&format!("{:x}", md5::compute(&data))).and_then(|p| Some(p.parent()?.to_path_buf()))
                .or_else(|| stable_set(set_id(&text)?))?;
            in_folder(&folder, name.as_deref())
        })
}


fn colour(img: &image::RgbaImage) -> ColorImage {
    ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw())
}

/// A card's image: CARD_W wide, the middle band of the picture at 3:1 (a row crops it further), dimmed by its brightness.
pub fn decode_card(data: &[u8]) -> Option<ColorImage> {
    Some(card_of(&image::load_from_memory(data).ok()?))
}

fn card_of(full: &image::DynamicImage) -> ColorImage {
    let small = full.thumbnail(CARD_W, CARD_W).to_rgba8();
    let (w, h) = small.dimensions();
    let band = (w / 3).clamp(1, h);
    let mut img = image::imageops::crop_imm(&small, 0, (h - band) / 2, w, band).to_image();
    let lum = img.pixels().map(|p| 0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2])).sum::<f32>() / (255. * img.pixels().len().max(1) as f32);
    // under the card's glass, so lighter than the window's: a bright picture down to about half, a dark one as it is
    let k = ((0.25 + 0.2 * lum) / lum.max(0.01)).min(1.);
    for p in img.pixels_mut() {
        for c in &mut p.0[..3] {
            *c = (f32::from(*c) * k) as u8;
        }
    }
    colour(&img)
}

pub fn decode(data: &[u8]) -> Option<Images> {
    let full = image::load_from_memory(data).ok()?;
    let card = card_of(&full);
    // Small, then stretched by the GPU's linear filter: a wide blur for the cost of a thumbnail.
    let light = image::imageops::blur(&full.thumbnail(320, 320).to_rgba8(), 2.5);
    let (w, h) = (light.width() as usize, light.height() as usize);
    let mut lum = vec![(0f32, 0u32); GRID * GRID];
    for (x, y, p) in light.enumerate_pixels() {
        let cell = &mut lum[(y as usize * GRID / h.max(1)).min(GRID - 1) * GRID + (x as usize * GRID / w.max(1)).min(GRID - 1)];
        *cell = (cell.0 + (0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2])) / 255., cell.1 + 1);
    }
    // an image under 16 px a side leaves cells empty: they take the whole image's brightness
    let all = lum.iter().map(|c| c.0).sum::<f32>() / lum.iter().map(|c| c.1).sum::<u32>().max(1) as f32;
    Some(Images { light: colour(&light), card, lum: lum.into_iter().map(|(s, n)| if n == 0 { all } else { s / n as f32 }).collect() })
}

type Shown = (TextureHandle, std::sync::Arc<Vec<f32>>, TextureHandle);

enum Job {
    Selected(PathBuf),
    Card(Vec<String>), // charts' sha256s, the first with a picture wins; the first names the card
}

pub struct Backdrop {
    tx: Sender<Job>,
    wanted: Option<PathBuf>,
    shown: Option<Shown>,
    before: Option<Shown>, // fades out under the new one
    since: f64,
    cards: HashMap<String, Option<TextureHandle>>, // asked for (None until it arrives, or without an image)
    card_order: VecDeque<String>,
}

impl Backdrop {
    pub fn new(mail: Mail) -> Self {
        let (tx, rx) = channel::<Job>();
        std::thread::Builder::new().name("backdrop".into()).spawn(move || {
            let mut index = Index::default();
            let (mut selected, mut cards) = (None, VecDeque::new());
            let take = |job, selected: &mut Option<PathBuf>, cards: &mut VecDeque<Vec<String>>| match job {
                Job::Selected(chart) => *selected = Some(chart),
                Job::Card(shas) => cards.push_back(shas),
            };
            loop {
                if selected.is_none() && cards.is_empty() {
                    let Ok(job) = rx.recv() else { break };
                    take(job, &mut selected, &mut cards);
                }
                while let Ok(job) = rx.try_recv() {
                    take(job, &mut selected, &mut cards);
                }
                let read = |p: PathBuf| std::fs::read(paths::long_path(&p)).ok();
                if let Some(chart) = selected.take() {
                    let images = find(&chart, &mut index).and_then(read).and_then(|d| decode(&d));
                    mail.send(Msg::Backdrop(chart, images.map(Box::new)));
                } else if let Some(shas) = cards.pop_front() {
                    let image = shas.iter().find_map(|s| ms_rec::pp::chart_path(Some(s)).and_then(|c| find(&c, &mut index)).and_then(read).and_then(|d| decode_card(&d)));
                    mail.send(Msg::CardImage(shas[0].clone(), image));
                }
            }
        }).expect("a thread");
        Backdrop { tx, wanted: None, shown: None, before: None, since: 0., cards: HashMap::new(), card_order: VecDeque::new() }
    }

    /// The selected chart changed.
    pub fn want(&mut self, chart: &Path) {
        if self.wanted.as_deref() != Some(chart) {
            self.wanted = Some(chart.to_path_buf());
            let _ = self.tx.send(Job::Selected(chart.to_path_buf()));
        }
    }

    pub fn arrived(&mut self, ctx: &egui::Context, chart: PathBuf, images: Option<Box<Images>>) {
        if self.wanted.as_ref() != Some(&chart) {
            return;
        }
        self.before = self.shown.take();
        self.shown = images.map(|i| (ctx.load_texture("backdrop", i.light, TextureOptions::LINEAR), std::sync::Arc::new(i.lum), ctx.load_texture("backdrop-card", i.card, TextureOptions::LINEAR)));
        self.since = ctx.input(|i| i.time);
    }

    /// The selected map's sharp image, for the main window's title card.
    pub fn selected_card(&self) -> Option<TextureHandle> {
        self.shown.as_ref().map(|s| s.2.clone())
    }

    /// A playlist card's image from its charts' sha256s (`Pick::image_shas`), held under the first; the first ask sends for it
    /// (a map not on this PC has none).
    pub fn card(&mut self, shas: Vec<String>) -> Option<TextureHandle> {
        let sha = shas.first()?.as_str();
        if let Some(t) = self.cards.get(sha) {
            return t.clone();
        }
        self.cards.insert(sha.to_string(), None);
        self.card_order.push_back(sha.to_string());
        while self.card_order.len() > CARD_KEEP {
            self.card_order.pop_front().map(|old| self.cards.remove(&old));
        }
        let _ = self.tx.send(Job::Card(shas));
        None
    }

    pub fn card_arrived(&mut self, ctx: &egui::Context, sha: String, image: Option<ColorImage>) {
        if let Some(slot) = self.cards.get_mut(&sha) {
            *slot = image.map(|i| ctx.load_texture(format!("card-{sha}"), i, TextureOptions::LINEAR));
        }
    }

    /// The image's layers, oldest first, each with its opacity; repaints only while one fades.
    pub fn layers(&mut self, ctx: &egui::Context) -> Vec<crate::theme::Layer> {
        let fade = ((ctx.input(|i| i.time) - self.since) / FADE).clamp(0., 1.) as f32;
        if fade < 1. {
            ctx.request_repaint();
        } else {
            self.before = None;
        }
        let layer = |t: &Shown, fade| crate::theme::Layer { window: t.0.id(), size: t.0.size_vec2(), lum: t.1.clone(), fade };
        let old = self.before.as_ref().map(|t| layer(t, if self.shown.is_some() { 1. } else { 1. - fade }));
        old.into_iter().chain(self.shown.as_ref().map(|s| layer(s, fade))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chart_names_its_background_and_a_video_line_is_not_one() {
        let chart = "[General]\nAudioFilename: a.mp3\n[Events]\n//Background and Video events\nVideo,0,\"v.mp4\"\n0,0,\"sub\\bg image.jpg\",0,0\n[TimingPoints]\n0,0,\"no.png\"\n";
        assert_eq!(named(chart).as_deref(), Some("sub/bg image.jpg"));
        assert_eq!(named("[Events]\n2,100,200\n[HitObjects]\n"), None);
    }

    #[test]
    fn a_songs_folder_finds_its_image_in_any_case_else_the_bg_else_the_largest() {
        let dir = std::env::temp_dir().join(format!("ms-bg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Cover.JPG"), [0; 10]).unwrap();
        std::fs::write(dir.join("sprite.png"), [0; 50]).unwrap();
        assert_eq!(in_folder(&dir, Some("cover.jpg")), Some(dir.join("Cover.JPG")), "named in another case");
        assert_eq!(in_folder(&dir, None), Some(dir.join("sprite.png")), "nothing named: the largest");
        std::fs::write(dir.join("BG.jpeg"), [0; 5]).unwrap();
        assert_eq!(in_folder(&dir, Some("gone.jpg")), Some(dir.join("BG.jpeg")), "a missing name: the one called bg");
        assert!(in_store(Path::new(&"a".repeat(64))) && !in_store(&dir.join("x.osu")));
        assert_eq!(set_id("[Metadata]\nBeatmapSetID:123\n"), Some(123));
        assert_eq!(set_id("BeatmapSetID:-1\n"), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_that_is_no_image_gives_none_and_an_image_gives_both_sizes() {
        assert!(decode(b"not an image").is_none());
        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(1280, 720, image::Rgba([200, 100, 50, 255]))).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let i = decode(&png).unwrap();
        assert_eq!((i.light.size, i.lum.len()), ([320, 180], GRID * GRID));
        assert!(i.lum.iter().all(|l| (l - 0.46).abs() < 0.02), "its brightness everywhere: {:?}", &i.lum[..3]);
        assert_eq!(decode_card(&png).unwrap().size, [480, 160], "a card: the middle 3:1 band, 480 wide");
    }
}
