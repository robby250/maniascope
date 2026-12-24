//! Read-only reader for lazer's client.realm (Realm file format 24), and lazer_scores.js's dump over it. Layout from
//! realm-core 14.14: nodes are 8-byte headers ("AAAA", flags, 24-bit big-endian size), tables are cluster trees.
//! realm-db-reader only reads format 9.9, from before cluster trees; realm-js meant shipping Node.
use chrono::{TimeZone, Utc};
use memmap2::Mmap;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

type R<T> = Result<T, String>;

pub const FORMAT: u8 = 24;
const FIRST_COL: usize = 1; // Cluster::s_first_col_index
const INNER_FIRST: usize = 3; // ClusterNodeInner::s_first_node_index
const SHIFT: u32 = 8; // Cluster::node_shift_factor
const NULL_LINK_MASK: i64 = 1 << 62; // unresolved links point at tombstones, which the dump treats as absent

#[derive(Clone, Copy)]
struct Node<'a> {
    file: &'a [u8],
    flags: u8,
    width: usize, // bits per element
    size: usize,
    data: usize,
}

impl<'a> Node<'a> {
    fn at(file: &'a [u8], at: u64) -> R<Node<'a>> {
        let at = usize::try_from(at).map_err(|_| "ref out of range")?;
        let head = file.get(at..at + 8).filter(|_| at % 8 == 0).ok_or_else(|| format!("bad node ref {at}"))?;
        let (flags, size) = (head[4], (head[5] as usize) << 16 | (head[6] as usize) << 8 | head[7] as usize);
        let width = (1usize << (flags & 7)) >> 1;
        let node = Node { file, flags, width, size, data: at + 8 };
        let bytes = match (flags >> 3) & 3 {
            0 => (size * width).div_ceil(8),
            1 => size * width,
            _ => size,
        };
        file.get(node.data..node.data + bytes).ok_or_else(|| format!("node {at} runs past the end of the file"))?;
        Ok(node)
    }

    fn inner(&self) -> bool {
        self.flags & 0x80 != 0
    }

    fn has_refs(&self) -> bool {
        self.flags & 0x40 != 0
    }

    fn context(&self) -> bool {
        self.flags & 0x20 != 0
    }

    fn multiply(&self) -> bool {
        (self.flags >> 3) & 3 == 1
    }

    fn bytes(&self) -> &'a [u8] {
        &self.file[self.data..self.data + self.size]
    }

    /// Array::get: sub-byte widths are unsigned, the rest signed.
    fn int(&self, i: usize) -> i64 {
        if i >= self.size {
            return 0;
        }
        let d = &self.file[self.data..];
        match self.width {
            0 => 0,
            1 | 2 | 4 => {
                let bit = i * self.width;
                ((d[bit / 8] >> (bit % 8)) & ((1u16 << self.width) - 1) as u8) as i64
            }
            8 => d[i] as i8 as i64,
            16 => i16::from_le_bytes(d[i * 2..i * 2 + 2].try_into().unwrap()) as i64,
            32 => i32::from_le_bytes(d[i * 4..i * 4 + 4].try_into().unwrap()) as i64,
            _ => i64::from_le_bytes(d[i * 8..i * 8 + 8].try_into().unwrap()),
        }
    }

    /// ArrayUnsigned::get (key arrays).
    fn unsigned(&self, i: usize) -> i64 {
        let d = &self.file[self.data..];
        match self.width {
            8 => d[i] as i64,
            16 => u16::from_le_bytes(d[i * 2..i * 2 + 2].try_into().unwrap()) as i64,
            32 => u32::from_le_bytes(d[i * 4..i * 4 + 4].try_into().unwrap()) as i64,
            _ => self.int(i),
        }
    }

    /// The child at `i`, None for a null ref or a tagged integer.
    fn child(&self, i: usize) -> R<Option<Node<'a>>> {
        let v = self.int(i);
        if v == 0 || v & 1 == 1 { Ok(None) } else { Node::at(self.file, v as u64).map(Some) }
    }

    fn need(&self, i: usize) -> R<Node<'a>> {
        self.child(i)?.ok_or_else(|| format!("missing child {i}"))
    }

    /// One string of a string leaf; None = null.
    fn string(&self, i: usize) -> R<Option<String>> {
        let text = |b: &[u8]| Some(String::from_utf8_lossy(b).into_owned());
        if !self.has_refs() {
            if !self.multiply() {
                return Err("enumerated string column".to_string());
            }
            if self.width == 0 {
                return Ok(None);
            }
            let cell = &self.file[self.data + i * self.width..self.data + (i + 1) * self.width];
            let pad = cell[self.width - 1] as usize;
            return Ok(if pad == self.width { None } else { text(&cell[..self.width - 1 - pad]) });
        }
        if self.context() {
            let Some(blob) = self.child(i)? else { return Ok(None) };
            let b = blob.bytes();
            return Ok(text(&b[..b.len().saturating_sub(1)]));
        }
        let (offsets, blob, nulls) = (self.need(0)?, self.need(1)?, self.need(2)?);
        if nulls.int(i) != 0 {
            return Ok(None);
        }
        let begin = if i > 0 { offsets.int(i - 1) as usize } else { 0 };
        let end = offsets.int(i) as usize;
        let b = blob.bytes().get(begin..end.saturating_sub(1)).ok_or("bad string offsets")?;
        Ok(text(b))
    }

    /// The number of strings in a string leaf.
    fn string_count(&self) -> R<usize> {
        Ok(if self.has_refs() && !self.context() { self.need(0)?.size } else { self.size })
    }

    /// The strings of a list of strings (BPlusTree of string leaves), in order.
    fn string_tree(&self, out: &mut Vec<Option<String>>) -> R<()> {
        if self.inner() {
            for i in 1..self.size.saturating_sub(1) {
                self.need(i)?.string_tree(out)?;
            }
        } else {
            for i in 0..self.string_count()? {
                out.push(self.string(i)?);
            }
        }
        Ok(())
    }

    /// The values of a list (BPlusTree), in order.
    fn tree(&self, out: &mut Vec<i64>) -> R<()> {
        if self.inner() {
            for i in 1..self.size.saturating_sub(1) {
                self.need(i)?.tree(out)?;
            }
        } else {
            out.extend((0..self.size).map(|i| self.int(i)));
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct Column {
    index: usize,
    kind: u8,
    nullable: bool,
    list: bool,
}

/// A table's clusters and keys. Keys ascend through the tree, so a link resolves by binary search.
pub struct Table<'a> {
    columns: Vec<(String, Column)>,
    leaves: Vec<(Node<'a>, usize)>, // cluster, rows
    pub keys: Vec<i64>,
}

/// `Table::texts`.
pub struct Texts<'a> {
    leaves: Vec<(usize, Node<'a>)>, // first row, the column's leaf
    damage: std::cell::RefCell<Option<String>>,
}

impl Texts<'_> {
    /// None: null, or unreadable (`sound` tells).
    fn get(&self, row: usize) -> Option<String> {
        let (first, leaf) = self.leaves[self.leaves.partition_point(|l| l.0 <= row).checked_sub(1)?];
        leaf.string(row - first).unwrap_or_else(|e| { *self.damage.borrow_mut() = Some(e); None })
    }

    /// Every row asked for was readable: a list with holes would take charts out of the library.
    fn sound(&self) -> R<()> {
        self.damage.borrow_mut().take().map_or(Ok(()), Err)
    }
}

impl<'a> Table<'a> {
    fn open(top: Node<'a>) -> R<Table<'a>> {
        let spec = top.need(0)?;
        let (names, keys) = (spec.need(1)?, spec.need(5)?);
        let mut columns = Vec::new();
        for i in 0..keys.size {
            let key = keys.int(i);
            let attrs = (key >> 22) & 0xff;
            // Backlink columns sit after the named ones and have no name.
            if i < names.size {
                columns.push((names.string(i)?.unwrap_or_default(), Column { index: (key & 0xffff) as usize, kind: ((key >> 16) & 0x3f) as u8, nullable: attrs & 16 != 0, list: attrs & 32 != 0 }));
            }
        }
        let mut table = Table { columns, leaves: Vec::new(), keys: Vec::new() };
        if let Some(root) = top.child(2)? {
            table.walk(root, 0)?;
        }
        Ok(table)
    }

    fn walk(&mut self, node: Node<'a>, offset: i64) -> R<()> {
        if node.inner() {
            let keys = node.child(0)?;
            let shift = (node.int(1) >> 1) as u32 * SHIFT;
            for c in INNER_FIRST..node.size {
                let i = c - INNER_FIRST;
                let at = keys.map_or((i as i64) << shift, |k| k.unsigned(i));
                self.walk(node.need(c)?, offset + at)?;
            }
            return Ok(());
        }
        let first = node.int(0);
        let keys = if first & 1 == 1 { None } else { Some(node.need(0)?) };
        let rows = keys.map_or((first >> 1) as usize, |k| k.size);
        self.keys.extend((0..rows).map(|i| offset + keys.map_or(i as i64, |k| k.unsigned(i))));
        self.leaves.push((node, rows));
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// The row of a key.
    pub fn row(&self, key: i64) -> Option<usize> {
        self.keys.binary_search(&key).ok()
    }

    fn column(&self, name: &str, kinds: &[u8]) -> R<&Column> {
        let c = self.columns.iter().find(|c| c.0 == name).map(|c| &c.1).ok_or_else(|| format!("no column {name}"))?;
        if kinds.contains(&c.kind) { Ok(c) } else { Err(format!("column {name} has type {}", c.kind)) }
    }

    fn cells<T>(&self, c: &Column, f: impl Fn(Node<'a>, usize) -> R<T>) -> R<Vec<T>> {
        let mut out = Vec::with_capacity(self.keys.len());
        for (cluster, rows) in &self.leaves {
            let leaf = cluster.need(c.index + FIRST_COL)?;
            for i in 0..*rows {
                out.push(f(leaf, i)?);
            }
        }
        Ok(out)
    }

    pub fn ints(&self, name: &str) -> R<Vec<Option<i64>>> {
        let c = self.column(name, &[0])?.clone();
        let nullable = c.nullable;
        self.cells(&c, |leaf, i| Ok(if nullable {
            let v = leaf.int(i + 1);
            (v != leaf.int(0)).then_some(v)
        } else {
            Some(leaf.int(i))
        }))
    }

    pub fn bools(&self, name: &str) -> R<Vec<bool>> {
        let c = self.column(name, &[1])?.clone();
        if c.nullable {
            return Err(format!("nullable bool {name}"));
        }
        self.cells(&c, |leaf, i| Ok(leaf.int(i) != 0))
    }

    pub fn strings(&self, name: &str) -> R<Vec<Option<String>>> {
        let c = self.column(name, &[2])?.clone();
        self.cells(&c, |leaf, i| leaf.string(i))
    }

    /// A string column read a row at a time: every file name and hash of a library at once was ~90 MB of the start's memory peak.
    pub fn texts(&self, name: &str) -> R<Texts<'a>> {
        let index = self.column(name, &[2])?.index;
        let mut at = 0;
        let leaves = self.leaves.iter().map(|&(cluster, rows)| {
            at += rows;
            Ok((at - rows, cluster.need(index + FIRST_COL)?))
        }).collect::<R<_>>()?;
        Ok(Texts { leaves, damage: Default::default() })
    }

    /// A list-of-strings column.
    pub fn string_lists(&self, name: &str) -> R<Vec<Vec<Option<String>>>> {
        let c = self.column(name, &[2])?.clone();
        if !c.list {
            return Err(format!("{name} is not a list"));
        }
        self.cells(&c, |leaf, i| {
            let mut out = Vec::new();
            if let Some(tree) = leaf.child(i)? {
                tree.string_tree(&mut out)?;
            }
            Ok(out)
        })
    }

    fn floats(&self, name: &str) -> R<Vec<f64>> {
        let c = self.column(name, &[9, 10])?.clone();
        let double = c.kind == 10;
        self.cells(&c, move |leaf, i| {
            let d = &leaf.file[leaf.data..];
            Ok(if double {
                f64::from_le_bytes(d[i * 8..i * 8 + 8].try_into().unwrap())
            } else {
                f32::from_le_bytes(d[i * 4..i * 4 + 4].try_into().unwrap()) as f64
            })
        })
    }

    /// (seconds, nanoseconds)
    pub fn times(&self, name: &str) -> R<Vec<Option<(i64, i64)>>> {
        let c = self.column(name, &[8])?.clone();
        self.cells(&c, |leaf, i| {
            let (seconds, nanos) = (leaf.need(0)?, leaf.need(1)?);
            let s = seconds.int(i + 1);
            Ok((s != seconds.int(0)).then(|| (s, nanos.int(i))))
        })
    }

    pub fn links(&self, name: &str) -> R<Vec<Option<i64>>> {
        let c = self.column(name, &[12])?.clone();
        self.cells(&c, |leaf, i| {
            let v = leaf.int(i) - 1;
            Ok((v >= 0 && v & NULL_LINK_MASK == 0).then_some(v))
        })
    }

    /// A list column: link keys or integers per row.
    pub fn lists(&self, name: &str) -> R<Vec<Vec<i64>>> {
        let c = self.column(name, &[0, 12])?.clone();
        if !c.list {
            return Err(format!("{name} is not a list"));
        }
        self.cells(&c, |leaf, i| {
            let mut out = Vec::new();
            if let Some(tree) = leaf.child(i)? {
                tree.tree(&mut out)?;
            }
            Ok(out)
        })
    }

    pub fn uuids(&self, name: &str) -> R<Vec<Option<String>>> {
        const WIDTH: usize = 16;
        let c = self.column(name, &[17])?.clone();
        self.cells(&c, |leaf, i| {
            let (block, offset) = (i / 8, i % 8);
            let base = block * (WIDTH * 8 + 1);
            let d = leaf.bytes();
            if leaf.width == 0 || d[base] & (1 << offset) != 0 {
                return Ok(None);
            }
            let b = &d[base + 1 + offset * WIDTH..base + 1 + (offset + 1) * WIDTH];
            let hex = |x: &[u8]| x.iter().map(|v| format!("{v:02x}")).collect::<String>();
            Ok(Some(format!("{}-{}-{}-{}-{}", hex(&b[..4]), hex(&b[4..6]), hex(&b[6..8]), hex(&b[8..10]), hex(&b[10..]))))
        })
    }
}

pub struct Realm {
    map: Box<dyn AsRef<[u8]>>,
}

impl Realm {
    pub fn open(path: &Path) -> R<Realm> {
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // SAFETY: a private snapshot (dump's copy); nothing else writes it.
        Realm::of(Box::new(unsafe { Mmap::map(&file) }.map_err(|e| e.to_string())?))
    }

    /// A Realm file's bytes (the fuzz harness reads mutated copies from memory).
    pub fn of(map: Box<dyn AsRef<[u8]>>) -> R<Realm> {
        let bytes = (*map).as_ref();
        if bytes.len() < 24 || &bytes[16..20] != b"T-DB" {
            return Err("not a Realm file".to_string());
        }
        let select = (bytes[23] & 1) as usize;
        if bytes[20 + select] != FORMAT {
            return Err(format!("client.realm uses Realm file format {}, this version reads {FORMAT}: update ManiaScope", bytes[20 + select]));
        }
        Ok(Realm { map })
    }

    fn top(&self) -> R<Node<'_>> {
        let map = (*self.map).as_ref();
        let select = (map[23] & 1) as usize;
        let at = u64::from_le_bytes(map[select * 8..select * 8 + 8].try_into().unwrap());
        if at == u64::MAX {
            return Err("streaming-form Realm file".to_string());
        }
        Node::at(map, at)
    }

    pub fn table(&self, name: &str) -> R<Table<'_>> {
        let top = self.top()?;
        let (names, tables) = (top.need(0)?, top.need(1)?);
        let wanted = format!("class_{name}");
        for i in 0..names.size {
            if names.string(i)?.as_deref() == Some(wanted.as_str()) {
                return Table::open(tables.need(i)?);
            }
        }
        Err(format!("no table {name}"))
    }
}

/// A Timestamp as a JS Date's JSON: the same double arithmetic, because played times are part of score keys (integer
/// milliseconds moved 2 of 12k plays by 1 ms, which would have duplicated them).
fn iso((seconds, nanos): (i64, i64)) -> Value {
    Utc.timestamp_millis_opt((seconds as f64 * 1000. + nanos as f64 / 1e6) as i64).single().map_or(Value::Null, |t| json!(t.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string()))
}

/// The files of the set a chart belongs to: (name in the set, content hash).
pub fn set_files(path: &Path, sha: &str) -> R<Vec<(String, String)>> {
    let realm = Realm::open(path)?;
    let (beatmap, sets, usage, files) = (realm.table("Beatmap")?, realm.table("BeatmapSet")?, realm.table("RealmNamedFileUsage")?, realm.table("File")?);
    let (hashes, links) = (beatmap.strings("Hash")?, beatmap.links("BeatmapSet")?);
    let row = hashes.iter().position(|h| h.as_deref() == Some(sha)).ok_or("the chart isn't in the client's library")?;
    let set = links[row].and_then(|k| sets.row(k)).ok_or("the chart has no set")?;
    let (lists, names, file_links, file_hash) = (sets.lists("Files")?, usage.texts("Filename")?, usage.links("File")?, files.texts("Hash")?);
    let out = lists[set].iter().filter_map(|&k| usage.row(k)).filter_map(|u| {
        Some((names.get(u)?, file_links[u].and_then(|k| files.row(k)).and_then(|r| file_hash.get(r))?))
    }).collect();
    names.sound().and_then(|()| file_hash.sound()).map(|()| out)
}

/// Every chart's background image: chart hash → the image file's content hash.
pub fn backgrounds(path: &Path) -> R<HashMap<String, String>> {
    let realm = Realm::open(path)?;
    let (beatmap, sets, meta, usage, files) = (realm.table("Beatmap")?, realm.table("BeatmapSet")?, realm.table("BeatmapMetadata")?, realm.table("RealmNamedFileUsage")?, realm.table("File")?);
    let (hashes, b_set, b_meta, wanted) = (beatmap.strings("Hash")?, beatmap.links("BeatmapSet")?, beatmap.links("Metadata")?, meta.strings("BackgroundFile")?);
    let (lists, names, file_links, file_hash) = (sets.lists("Files")?, usage.texts("Filename")?, usage.links("File")?, files.texts("Hash")?);
    let out = (0..beatmap.len()).filter_map(|i| {
        let name = wanted[b_meta[i].and_then(|k| meta.row(k))?].as_deref()?.to_lowercase();
        let u = lists[b_set[i].and_then(|k| sets.row(k))?].iter().filter_map(|&k| usage.row(k)).find(|&u| names.get(u).is_some_and(|n| n.to_lowercase() == name))?;
        Some((hashes[i].clone()?, file_hash.get(file_links[u].and_then(|k| files.row(k))?)?))
    }).collect();
    names.sound().and_then(|()| file_hash.sound()).map(|()| out)
}

/// One difficulty of a set, any ruleset.
pub struct SetMap {
    pub hash: String,
    pub md5: Option<String>,
    pub mode: u8, // 0 osu!, 1 taiko, 2 catch, 3 mania, 255 another ruleset
    pub keys: f64,
    pub status: i64,
    pub played: bool, // scored or last-played in lazer
    pub name: String,
}

/// A beatmap set of the library, as the cleanup reads it.
pub struct Set {
    pub key: i64,
    pub online_id: Option<i64>,
    pub status: i64,
    pub title: String,
    pub files: Vec<(String, String)>, // (name in the set, content hash)
    pub maps: Vec<SetMap>,
}

/// lazer's BeatmapOnlineStatus: Graveyard, WIP and Pending are unranked; None is a map never looked up (unsubmitted when it
/// has no online id); LocallyModified, Ranked, Approved, Qualified and Loved are kept.
pub const UNRANKED: [i64; 3] = [-2, -1, 0];
pub const STATUS_NONE: i64 = -3;

/// Every set not already pending deletion, with its difficulties and files, and the MD5s of every map in a collection.
pub fn sets(path: &Path) -> R<(Vec<Set>, std::collections::HashSet<String>)> {
    let realm = Realm::open(path)?;
    let (rules, beatmap, sets, meta, score) = (realm.table("Ruleset")?, realm.table("Beatmap")?, realm.table("BeatmapSet")?, realm.table("BeatmapMetadata")?, realm.table("Score")?);
    let (usage, files, diff) = (realm.table("RealmNamedFileUsage")?, realm.table("File")?, realm.table("BeatmapDifficulty")?);
    let names = rules.strings("ShortName")?;
    let mode_of = |k: Option<i64>| k.and_then(|k| rules.row(k)).and_then(|r| ["osu", "taiko", "fruits", "mania"].iter().position(|n| names[r].as_deref() == Some(*n))).map_or(255, |m| m as u8);
    let mut scored = std::collections::HashSet::new();
    for ((link, gone), _) in score.links("BeatmapInfo")?.into_iter().zip(score.bools("DeletePending")?).zip(0..) {
        if let (Some(k), false) = (link, gone) {
            scored.insert(k);
        }
    }
    let (usage_name, usage_file, file_hash) = (usage.texts("Filename")?, usage.links("File")?, files.texts("Hash")?);
    let (s_gone, s_online, s_status, s_files) = (sets.bools("DeletePending")?, sets.ints("OnlineID")?, sets.ints("Status")?, sets.lists("Files")?);
    let mut out: Vec<Set> = (0..sets.len()).map(|i| Set {
        key: sets.keys[i], online_id: s_online[i].filter(|&o| o > 0), status: s_status[i].unwrap_or(STATUS_NONE), title: String::new(), maps: Vec::new(),
        files: s_files[i].iter().filter_map(|&k| usage.row(k)).filter_map(|u| Some((usage_name.get(u)?, file_hash.get(usage_file[u].and_then(|k| files.row(k))?)?))).collect(),
    }).collect();
    usage_name.sound().and_then(|()| file_hash.sound())?;
    let (b_set, b_rule, b_hash, b_md5, b_status, b_last) = (beatmap.links("BeatmapSet")?, beatmap.links("Ruleset")?, beatmap.strings("Hash")?, beatmap.strings("MD5Hash")?, beatmap.ints("Status")?, beatmap.times("LastPlayed")?);
    let (b_name, b_meta, b_diff) = (beatmap.strings("DifficultyName")?, beatmap.links("Metadata")?, beatmap.links("Difficulty")?);
    let (m_title, m_artist, d_cs) = (meta.strings("Title")?, meta.strings("Artist")?, diff.floats("CircleSize")?);
    for i in 0..beatmap.len() {
        let Some(set) = b_set[i].and_then(|k| sets.row(k)) else { continue };
        let m = b_meta[i].and_then(|k| meta.row(k));
        if out[set].title.is_empty() {
            if let Some(m) = m {
                out[set].title = format!("{} - {}", m_artist[m].as_deref().unwrap_or(""), m_title[m].as_deref().unwrap_or(""));
            }
        }
        out[set].maps.push(SetMap {
            hash: b_hash[i].clone().unwrap_or_default(), md5: b_md5[i].clone(), mode: mode_of(b_rule[i]), keys: b_diff[i].and_then(|k| diff.row(k)).map_or(0., |d| d_cs[d]),
            status: b_status[i].unwrap_or(STATUS_NONE), played: b_last[i].is_some() || scored.contains(&beatmap.keys[i]), name: b_name[i].clone().unwrap_or_default(),
        });
    }
    let collected = match realm.table("BeatmapCollection") {
        Ok(c) => c.string_lists("BeatmapMD5Hashes")?.into_iter().flatten().flatten().collect(),
        Err(_) => Default::default(),
    };
    Ok((out.into_iter().zip(s_gone).filter(|(_, gone)| !gone).map(|x| x.0).collect(), collected))
}

/// lazer_scores.js over a snapshot: one object per mania score; `maps` gets one {"map": …} per installed mania difficulty (a
/// library's at once were ~300 MB) and what it was given counts only once this returns Ok. `recent`: only scores from this JS
/// timestamp on, as (seconds, nanoseconds).
pub fn dump(path: &Path, maps: Option<&mut dyn FnMut(Value)>, recent: Option<(i64, i64)>) -> R<Vec<Value>> {
    dump_realm(&Realm::open(path)?, maps, recent)
}

pub fn dump_realm(realm: &Realm, maps: Option<&mut dyn FnMut(Value)>, recent: Option<(i64, i64)>) -> R<Vec<Value>> {
    let rules = realm.table("Ruleset")?;
    let names = rules.strings("ShortName")?;
    let mania = names.iter().position(|n| n.as_deref() == Some("mania")).map(|i| rules.keys[i]);
    let score = realm.table("Score")?;
    let beatmap = realm.table("Beatmap")?;
    let users = realm.table("RealmUser")?;
    let usage = realm.table("RealmNamedFileUsage")?;
    let files = realm.table("File")?;
    let (user_name, user_id) = (users.strings("Username")?, users.ints("OnlineID")?);
    let (usage_name, usage_file) = (usage.texts("Filename")?, usage.links("File")?);
    let file_hash = files.texts("Hash")?;
    let hash_of = |key: Option<i64>| key.and_then(|k| files.row(k)).and_then(|r| file_hash.get(r));
    let (b_online, b_md5, b_status) = (beatmap.ints("OnlineID")?, beatmap.texts("MD5Hash")?, beatmap.ints("Status")?);
    let mut out = Vec::new();
    let Some(mania) = mania else { return Ok(out) };
    let (s_rule, s_deleted, s_id, s_hash, s_acc) = (score.links("Ruleset")?, score.bools("DeletePending")?, score.uuids("ID")?, score.strings("BeatmapHash")?, score.floats("Accuracy")?);
    let (s_total, s_combo, s_rank, s_date) = (score.ints("TotalScore")?, score.ints("MaxCombo")?, score.ints("Rank")?, score.times("Date")?);
    let (s_mods, s_stats, s_user, s_online) = (score.strings("Mods")?, score.strings("Statistics")?, score.links("User")?, score.ints("OnlineID")?);
    let (s_legacy_id, s_legacy, s_client, s_max) = (score.ints("LegacyOnlineID")?, score.bools("IsLegacyScore")?, score.strings("ClientVersion")?, score.strings("MaximumStatistics")?);
    let (s_files, s_pauses, s_map) = (score.lists("Files")?, score.lists("Pauses")?, score.links("BeatmapInfo")?);
    for i in 0..score.len() {
        if s_rule[i] != Some(mania) || s_deleted[i] || recent.is_some_and(|cut| s_date[i].is_some_and(|d| d < cut)) {
            continue;
        }
        let b = s_map[i].and_then(|k| beatmap.row(k));
        let user = s_user[i].and_then(|k| users.row(k));
        let replay = s_files[i].iter().filter_map(|&k| usage.row(k)).find(|&u| usage_name.get(u).as_deref() == Some("replay.osr")).and_then(|u| hash_of(usage_file[u]));
        out.push(json!({
            "id": s_id[i], "hash": s_hash[i], "acc": s_acc[i], "total": s_total[i], "combo": s_combo[i], "rank": s_rank[i], "date": s_date[i].map_or(Value::Null, iso),
            "mods": s_mods[i], "stats": s_stats[i], "user": user.and_then(|u| user_name[u].clone()), "user_id": user.and_then(|u| user_id[u]), "online_id": s_online[i],
            "legacy_online_id": s_legacy_id[i], "legacy": s_legacy[i], "client": s_client[i], "max_stats": s_max[i], "replay_sha256": replay, "pauses": s_pauses[i],
            "beatmap_id": b.and_then(|b| b_online[b]), "md5": b.and_then(|b| b_md5.get(b)), "status": b.and_then(|b| b_status[b]),
        }));
    }
    let Some(each) = maps else {
        return [&usage_name, &file_hash, &b_md5].iter().try_for_each(|t| t.sound()).map(|()| out);
    };
    let sets = realm.table("BeatmapSet")?;
    let meta = realm.table("BeatmapMetadata")?;
    let diff = realm.table("BeatmapDifficulty")?;
    let (set_deleted, set_online, set_files) = (sets.bools("DeletePending")?, sets.ints("OnlineID")?, sets.lists("Files")?);
    let (m_title, m_artist, m_audio, m_author) = (meta.texts("Title")?, meta.texts("Artist")?, meta.texts("AudioFile")?, meta.links("Author")?);
    let (d_cs, d_od) = (diff.floats("CircleSize")?, diff.floats("OverallDifficulty")?);
    let (b_rule, b_hidden, b_set, b_meta, b_diff) = (beatmap.links("Ruleset")?, beatmap.bools("Hidden")?, beatmap.links("BeatmapSet")?, beatmap.links("Metadata")?, beatmap.links("Difficulty")?);
    let (b_hash, b_online_md5, b_length, b_name, b_last) = (beatmap.texts("Hash")?, beatmap.texts("OnlineMD5Hash")?, beatmap.floats("Length")?, beatmap.texts("DifficultyName")?, beatmap.times("LastPlayed")?);
    for i in 0..beatmap.len() {
        let set = b_set[i].and_then(|k| sets.row(k));
        if b_rule[i] != Some(mania) || b_hidden[i] || set.is_none_or(|s| set_deleted[s]) {
            continue;
        }
        let set = set.unwrap();
        let m = b_meta[i].and_then(|k| meta.row(k));
        let d = b_diff[i].and_then(|k| diff.row(k));
        let wanted = m.and_then(|m| m_audio.get(m)).filter(|a| !a.is_empty());
        let audio = wanted.as_ref().and_then(|name| {
            let name = name.to_lowercase();
            set_files[set].iter().filter_map(|&k| usage.row(k)).find(|&u| usage_name.get(u).unwrap_or_default().to_lowercase() == name).and_then(|u| hash_of(usage_file[u]))
        });
        let author = m.and_then(|m| m_author[m]).and_then(|k| users.row(k));
        each(json!({
            "map": b_hash.get(i), "beatmap_id": b_online[i], "set_id": set_online[set], "md5": b_md5.get(i), "online_md5": b_online_md5.get(i), "audio_sha": audio,
            "audio_required": wanted.is_some(), "creator": author.and_then(|a| user_name[a].clone()), "status": b_status[i], "keys": d.map(|d| d_cs[d]), "od": d.map(|d| d_od[d]),
            "length": b_length[i], "title": m.and_then(|m| m_title.get(m)), "artist": m.and_then(|m| m_artist.get(m)), "version": b_name.get(i), "last_played": b_last[i].map_or(Value::Null, iso),
        }));
    }
    [&usage_name, &file_hash, &b_md5, &b_hash, &b_online_md5, &b_name, &m_title, &m_artist, &m_audio].iter().try_for_each(|t| t.sound())?;
    Ok(out)
}

/// Writing: Realm's own copy-on-write commit, for one change, `DeletePending` on whole beatmap sets (lazer removes such
/// sets and then their unused files on its next start, scores kept unlinked: `RealmAccess.cleanupPendingDeletions`). Every node on
/// the path from the top down to the changed bool leaf is written anew past the file's end, then the header's other top
/// slot is pointed at the new top and selected, so a reader sees the old file or the new one, never half of either.
/// The replaced nodes are left unused (lazer's next compaction reclaims them); version and history stay as they were.
struct Writer {
    base: u64,     // the file's length: new nodes go from here
    out: Vec<u8>,  // the new nodes
}

impl Writer {
    /// An integer array of `values` with `template`'s flags (inner, refs, context), at the narrowest width ≥ its own that
    /// holds them all: sub-byte widths are unsigned, the rest signed (`Node::int`).
    fn ints(&mut self, template: &Node<'_>, values: &[i64]) -> R<u64> {
        if (template.flags >> 3) & 3 != 0 {
            return Err("not an integer array".to_string());
        }
        let fits = |w: usize, v: i64| match w {
            0 => v == 0,
            1 | 2 | 4 => v >= 0 && v < 1 << w,
            64 => true,
            _ => v >= -(1i64 << (w - 1)) && v < 1i64 << (w - 1),
        };
        let width = [0usize, 1, 2, 4, 8, 16, 32, 64].into_iter().find(|&w| w >= template.width && values.iter().all(|&v| fits(w, v))).unwrap_or(64);
        let mut data = vec![0u8; (values.len() * width).div_ceil(8)];
        for (i, &v) in values.iter().enumerate() {
            match width {
                0 => {}
                1 | 2 | 4 => data[i * width / 8] |= (v as u8) << (i * width % 8),
                _ => data[i * width / 8..(i + 1) * width / 8].copy_from_slice(&v.to_le_bytes()[..width / 8]),
            }
        }
        let code = (width.max(1) as u32).trailing_zeros() as u8 + u8::from(width > 0); // 0 → 0, 1 → 1, 2 → 2, 4 → 3 … 64 → 7
        Ok(self.node(template.flags & !7 | code, values.len(), &data))
    }

    fn node(&mut self, flags: u8, size: usize, data: &[u8]) -> u64 {
        let at = self.base + self.out.len() as u64;
        self.out.extend_from_slice(b"AAAA");
        self.out.extend_from_slice(&[flags, (size >> 16) as u8, (size >> 8) as u8, size as u8]);
        self.out.extend_from_slice(data);
        self.out.resize(self.out.len().next_multiple_of(8), 0);
        at
    }

    /// `node` with element `i` set to `v`, written anew.
    fn with(&mut self, node: &Node<'_>, i: usize, v: i64) -> R<u64> {
        let mut values: Vec<i64> = (0..node.size).map(|j| node.int(j)).collect();
        *values.get_mut(i).ok_or("element out of range")? = v;
        self.ints(node, &values)
    }

    /// The cluster subtree `node` (keys from `offset`) with `keys` set in bool column `col`; None when none of them is in it.
    fn set_bools(&mut self, node: Node<'_>, offset: i64, col: usize, keys: &[i64], done: &mut usize) -> R<Option<u64>> {
        if node.inner() {
            let index = node.child(0)?;
            let shift = (node.int(1) >> 1) as u32 * SHIFT;
            let starts: Vec<i64> = (INNER_FIRST..node.size).map(|c| offset + index.map_or(((c - INNER_FIRST) as i64) << shift, |k| k.unsigned(c - INNER_FIRST))).collect();
            let mut values: Vec<i64> = (0..node.size).map(|j| node.int(j)).collect();
            let mut changed = false;
            for (n, &start) in starts.iter().enumerate() {
                let end = starts.get(n + 1).copied().unwrap_or(i64::MAX);
                let mine: Vec<i64> = keys.iter().copied().filter(|&k| k >= start && k < end).collect();
                if !mine.is_empty() {
                    if let Some(r) = self.set_bools(node.need(INNER_FIRST + n)?, start, col, &mine, done)? {
                        values[INNER_FIRST + n] = r as i64;
                        changed = true;
                    }
                }
            }
            return if changed { self.ints(&node, &values).map(Some) } else { Ok(None) };
        }
        let first = node.int(0);
        let index = if first & 1 == 1 { None } else { Some(node.need(0)?) };
        let rows = index.map_or((first >> 1) as usize, |k| k.size);
        let leaf = node.need(col + FIRST_COL)?;
        let mut flags: Vec<i64> = (0..rows).map(|i| leaf.int(i)).collect();
        let mut changed = false;
        for i in 0..rows {
            if keys.contains(&(offset + index.map_or(i as i64, |k| k.unsigned(i)))) && flags[i] == 0 {
                flags[i] = 1;
                changed = true;
                *done += 1;
            }
        }
        if !changed {
            return Ok(None);
        }
        let new_leaf = self.ints(&leaf, &flags)?;
        self.with(&node, col + FIRST_COL, new_leaf as i64).map(Some)
    }
}

/// Marks the beatmap sets holding any of these beatmap hashes (`Beatmap.Hash`, the .osu's sha256) as `DeletePending`, in
/// the live client.realm at `path`; the number of sets newly marked. lazer must be closed: its lock file is held for the
/// whole write, and a held lock fails it.
pub fn mark_sets_deleted(path: &Path, hashes: &std::collections::HashSet<String>) -> R<usize> {
    use std::io::{Seek, SeekFrom, Write};
    let lock = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path.with_extension("realm.lock")).map_err(|e| e.to_string())?;
    lock.try_lock().map_err(|_| "osu! is running: close it first".to_string())?;
    let mut file = std::fs::OpenOptions::new().read(true).write(true).open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let realm = Realm::open(path)?;
    let map = (*realm.map).as_ref();
    let beatmap = realm.table("Beatmap")?;
    let (hash, set_of) = (beatmap.strings("Hash")?, beatmap.links("BeatmapSet")?);
    let mut keys: Vec<i64> = hash.iter().zip(&set_of).filter(|(h, _)| h.as_ref().is_some_and(|h| hashes.contains(h))).filter_map(|x| *x.1).collect();
    keys.sort_unstable();
    keys.dedup();
    if keys.is_empty() {
        return Ok(0);
    }
    let top = realm.top()?;
    let (names, tables) = (top.need(0)?, top.need(1)?);
    let t = (0..names.size).find(|&i| names.string(i).ok().flatten().as_deref() == Some("class_BeatmapSet")).ok_or("no table BeatmapSet")?;
    let table_top = tables.need(t)?;
    let col = Table::open(table_top)?.column("DeletePending", &[1])?.clone();
    if col.nullable {
        return Err("nullable DeletePending".to_string());
    }
    let base = map.len() as u64;
    let mut w = Writer { base, out: Vec::new() };
    let mut done = 0;
    let Some(root) = w.set_bools(table_top.need(2)?, 0, col.index, &keys, &mut done)? else { return Ok(0) };
    let table_top = w.with(&table_top, 2, root as i64)?;
    let tables = w.with(&tables, t, table_top as i64)?;
    // the top is the last node: its logical file size covers it, rounded up the way lazer's file grows
    let top_bytes = 8 + top.size as u64 * 8; // at most 64 bits an element
    let end = (base + w.out.len() as u64 + top_bytes).next_multiple_of(1 << 16);
    let mut values: Vec<i64> = (0..top.size).map(|j| top.int(j)).collect();
    values[1] = tables as i64;
    values[2] = (end as i64) << 1 | 1;
    let new_top = w.ints(&top, &values)?;
    if base + w.out.len() as u64 > end {
        return Err("the new top outgrew its room".to_string());
    }
    let select = (map[23] & 1) as usize;
    let other = 1 - select;
    let flags = map[23];
    drop(realm);
    let io = |e: std::io::Error| e.to_string();
    file.set_len(end).map_err(io)?;
    file.seek(SeekFrom::Start(base)).map_err(io)?;
    file.write_all(&w.out).map_err(io)?;
    file.sync_all().map_err(io)?;
    file.seek(SeekFrom::Start(other as u64 * 8)).map_err(io)?;
    file.write_all(&new_top.to_le_bytes()).map_err(io)?;
    file.seek(SeekFrom::Start(20 + other as u64)).map_err(io)?;
    file.write_all(&[FORMAT]).map_err(io)?;
    file.sync_all().map_err(io)?;
    file.seek(SeekFrom::Start(23)).map_err(io)?;
    file.write_all(&[flags & !1 | other as u8]).map_err(io)?;
    file.sync_all().map_err(io)?;
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every width the writer picks reads back the same through the reader, flags kept.
    #[test]
    fn written_arrays_read_back() {
        let cases: [&[i64]; 6] = [&[0, 0, 0], &[1, 0, 1, 1, 0, 0, 0, 1, 1], &[3, 2, 1], &[15, 0, 7], &[-5, 100, 0], &[1 << 40, -(1 << 33), 7]];
        let file = [b"AAAA".as_slice(), &[0x40, 0, 0, 0]].concat(); // an empty refs array: the template
        let template = Node::at(&file, 0).unwrap();
        for values in cases {
            let mut w = Writer { base: 0, out: Vec::new() };
            let at = w.ints(&template, values).unwrap();
            let node = Node::at(&w.out, at).unwrap();
            assert_eq!((0..node.size).map(|i| node.int(i)).collect::<Vec<_>>(), values);
            assert!(node.has_refs() && w.out.len() % 8 == 0);
        }
        let mut w = Writer { base: 0, out: Vec::new() };
        let at = w.ints(&template, &[0, 0]).unwrap();
        let zeros = w.out.clone();
        let narrow = Node::at(&zeros, at).unwrap();
        let again = w.with(&narrow, 1, 1).unwrap();
        assert_eq!((narrow.width, Node::at(&w.out, again).unwrap().int(1)), (0, 1), "a bool leaf of zeros widens to hold a 1");
    }
}
