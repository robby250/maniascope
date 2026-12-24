//! The charts' analyses: a file of their own beside the database (`rec.db-feats`, attached as `f`), since they can always be made
//! again and the plays cannot. No transaction writes both files: SQLite commits them one after the other, so whatever a
//! row of rec.db points at is committed here first.
//!
//! `feats(id, key "sha@rate|calc", data)`: the analysis (`codec`, deflated). A stored row never changes in place: a new value is
//! a new id, which is how the list builder finds what is new. `hot(id, key, data)`: what lists and fits read of it, made by the
//! reader (`ms_model`), never the truth: dropped with its row, made again when missing or of another layout.
//! `curves(key "sha@rate|net|…", data)`: how much of a chart-rate the per-note forecast expects lost at each ability (`ms_rec::pernote`).
//! A database from before the move has its analyses in `main.feats` (`move_feats`): an unqualified `feats` is that table while it
//! exists, else this file's.
use crate::codec;
use crate::store::{kv_get, kv_set, Db, Result};
use ms_calc::val::Val;
use rusqlite::{params, types::ValueRef, ErrorCode, OptionalExtension};
use serde_json::json;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS f.feats(id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT UNIQUE NOT NULL, data BLOB);
CREATE TABLE IF NOT EXISTS f.hot(id INTEGER PRIMARY KEY, key TEXT, data BLOB);
CREATE TABLE IF NOT EXISTS f.curves(key TEXT PRIMARY KEY, data BLOB);
CREATE TABLE IF NOT EXISTS f.meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TRIGGER IF NOT EXISTS f.replaced BEFORE INSERT ON feats BEGIN DELETE FROM hot WHERE id=(SELECT id FROM feats WHERE key=NEW.key); END;
CREATE TRIGGER IF NOT EXISTS f.gone AFTER DELETE ON feats BEGIN DELETE FROM hot WHERE id=OLD.id; END;
CREATE TRIGGER IF NOT EXISTS f.fixed BEFORE UPDATE ON feats BEGIN SELECT RAISE(ABORT, 'a stored analysis never changes in place'); END;
";
/// Free disk the move leaves: plays need room to be written.
const RESERVE: u64 = 1 << 30;
const PAGE: usize = 2000;

/// The calibration tools stop when a database's analyses are missing; the app makes them again.
pub static STRICT: AtomicBool = AtomicBool::new(false);

fn fail(text: impl Into<String>) -> rusqlite::Error {
    rusqlite::Error::InvalidParameterName(text.into())
}

/// The side file of an open database: from its own path, so a link and its target share one. None: in memory.
pub fn file(db: &Db) -> Option<String> {
    db.path().filter(|p| !p.is_empty()).map(|p| format!("{p}-feats"))
}

fn open(db: &Db, name: &str) -> Result<()> {
    db.execute("ATTACH ? AS f", [name])?;
    if db.query_row("SELECT COUNT(*) FROM f.sqlite_master", [], |r| r.get::<_, i64>(0))? == 0 {
        // a 2.7 KB row wastes a third of a 4 KB page; empty pages go back in steps (`sweep`). Both are fixed once the file is WAL
        db.execute_batch("PRAGMA f.page_size=16384; PRAGMA f.auto_vacuum=INCREMENTAL")?;
    }
    db.query_row("PRAGMA f.journal_mode=WAL", [], |_| Ok(()))?;
    db.execute_batch(SCHEMA)
}

fn corrupt(e: &rusqlite::Error) -> bool {
    matches!(e.sqlite_error_code(), Some(ErrorCode::NotADatabase | ErrorCode::DatabaseCorrupt))
}

fn delete(path: &str) {
    for end in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(format!("{path}{end}"));
    }
}

/// A read or write failed on damage while the plays are whole: the side file is made anew by the next start's first connection
/// (this run's others hold it open).
pub fn damaged(db: &Db, e: &rusqlite::Error) {
    if corrupt(e) && db.query_row("PRAGMA main.quick_check(1)", [], |r| r.get::<_, String>(0)).is_ok_and(|x| x == "ok") {
        eprintln!("chart analyses damaged ({e}): made again from the next start");
        let _ = kv_set(db, "feats_damaged", &json!(true));
    }
}

/// The side files this process has opened.
static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Attaches the side file (made when missing) and checks that it is this database's. A damaged one is deleted: the plays never wait for it.
pub(crate) fn attach(db: &Db) -> Result<()> {
    let path = file(db);
    if let Some(path) = &path {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(path) {
            if kv_get(db, "feats_damaged").is_some() {
                delete(path);
                db.execute("DELETE FROM kv WHERE k='feats_damaged'", [])?;
            }
            seen.push(path.clone());
        }
    }
    match open(db, path.as_deref().unwrap_or(":memory:")).and_then(|()| pair(db)) {
        Err(e) if path.is_some() && corrupt(&e) => {
            let path = path.unwrap();
            eprintln!("{path} damaged ({e}): the charts are analysed again");
            let _ = db.execute_batch("DETACH f");
            delete(&path);
            open(db, &path)?;
            pair(db)?;
        }
        r => r?,
    }
    if unmoved(db)? && kv_get(db, "feats_moved").is_some() {
        // an older version ran since the move and analysed into its own table: what it added is analysed again
        let tx = db.unchecked_transaction()?;
        if unmoved(db)? {
            set_aside(&tx)?;
        }
        tx.commit()?;
    }
    Ok(())
}

/// A read-only connection to the database at `path` and its analyses.
pub fn reader(path: &Path) -> Result<Db> {
    let db = Db::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    db.busy_timeout(std::time::Duration::from_secs(30))?;
    if !unmoved(&db)? {
        let side = file(&db).filter(|p| Path::new(p).is_file()).ok_or_else(|| fail(format!("{}: its chart analyses (-feats) are not beside it", path.display())))?;
        db.execute("ATTACH ? AS f", [side])?;
        if theirs(&db)? != mine(&db)? {
            return Err(fail(format!("{}: the -feats file beside it is another database's", path.display())));
        }
    }
    Ok(db)
}

fn mine(db: &Db) -> Result<Option<String>> {
    Ok(kv_get(db, "feats_file").and_then(|v| v.as_str().map(String::from)))
}

fn theirs(db: &Db) -> Result<Option<String>> {
    db.query_row("SELECT v FROM f.meta WHERE k='file'", [], |r| r.get(0)).optional()
}

/// The same random name in both files: another database's analyses (a copy put beside an old side file) are never read.
fn pair(db: &Db) -> Result<()> {
    let (a, b) = (mine(db)?, theirs(db)?);
    if a.is_some() && a == b {
        return Ok(());
    }
    let tx = db.unchecked_transaction()?;
    let (a, b) = (mine(db)?, theirs(db)?);
    if a.is_none() || a != b {
        let name = match &a {
            Some(a) => a.clone(),
            None => db.query_row("SELECT lower(hex(randomblob(8)))", [], |r| r.get(0))?,
        };
        if a.is_some() && kv_get(db, "feats_moved").is_some() {
            let what = format!("{}: this database's chart analyses are not there", file(db).unwrap_or_default());
            if STRICT.load(Ordering::Relaxed) {
                return Err(fail(what));
            }
            eprintln!("{what}: analysed again");
        }
        if b.is_some() {
            tx.execute_batch("DELETE FROM f.feats; DELETE FROM f.hot; DELETE FROM f.meta;")?;
        }
        tx.execute("INSERT OR REPLACE INTO f.meta VALUES ('file', ?)", [name])?;
    }
    tx.commit()?;
    if a.is_none() {
        let tx = db.unchecked_transaction()?;
        if mine(db)?.is_none() {
            kv_set(&tx, "feats_file", &json!(theirs(db)?))?;
            if !unmoved(db)? {
                kv_set(&tx, "feats_moved", &json!(true))?; // a new database: nothing to move
            }
        }
        tx.commit()?;
    }
    Ok(())
}

/// A table of the main file.
fn has(db: &Db, table: &str) -> Result<bool> {
    db.prepare_cached("SELECT 1 FROM main.sqlite_master WHERE type='table' AND name=?")?.exists([table])
}

/// The analyses are still in the database's own old table.
pub fn unmoved(db: &Db) -> Result<bool> {
    has(db, "feats")
}

/// How this database stores an analysis: older versions read its old table, so that one keeps the plain form.
pub fn cells(db: &Db) -> Result<fn(&Val) -> Vec<u8>> {
    Ok(if unmoved(db)? { codec::encode } else { |v| codec::deflated(&codec::encode(v)) })
}

/// Stores a cell made by `cells`.
pub fn put_cell(db: &Db, key: &str, cell: &[u8]) -> Result<()> {
    db.prepare_cached("INSERT OR REPLACE INTO feats(key,data) VALUES (?,?)")?.execute(params![key, cell]).map(|_| ())
}

pub fn put(db: &Db, key: &str, f: &Val) -> Result<()> {
    put_cell(db, key, &cells(db)?(f))
}

pub fn blob(v: ValueRef<'_>) -> Vec<u8> {
    match v {
        ValueRef::Blob(b) | ValueRef::Text(b) => b.to_vec(),
        _ => Vec::new(),
    }
}

/// Bytes free on `path`'s disk; None: not known.
fn free_space(path: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        let p = std::ffi::CString::new(path.as_os_str().to_str()?).ok()?;
        let mut s = std::mem::MaybeUninit::<libc::statvfs>::uninit();
        // Safety: a valid C string and room for the answer, read only on success.
        (unsafe { libc::statvfs(p.as_ptr(), s.as_mut_ptr()) } == 0).then(|| unsafe { s.assume_init() }).map(|s| s.f_bavail as u64 * s.f_frsize as u64)
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut free = 0u64;
        // Safety: a null-terminated path and room for the answer.
        (unsafe { windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) } != 0).then_some(free)
    }
}

/// The old table's analyses to the side file, once, on a background thread. Every cell is read back and compared. Until the last
/// step, one transaction on the database that sets the old table aside, that table is whole and in use: after a stop the next
/// call goes on (`resumed`). What others write meanwhile has a newer rowid and is copied by the next round. `pack`: a cell's
/// packed form; `pause` is called before every part. `told`: (rows moved, all rows). false: nothing to move, or no room.
pub fn move_feats(db: &Db, pack: &(dyn Fn(&str, &[u8]) -> Option<Vec<u8>> + Sync), pause: &dyn Fn(), told: &dyn Fn(usize, usize)) -> Result<bool> {
    if !unmoved(db)? {
        return Ok(false);
    }
    if let Some(path) = db.path().filter(|p| !p.is_empty()).map(Path::new) {
        let need = std::fs::metadata(path).map_or(0, |m| m.len()) / 2 + RESERVE;
        if let Some(free) = path.parent().and_then(free_space).filter(|&f| f < need) {
            eprintln!("chart analyses stay in the database: {} MB free, {} needed to move them", free >> 20, need >> 20);
            return Ok(false);
        }
    }
    let (mut at, mut done) = resumed(db)?;
    let all: usize = db.query_row("SELECT COUNT(*) FROM main.feats", [], |r| r.get(0))?;
    let mut damaged = std::collections::HashSet::new();
    loop {
        let mut last = Vec::new();
        loop {
            pause();
            let rows: Vec<(i64, String, Vec<u8>)> = db.prepare_cached("SELECT rowid,key,data FROM main.feats WHERE rowid>? ORDER BY rowid LIMIT ?")?
                .query_map(params![at, PAGE as i64], |r| Ok((r.get(0)?, r.get(1)?, blob(r.get_ref(2)?))))?.collect::<Result<_>>()?;
            let Some(end) = rows.last() else { break };
            (at, last) = (end.0, end.2.clone());
            let cells = ms_calc::background::background_map(&rows, crate::store::carry_threads(), |(_, key, data)| {
                let plain = if codec::is_plain(data) { data.clone() } else { codec::encode(&codec::load(data).map_err(|e| format!("{key}: {e}"))?) };
                let cell = codec::deflated(&plain);
                if codec::plain(&cell)?.as_ref() != plain.as_slice() {
                    return Err(format!("{key}: not the same when read back"));
                }
                Ok((cell, pack(key, &plain)))
            });
            let tx = db.unchecked_transaction()?;
            for ((_, key, _), cell) in rows.iter().zip(cells) {
                match cell {
                    Ok((cell, hot)) => {
                        put_moved(&tx, key, &cell, hot)?;
                        damaged.remove(key);
                    }
                    Err(e) => {
                        eprintln!("a damaged analysis is left out, made again: {e}");
                        damaged.insert(key.clone());
                    }
                }
            }
            tx.execute("INSERT OR REPLACE INTO f.meta VALUES ('moved_to', ?)", [format!("{at} {}", rows.last().map_or("", |r| &r.1))])?;
            tx.commit()?;
            done += rows.len();
            told(done.min(all), all);
        }
        let tx = db.unchecked_transaction()?;
        // the newest row alone can be replaced under its own rowid
        let newest: Option<(i64, Vec<u8>)> = tx.query_row("SELECT rowid,data FROM main.feats ORDER BY rowid DESC LIMIT 1", [], |r| Ok((r.get(0)?, blob(r.get_ref(1)?)))).optional()?;
        if newest.is_some_and(|n| n.0 != at || (!last.is_empty() && n.1 != last)) {
            at = at.min(tx.query_row("SELECT MAX(rowid) FROM main.feats", [], |r| r.get(0))?) - 1;
            continue;
        }
        let count = |t: &str| tx.query_row(&format!("SELECT COUNT(*) FROM {t}.feats"), [], |r| r.get::<_, usize>(0));
        let (theirs, ours) = (count("main")?, count("f")? + damaged.len());
        if theirs != ours {
            drop(tx);
            db.execute("DELETE FROM f.meta WHERE k='moved_to'", [])?;
            return Err(fail(format!("{ours} of {theirs} chart analyses copied: the move is tried again at the next start")));
        }
        set_aside(&tx)?;
        kv_set(&tx, "feats_moved", &json!(true))?;
        tx.commit()?;
        return Ok(true);
    }
}

/// Where a stopped move goes on: after this row of the old table, this many copied. From the start when the row it stopped at is
/// not where it was (replaced, or the table numbered anew).
fn resumed(db: &Db) -> Result<(i64, usize)> {
    let to: Option<String> = db.query_row("SELECT v FROM f.meta WHERE k='moved_to'", [], |r| r.get(0)).optional()?;
    if let Some((row, key)) = to.as_deref().and_then(|t| t.split_once(' ')).and_then(|(r, k)| Some((r.parse::<i64>().ok()?, k))) {
        if db.query_row("SELECT key FROM main.feats WHERE rowid=?", [row], |r| r.get::<_, String>(0)).optional()?.as_deref() == Some(key) {
            db.execute("DELETE FROM f.feats WHERE key NOT IN (SELECT key FROM main.feats)", [])?;
            // that row again: the newest one can be replaced under its own number
            return Ok((row - 1, db.query_row("SELECT COUNT(*) FROM f.feats", [], |r| r.get(0))?));
        }
    }
    db.execute_batch("DELETE FROM f.feats; DELETE FROM f.hot; DELETE FROM f.meta WHERE k='moved_to';")?;
    Ok((0, 0))
}

fn put_moved(tx: &Db, key: &str, cell: &[u8], hot: Option<Vec<u8>>) -> Result<()> {
    tx.prepare_cached("INSERT OR REPLACE INTO f.feats(key,data) VALUES (?,?)")?.execute(params![key, cell])?;
    if let Some(hot) = hot {
        tx.prepare_cached("INSERT OR REPLACE INTO f.hot(id,key,data) VALUES (last_insert_rowid(),?,?)")?.execute(params![key, hot])?;
    }
    Ok(())
}

/// Dropping 1.4 GB holds the write lock for seconds: `sweep` empties the table in small steps.
fn set_aside(tx: &Db) -> Result<()> {
    tx.execute_batch(if has(tx, "feats_done")? { "DROP TABLE main.feats" } else { "ALTER TABLE main.feats RENAME TO feats_done" })
}

/// What the move and older calculators left, in small steps on a background thread: the table set aside, then the files' empty
/// pages. `wait`: a game is up. Main is small once the analyses are out (170 MB) and compacted whole; theirs shrinks in steps, since
/// whoever writes a play waits for both files. A step that finds the file busy is left to the next start.
pub fn sweep(db: &Db, wait: &dyn Fn() -> bool) -> Result<()> {
    while has(db, "feats_done")? {
        let n = db.execute("DELETE FROM main.feats_done WHERE rowid IN (SELECT rowid FROM main.feats_done LIMIT ?)", [PAGE as i64 / 4])?;
        if n == 0 {
            db.execute_batch("DROP TABLE main.feats_done")?;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let pause = || while wait() {
        std::thread::sleep(std::time::Duration::from_secs(5));
    };
    pause();
    compact(db, "main")?;
    let empty = || db.query_row("PRAGMA f.freelist_count", [], |r| r.get::<_, i64>(0));
    let (mut left, all) = (empty()?, db.query_row("PRAGMA f.page_count", [], |r| r.get::<_, i64>(0))?);
    while left * 10 > all {
        pause();
        // a row a page: only stepping through them frees them all
        let mut q = db.prepare("PRAGMA f.incremental_vacuum(256)")?;
        let mut rows = q.query([])?;
        while rows.next()?.is_some() {}
        let now = empty()?;
        if now >= left {
            break;
        }
        left = now;
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    Ok(())
}

/// Gives a file's empty pages back to the disk once they are over a quarter of it.
pub fn compact(db: &Db, schema: &str) -> Result<()> {
    let count = |what: &str| db.query_row(&format!("PRAGMA {schema}.{what}"), [], |r| r.get::<_, i64>(0));
    if count("freelist_count")? * 4 > count("page_count")? {
        db.execute_batch(&format!("VACUUM {schema}"))?;
        // the whole file went through the log
        let busy: i64 = db.query_row(&format!("PRAGMA {schema}.wal_checkpoint(TRUNCATE)"), [], |r| r.get(0))?;
        if busy != 0 {
            eprintln!("{schema} log not emptied yet: another reader holds it");
        }
    }
    Ok(())
}

/// Where the analyses are: "main" for a database from before the move.
pub fn schema(db: &Db) -> Result<&'static str> {
    Ok(if unmoved(db)? { "main" } else { "f" })
}

/// A single-file copy of the database at `from` (never written), its analyses in its own table: what the calibration tools and
/// their scripts pass around.
pub fn copy(from: &Path, to: &Path) -> Result<()> {
    let src = reader(from)?;
    src.execute("VACUUM main INTO ?", [to.to_string_lossy()])?;
    if unmoved(&src)? {
        return Ok(());
    }
    let side = file(&src);
    drop(src);
    let db = Db::open(to)?;
    db.execute("ATTACH ? AS f", [side])?;
    db.execute_batch("PRAGMA synchronous=OFF; CREATE TABLE IF NOT EXISTS main.feats(key TEXT PRIMARY KEY, data TEXT);
                      INSERT INTO main.feats(key,data) SELECT key,data FROM f.feats ORDER BY id; DELETE FROM kv WHERE k IN ('feats_moved','feats_file');")?;
    db.execute_batch("DETACH f")
}

/// One stored analysis as a reader gets it: its packed form, or the analysis to pack when that is missing.
pub enum Cell {
    Hot(Vec<u8>),
    Cold(Vec<u8>),
}

pub struct Stored {
    pub id: i64,
    pub key: String,
    pub cell: Cell,
}

// `from`: the table the ids are of (`schema`); its rows are numbered anew by the move, which fails a read that spans it.

/// The newest stored row.
pub fn newest(db: &Db, from: &str) -> Result<i64> {
    db.query_row(&format!("SELECT COALESCE(MAX(rowid),0) FROM {from}.feats"), [], |r| r.get(0))
}

/// The ids after `after` up to `to` whose packed form (of layout `stamp`) is missing.
pub fn cold(db: &Db, from: &str, after: i64, to: i64, stamp: &[u8; 4]) -> Result<Vec<i64>> {
    if from == "main" {
        return db.prepare("SELECT rowid FROM main.feats WHERE rowid>? AND rowid<=? ORDER BY rowid")?.query_map([after, to], |r| r.get(0))?.collect();
    }
    // the key index alone holds every id: the analyses themselves are not read. A play's few hundred new rows: by id
    let hot: std::collections::HashSet<i64> = db.prepare("SELECT id FROM f.hot WHERE id>? AND id<=? AND substr(data,1,4)=?")?.query_map(params![after, to, &stamp[..]], |r| r.get(0))?.collect::<Result<_>>()?;
    let by = if to - after < 4096 { "WHERE" } else { "INDEXED BY sqlite_autoindex_feats_1 WHERE key>='' AND" };
    let mut ids: Vec<i64> = db.prepare(&format!("SELECT id FROM f.feats {by} id>? AND id<=?"))?.query_map([after, to], |r| r.get(0))?.collect::<Result<_>>()?;
    ids.retain(|i| !hot.contains(i));
    ids.sort_unstable();
    Ok(ids)
}

/// Packed rows after `after` up to `to`, by id, at most `limit`.
pub fn hot(db: &Db, from: &str, after: i64, to: i64, limit: usize) -> Result<Vec<Stored>> {
    if from == "main" {
        return Ok(Vec::new());
    }
    db.prepare_cached("SELECT id,key,data FROM f.hot WHERE id>? AND id<=? ORDER BY id LIMIT ?")?
        .query_map(params![after, to, limit as i64], |r| Ok(Stored { id: r.get(0)?, key: r.get(1)?, cell: Cell::Hot(r.get(2)?) }))?.collect()
}

/// The analyses of `ids`.
pub fn by_id(db: &Db, from: &str, ids: &[i64]) -> Result<Vec<Stored>> {
    let mut q = db.prepare_cached(&format!("SELECT key,data FROM {from}.feats WHERE rowid=?"))?;
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        out.extend(q.query_row([id], |r| Ok(Stored { id, key: r.get(0)?, cell: Cell::Cold(blob(r.get_ref(1)?)) })).optional()?);
    }
    Ok(out)
}

/// `read` of the table the analyses are in; once more when the move ended meanwhile.
fn steady<T>(db: &Db, read: impl Fn(&'static str) -> Result<T>) -> Result<T> {
    let from = schema(db)?;
    match read(from) {
        Err(_) if schema(db)? != from => read(schema(db)?),
        r => r,
    }
}

fn rows_of(db: &Db, from: &str, which: &str, values: &[&str], stamp: &[u8; 4]) -> Result<Vec<Stored>> {
    let table = if from == "main" { "SELECT f.rowid,f.key,NULL FROM main.feats f" } else { "SELECT f.id,f.key,h.data FROM f.feats f LEFT JOIN f.hot h ON h.id=f.id" };
    let rows: Vec<(i64, String, Option<Vec<u8>>)> = db.prepare_cached(&format!("{table} WHERE {which}"))?
        .query_map(rusqlite::params_from_iter(values), |r| Ok((r.get(0)?, r.get(1)?, r.get::<_, Option<Vec<u8>>>(2)?.filter(|h| h.starts_with(stamp)))))?.collect::<Result<_>>()?;
    let need: Vec<i64> = rows.iter().filter(|r| r.2.is_none()).map(|r| r.0).collect();
    let mut cold = by_id(db, from, &need)?.into_iter().map(|s| (s.id, s)).collect::<std::collections::HashMap<_, _>>();
    Ok(rows.into_iter().filter_map(|(id, key, h)| h.map(|h| Stored { id, key, cell: Cell::Hot(h) }).or_else(|| cold.remove(&id))).collect())
}

/// Every stored rate of chart `sha`, any calculator.
pub fn of_chart(db: &Db, sha: &str, stamp: &[u8; 4]) -> Result<Vec<Stored>> {
    let (lo, hi) = (format!("{sha}@"), format!("{sha}A"));
    steady(db, |from| rows_of(db, from, "f.key>? AND f.key<?", &[&lo, &hi], stamp))
}

/// The stored rows of `keys` (512 a query).
pub fn of_keys(db: &Db, keys: &[String], stamp: &[u8; 4]) -> Result<Vec<Stored>> {
    let mut out = Vec::with_capacity(keys.len());
    for chunk in keys.chunks(512) {
        let (which, values) = (format!("f.key IN ({})", vec!["?"; chunk.len()].join(",")), chunk.iter().map(String::as_str).collect::<Vec<_>>());
        out.extend(steady(db, |from| rows_of(db, from, &which, &values, stamp))?);
    }
    Ok(out)
}

pub fn curve(db: &Db, key: &str) -> Result<Option<Vec<u8>>> {
    db.prepare_cached("SELECT data FROM f.curves WHERE key=?")?.query_row([key], |r| r.get(0)).optional()
}

pub fn put_curves(db: &Db, rows: &[(String, Vec<u8>)]) -> Result<()> {
    let tx = db.unchecked_transaction()?;
    for (key, data) in rows {
        tx.prepare_cached("INSERT OR REPLACE INTO f.curves VALUES (?,?)")?.execute(params![key, data])?;
    }
    tx.commit()
}

/// Curves of other nets go: a new net reads none of them.
pub fn keep_curves(db: &Db, net: &str) -> Result<usize> {
    db.execute("DELETE FROM f.curves WHERE key NOT LIKE ?", [format!("%|{net}|%")])
}

/// Keeps packed forms a reader made. Never waits: with the file busy, or a row replaced meanwhile, the next reader makes them again.
pub fn keep_hot(db: &Db, made: &[(i64, String, Vec<u8>)]) {
    if made.is_empty() || unmoved(db).unwrap_or(true) {
        return;
    }
    let write = || -> Result<()> {
        for page in made.chunks(PAGE) {
            let tx = db.unchecked_transaction()?;
            for (id, key, data) in page {
                tx.prepare_cached("INSERT OR REPLACE INTO f.hot(id,key,data) SELECT id,key,? FROM f.feats WHERE id=? AND key=?")?.execute(params![data, id, key])?;
            }
            tx.commit()?;
        }
        Ok(())
    };
    let _ = db.busy_timeout(std::time::Duration::ZERO);
    let done = write();
    let _ = db.busy_timeout(std::time::Duration::from_secs(30));
    match done {
        Err(e) if e.sqlite_error_code() != Some(ErrorCode::DatabaseBusy) => eprintln!("packed rows not kept: {e}"),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::connect;
    use ms_calc::val::Dict;

    /// As a new process sees it.
    fn forget(path: &Path) {
        SEEN.lock().unwrap().retain(|p| !p.starts_with(&path.to_string_lossy().into_owned()));
    }

    const LAYOUT: &[u8; 4] = b"tst1";

    struct Dir(std::path::PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn dir(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("ms-feats-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }

    fn val(x: f64) -> Val {
        let mut f = Dict::new();
        f.set("overall", x);
        f.set("sk", Val::List(vec![Val::F(x); 60]));
        Val::Dict(f)
    }

    /// A database from before the move: `n` rows, "k<i>@1.000|c" rated i.
    fn old(d: &Dir, n: usize) -> Db {
        let path = d.0.join("rec.db");
        let db = Db::open(&path).unwrap();
        db.execute_batch("PRAGMA journal_mode=WAL; CREATE TABLE feats(key TEXT PRIMARY KEY, data TEXT)").unwrap();
        for i in 0..n {
            db.execute("INSERT INTO feats VALUES (?,?)", params![format!("k{i}@1.000|c"), codec::encode(&val(i as f64))]).unwrap();
        }
        drop(db);
        connect(&path).unwrap()
    }

    fn all(db: &Db) -> Vec<(String, f64)> {
        let mut rows: Vec<(String, f64)> = db.prepare("SELECT key,data FROM feats").unwrap().query_map([], |r| Ok((r.get(0)?, blob(r.get_ref(1)?)))).unwrap()
            .map(|r| r.unwrap()).map(|(k, b): (String, Vec<u8>)| { let Val::Dict(f) = codec::load(&b).unwrap() else { panic!() }; (k, f.f("overall")) }).collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows
    }

    fn pack(key: &str, plain: &[u8]) -> Option<Vec<u8>> {
        let Ok(Val::Dict(f)) = codec::load(plain) else { return None };
        Some([LAYOUT.as_slice(), key.as_bytes(), &f.f("overall").to_le_bytes()].concat())
    }

    #[test]
    fn the_move_keeps_every_row_and_what_is_written_during_it() {
        let d = dir("move");
        let (db, other) = (old(&d, 4500), connect(&d.0.join("rec.db")).unwrap());
        assert!(unmoved(&db).unwrap());
        let writes = std::cell::Cell::new(0);
        let told = |_, _| {
            writes.set(writes.get() + 1);
            match writes.get() {
                1 => put(&other, "k3@1.000|c", &val(-3.)).unwrap(),       // moved already: a new value
                2 => put(&other, "new@1.000|c", &val(7.)).unwrap(),        // a new row
                3 => put(&other, "new@1.000|c", &val(8.)).unwrap(),        // replaced under the newest rowid
                _ => {}
            }
        };
        assert!(move_feats(&db, &pack, &|| {}, &told).unwrap());
        assert!(writes.get() > 3, "the changes needed another round");
        assert_eq!((unmoved(&db).unwrap(), unmoved(&other).unwrap(), has(&db, "feats_done").unwrap()), (false, false, true));
        let rows = all(&other);
        assert_eq!(rows.len(), 4501);
        let at = |k: &str| rows.iter().find(|r| r.0 == format!("{k}@1.000|c")).unwrap().1;
        assert_eq!((at("k3"), at("new"), at("k0"), at("k4499")), (-3., 8., 0., 4499.));
        // the packed forms came along and are the new values'
        assert_eq!(cold(&db, "f", 0, i64::MAX, LAYOUT).unwrap(), Vec::<i64>::new());
        let Cell::Hot(h) = &of_chart(&db, "k3", LAYOUT).unwrap()[0].cell else { panic!("packed") };
        assert!(h.ends_with(&(-3f64).to_le_bytes()));
        sweep(&db, &|| false).unwrap();
        assert!(!has(&db, "feats_done").unwrap());
        assert_eq!(all(&connect(&d.0.join("rec.db")).unwrap()).len(), 4501);
        // a new value is a new id; its old packed form goes with the old row
        let (id, top) = (of_chart(&db, "k3", LAYOUT).unwrap()[0].id, newest(&db, "f").unwrap());
        put(&db, "k3@1.000|c", &val(5.)).unwrap();
        let now = &of_chart(&db, "k3", LAYOUT).unwrap()[0];
        assert!(now.id > top && matches!(now.cell, Cell::Cold(_)));
        keep_hot(&db, &[(id, "k3@1.000|c".into(), b"tst1 of the old row".to_vec())]);
        assert!(matches!(of_chart(&db, "k3", LAYOUT).unwrap()[0].cell, Cell::Cold(_)), "a packed form of a replaced row is not kept");
        keep_hot(&db, &[(now.id, "k3@1.000|c".into(), b"tst1 of this row".to_vec())]);
        assert!(matches!(of_chart(&db, "k3", LAYOUT).unwrap()[0].cell, Cell::Hot(_)));
        assert!(matches!(of_chart(&db, "k3", b"tst2").unwrap()[0].cell, Cell::Cold(_)), "another layout: packed again");
        assert!(db.execute("UPDATE feats SET data=x'00' WHERE key='k3@1.000|c'", []).is_err());
    }

    #[test]
    fn a_stopped_move_goes_on_and_an_older_versions_table_is_set_aside() {
        let d = dir("stop");
        let db = old(&d, 2500);
        let stop = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| move_feats(&db, &pack, &|| {}, &|_, _| panic!("stopped"))));
        assert!(stop.is_err());
        drop(db);
        let db = connect(&d.0.join("rec.db")).unwrap();
        assert!(unmoved(&db).unwrap() && all(&db).len() == 2500, "the old table is whole");
        // before it goes on: a copied row changes, another goes
        put(&db, "k5@1.000|c", &val(-5.)).unwrap();
        db.execute("DELETE FROM main.feats WHERE key='k6@1.000|c'", []).unwrap();
        let copied = std::sync::atomic::AtomicUsize::new(0);
        let counted = |key: &str, plain: &[u8]| { copied.fetch_add(1, Ordering::Relaxed); pack(key, plain) };
        assert!(move_feats(&db, &counted, &|| {}, &|_, _| {}).unwrap());
        assert_eq!(copied.into_inner(), 502, "the row it stopped at, the 500 after it and the changed one");
        let rows = all(&db);
        assert_eq!((rows.len(), rows.iter().find(|r| r.0.starts_with("k5@")).unwrap().1), (2499, -5.));
        put(&db, "k6@1.000|c", &val(6.)).unwrap();
        db.execute_batch("CREATE TABLE main.feats(key TEXT PRIMARY KEY, data TEXT); INSERT INTO main.feats VALUES ('older@1.000|b', x'00')").unwrap();
        drop(db);
        let db = connect(&d.0.join("rec.db")).unwrap();
        assert!(!unmoved(&db).unwrap() && all(&db).len() == 2500);
        // one file again, for the tools
        let one = d.0.join("one.db");
        copy(&d.0.join("rec.db"), &one).unwrap();
        let single = connect(&one).unwrap();
        assert!(unmoved(&single).unwrap());
        assert_eq!(all(&single), all(&db));
        assert_eq!(all(&reader(&d.0.join("rec.db")).unwrap()).len(), 2500);
    }

    #[test]
    fn a_missing_damaged_or_foreign_side_file_only_costs_the_analyses() {
        let (d, e) = (dir("mine"), dir("theirs"));
        let (a, b) = (d.0.join("rec.db"), e.0.join("rec.db"));
        for (path, key) in [(&a, "a@1.000|c"), (&b, "b@1.000|c")] {
            let db = connect(path).unwrap();
            kv_set(&db, "plays", &json!(1)).unwrap();
            put(&db, key, &val(1.)).unwrap();
        }
        let side = |p: &Path| std::path::PathBuf::from(format!("{}-feats", p.display()));
        assert_eq!(all(&connect(&a).unwrap()).len(), 1);
        std::fs::copy(side(&b), side(&a)).unwrap();
        assert!(reader(&a).is_err(), "another database's analyses are never read");
        let ok = |what: &str| {
            let db = connect(&a).unwrap();
            assert_eq!((all(&db).len(), kv_get(&db, "plays")), (0, Some(json!(1))), "{what}");
            put(&db, "a@1.000|c", &val(1.)).unwrap();
        };
        ok("foreign");
        std::fs::write(side(&a), vec![7u8; 40_000]).unwrap();
        ok("damaged");
        // one page of the table itself: the file opens, its reads fail
        {
            let db = connect(&a).unwrap();
            (0..400).for_each(|i| put(&db, &format!("p{i}@1.000|c"), &val(i as f64)).unwrap());
            db.query_row("PRAGMA f.wal_checkpoint(TRUNCATE)", [], |_| Ok(())).unwrap();
            let root: u64 = db.query_row("SELECT rootpage FROM f.sqlite_master WHERE name='feats'", [], |r| r.get(0)).unwrap();
            drop(db);
            let mut bytes = std::fs::read(side(&a)).unwrap();
            bytes[(root as usize - 1) * 16384..root as usize * 16384].fill(0);
            std::fs::write(side(&a), bytes).unwrap();
        }
        let db = connect(&a).unwrap();
        let e = db.query_row("SELECT COUNT(data) FROM f.feats", [], |r| r.get::<_, i64>(0)).unwrap_err();
        damaged(&db, &e);
        assert!(kv_get(&db, "feats_damaged").is_some(), "{e}");
        drop(db);
        forget(&a);
        ok("a damaged page");
        std::fs::remove_file(side(&a)).unwrap();
        ok("missing");
        assert_eq!(all(&connect(&a).unwrap()).len(), 1);
    }
}
