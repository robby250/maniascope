//! Packed rows out of memory: a nameless file beside the database, gone with the process. A library's rows are ~280 MB that are read
//! once a fit and for the few a list shows (plan 2026-12-23: the memory peak).
use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

pub struct Shelf {
    file: Option<File>,
    end: AtomicU64,
}

/// One row on a shelf; in memory when the disk took none.
pub enum Row {
    On { shelf: Arc<Shelf>, at: u64, len: u32 },
    Kept(Box<[u8]>),
}

impl Shelf {
    pub fn new() -> Arc<Shelf> {
        let dir = ms_data::paths::rec_dir();
        let file = std::fs::create_dir_all(&dir).and_then(|()| tempfile::tempfile_in(&dir)).inspect_err(|e| eprintln!("rows stay in memory: {e}")).ok();
        Arc::new(Shelf { file, end: AtomicU64::new(0) })
    }

    pub fn put(self: &Arc<Self>, row: &[u8]) -> Row {
        let at = self.end.fetch_add(row.len() as u64, Relaxed);
        match self.file.as_ref().map(|f| write_at(f, row, at)) {
            Some(Ok(())) => Row::On { shelf: self.clone(), at, len: row.len() as u32 },
            _ => Row::Kept(row.into()),
        }
    }
}

impl Row {
    pub fn read(&self) -> Option<std::borrow::Cow<'_, [u8]>> {
        match self {
            Row::Kept(b) => Some((&**b).into()),
            Row::On { shelf, at, len } => {
                let mut out = vec![0; *len as usize];
                read_at(shelf.file.as_ref()?, &mut out, *at).inspect_err(|e| eprintln!("a row left its file: {e}")).ok()?;
                Some(out.into())
            }
        }
    }
}

#[cfg(unix)]
fn write_at(f: &File, b: &[u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(f, b, at)
}

#[cfg(unix)]
fn read_at(f: &File, b: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, b, at)
}

#[cfg(windows)]
fn write_at(f: &File, mut b: &[u8], mut at: u64) -> io::Result<()> {
    while !b.is_empty() {
        match std::os::windows::fs::FileExt::seek_write(f, b, at)? {
            0 => return Err(io::ErrorKind::WriteZero.into()),
            n => (b, at) = (&b[n..], at + n as u64),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn read_at(f: &File, mut b: &mut [u8], mut at: u64) -> io::Result<()> {
    while !b.is_empty() {
        match std::os::windows::fs::FileExt::seek_read(f, b, at)? {
            0 => return Err(io::ErrorKind::UnexpectedEof.into()),
            n => (b, at) = (&mut b[n..], at + n as u64),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_reads_as_it_was_put_from_the_file_and_without_one() {
        let shelf = Arc::new(Shelf { file: Some(tempfile::tempfile().unwrap()), end: AtomicU64::new(0) });
        let rows: Vec<Row> = std::thread::scope(|s| (0..4u8).map(|t| s.spawn({ let shelf = &shelf; move || (0..50u8).map(|i| shelf.put(&vec![t ^ i; usize::from(i)])).collect::<Vec<_>>() })).collect::<Vec<_>>().into_iter().flat_map(|h| h.join().unwrap()).collect());
        for (n, row) in rows.iter().enumerate() {
            let (t, i) = ((n / 50) as u8, (n % 50) as u8);
            assert!(matches!(row, Row::On { .. }));
            assert_eq!(&*row.read().unwrap(), &vec![t ^ i; usize::from(i)][..]);
        }
        let none = Arc::new(Shelf { file: None, end: AtomicU64::new(0) });
        assert_eq!(&*none.put(b"row").read().unwrap(), b"row");
    }
}
