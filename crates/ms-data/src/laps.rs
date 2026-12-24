//! Where a slow task's time went: named laps, one log line when the whole took long.
use std::time::Instant;

pub struct Laps {
    start: Instant,
    last: Instant,
    laps: Vec<(&'static str, f64)>,
}

impl Default for Laps {
    fn default() -> Self {
        let now = Instant::now();
        Laps { start: now, last: now, laps: Vec::new() }
    }
}

impl Laps {
    /// The time since the last lap was `name`'s; a name met again adds up.
    pub fn lap(&mut self, name: &'static str) {
        let took = self.last.elapsed().as_secs_f64();
        self.last = Instant::now();
        match self.laps.iter_mut().find(|l| l.0 == name) {
            Some(l) => l.1 += took,
            None => self.laps.push((name, took)),
        }
    }

    /// One line when the whole took over `limit` s: the laps of 0.05 s and more.
    pub fn log(&self, what: &str, limit: f64) {
        let total = self.start.elapsed().as_secs_f64();
        if total > limit {
            let laps: Vec<String> = self.laps.iter().filter(|l| l.1 >= 0.05).map(|(n, s)| format!("{n} {s:.2}")).collect();
            eprintln!("{what} {total:.2} s: {}", laps.join(" · "));
        }
    }
}
