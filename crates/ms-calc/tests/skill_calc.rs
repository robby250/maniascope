//! Calculator behaviour on generated .osu files.
mod common;
use common::*;
use ms_calc::card::{card, ranked};
use ms_calc::chart::{parse, ChartError, Chart};
use ms_calc::compute::compute;
use ms_calc::features::standard_params;
use ms_calc::params::Params;
use ms_calc::skills::Sk;
use ms_calc::taxonomy::rated as skills;
use ms_calc::val::{Dict, Val};
use serde_json::{json, Value};

const DEFAULT_TIMING: &str = "0,500,4,1,0,100,1,0";

/// (ms, column, hold end).
type Note = (i64, usize, Option<i64>);

fn osu(notes: &[Note], keys: usize, mode: i32, shuffle: bool, timing: &[String]) -> Vec<u8> {
    let mut lines: Vec<String> = notes.iter().map(|&(t, c, end)| {
        let x = ((c as f64 + 0.5) * 512. / keys as f64) as i64;
        match end {
            Some(e) => format!("{x},192,{t},128,0,{e}:0:0:0:0:"),
            None => format!("{x},192,{t},1,0,0:0:0:0:"),
        }
    }).collect();
    if shuffle {
        lines.reverse();
    }
    format!("osu file format v14\n\n[General]\nMode: {mode}\n\n[Metadata]\nTitle:t\nVersion:v\n\n[Difficulty]\nCircleSize:{keys}\n\n[TimingPoints]\n{}\n\n[HitObjects]\n{}\n",
            timing.join("\n"), lines.join("\n")).into_bytes()
}

fn file(notes: &[Note], keys: usize) -> Chart {
    parse(&osu(notes, keys, 3, false, &[DEFAULT_TIMING.to_string()])).unwrap()
}

fn res(notes: &[Note], keys: usize) -> Dict {
    run(&file(notes, keys), 1.)
}

fn sc(notes: &[Note], keys: usize) -> Dict {
    res(notes, keys).dict("scores").unwrap().clone()
}

fn empty_model() -> Params {
    Params::new(json!({}), &Value::Null).unwrap()
}

fn top(notes: &[Note], keys: usize, n: usize) -> Vec<&'static str> {
    ranked(&res(notes, keys), 1.0).into_iter().take(n).map(|r| r.0.name()).collect()
}

fn name_of(e: &Val) -> String {
    let Val::Dict(d) = e else { panic!() };
    match d.get("name") {
        Some(Val::Str(s)) => s.clone(),
        _ => panic!(),
    }
}

fn parts_of(e: &Val) -> Vec<String> {
    let Val::Dict(d) = e else { panic!() };
    match d.get("parts") {
        Some(Val::List(l) | Val::Tuple(l)) => l.iter().map(|p| if let Val::Str(s) = p { s.clone() } else { panic!() }).collect(),
        _ => panic!(),
    }
}

fn names(notes: &[Note], keys: usize) -> Vec<String> {
    card(&res(notes, keys)).iter().map(name_of).collect()
}

fn stream(n: i64, gap: i64, keys: i64) -> Vec<Note> {
    stream_at(n, gap, keys, 1000)
}

fn stream_at(n: i64, gap: i64, keys: i64, start: i64) -> Vec<Note> {
    (0..n).map(|i| (start + gap * i, (i % keys) as usize, None)).collect()
}

/// Rows of `gap` ms cycling through column patterns.
fn rows(pattern: &[&[usize]], gap: i64, n: i64) -> Vec<Note> {
    (0..n).flat_map(|i| pattern[i as usize % pattern.len()].iter().map(move |&c| (1000 + gap * i, c, None))).collect()
}

/// One note per row, hands alternating irregularly, gaps (ms) cycling.
fn dump(gaps: &[i64], n: usize, cols: &[usize]) -> Vec<Note> {
    let mut t = 1000;
    (0..n).map(|i| {
        let note = (t, cols[i % cols.len()], None);
        t += gaps[i % gaps.len()];
        note
    }).collect()
}

const DUMP_COLS: [usize; 12] = [0, 3, 1, 2, 3, 0, 2, 1, 0, 2, 3, 1];

#[test]
fn parsing_and_rate() {
    let base = stream(1200, 100, 7);
    let a = sc(&base, 7);
    assert!(a.f("overall") > 1. && a.values_f().iter().all(|v| *v >= 0.));
    // simultaneous-line order and absolute offset do not matter
    let chords: Vec<Note> = (0..300).flat_map(|i| [i as usize % 3, 4, 6].map(|c| (1000 + 150 * i, c, None))).collect();
    let shuffled = parse(&osu(&chords, 7, 3, true, &[DEFAULT_TIMING.to_string()])).unwrap();
    assert_eq!(sc(&chords, 7).values_f(), run(&shuffled, 1.).dict("scores").unwrap().values_f());
    assert!((sc(&stream_at(1200, 100, 7, 91234), 7).f("overall") - a.f("overall")).abs() < 1e-9);
    // rate applied exactly once: 100 ms stream at 1.25x == 80 ms stream at 1.0x. The physical core invariant, before the
    // fitted score-link transform.
    let raw = empty_model();
    let fast = run_with(&file(&base, 7), 1.25, &raw).dict("scores").unwrap().f("overall");
    let sped = run_with(&file(&stream(1200, 80, 7), 7), 1., &raw).dict("scores").unwrap().f("overall");
    assert!((fast - sped).abs() < 1e-6);
    // every keymode parses; non-mania is explicit
    for k in 4..=10 {
        assert!(sc(&stream(400, 100, k as i64), k).f("overall") > 0.);
    }
    assert!(matches!(parse(&osu(&base, 7, 0, false, &[DEFAULT_TIMING.to_string()])), Err(ChartError::Chart(_))));
    // short charts are rated, not zeroed; one note is simply 0
    let lns: Vec<Note> = (0..7).map(|i| (1000 + 100 * i, i as usize % 7, Some(1050 + 100 * i))).collect();
    assert!(sc(&lns, 7).f("overall") > 0.);
    assert_eq!(sc(&[(1000, 0, None)], 7).f("overall"), 0.);
}

#[test]
fn rate_sweep_is_smooth_and_uncapped() {
    let notes: Vec<Note> = (0..900i64).flat_map(|i| {
        let mut cols = vec![(i % 7) as usize];
        if i % 4 == 0 {
            cols.push(((i + 3) % 7) as usize);
        }
        cols.into_iter().map(move |c| (1000 + 120 * i, c, None))
    }).collect();
    let c = file(&notes, 7);
    let mut previous = 0.;
    for r in (70..=200).step_by(2) {
        let v = run(&c, r as f64 / 100.).dict("scores").unwrap().f("overall");
        // 0.5 s bins shift under the notes as rate changes: a sub-display wobble. This chart dips 1.1 % at 1.70→1.72× (1.7 % at
        // 1.66→1.68× with the own plays weighed ×8 in the families fit). A small fall is allowed (user 2026-11-24: "i dont care if
        // rating falls … i care for the smallest public dump error … and smallest error on my scores"); jumps and caps are not.
        // Families trees at depth 7 with 128 bins (plan 2026-12-02 final): 3.2 % at 1.12→1.14×.
        assert!(previous == 0. || (previous * 0.96 < v && v < previous * 1.07), "{r} {previous} {v}");
        previous = v;
    }
}

#[test]
fn a_rate_scales_every_rating_alike() {
    let raw = empty_model();
    let (a, b) = (run_with(&file(&stream(1200, 100, 7), 7), 1.25, &raw), run_with(&file(&stream(1200, 80, 7), 7), 1., &raw));
    for key in ["overall", "stamina"] {
        assert!((score(&a, key) / score(&b, key) - 1.).abs() < 1e-10, "{key}");
    }
    let share = |r: &Dict| score(r, "stamina") / score(r, "overall");
    let feature = ms_calc::features::features_of(&a, &raw);
    assert!((feature.f("stam") / share(&a) - 1.).abs() < 1e-10);
}

#[test]
fn recovery_and_burst_vs_sustained() {
    let shift = |notes: &[Note], from: usize| -> Vec<Note> { notes.iter().enumerate().map(|(i, n)| (n.0 + if i >= from { 60000 } else { 0 }, n.1, n.2)).collect() };
    let base = stream(1200, 100, 7);
    let (a, b) = (sc(&base, 7), sc(&shift(&base, 600), 7));
    // Accuracy averages notes: a minute's rest inside the stream leaves the notes as hard (fatigue is the endurance
    // term's), and lowers the sustained demand. Read on the calc itself: the fitted correction prices bursty charts (low
    // sustained demand for their rating) harder from data, +4.7 % here on c5bd's model (gate cand1, 2026-11-28).
    let raw = empty_model();
    let bare = |n: &[Note]| run_with(&file(n, 7), 1., &raw).dict("scores").unwrap().f("overall");
    let (ra, rb) = (bare(&base), bare(&shift(&base, 600)));
    assert!((rb / ra - 1.).abs() < 0.03, "{ra} {rb}");
    assert!(b.f("stamina") < a.f("stamina"));
    // A 3 s burst is as hard per note as a long run, but has almost no sustained demand.
    let mut burst = stream(30, 100, 7);
    burst.push((125000, 0, None));
    let long = sc(&stream(1800, 100, 7), 7);
    assert!(sc(&burst, 7).f("stamina") < 0.6 * long.f("stamina"));
    // Hard notes count by how many there are: 100 fast notes lift 600 slow ones a lot, not to the fast notes' level.
    let mut padded = stream(600, 400, 7);
    padded.extend(stream_at(100, 70, 7, 300000));
    let (slow, fast) = (sc(&stream(600, 400, 7), 7).f("overall"), sc(&stream(100, 70, 7), 7).f("overall"));
    let p = sc(&padded, 7).f("overall");
    assert!(p > 1.3 * slow && p < 0.8 * fast, "{slow} {p} {fast}");
    // Stamina is sustained demand, not a relabelled overall: a short burst has little, a long even run nearly all of its
    // rating; rest never adds to it.
    let (short, marathon) = (sc(&stream(60, 100, 7), 7), sc(&stream(3600, 100, 7), 7));
    assert!(short.f("stamina") < 0.6 * short.f("overall") && marathon.f("stamina") > 0.95 * marathon.f("overall"));
    assert!(sc(&shift(&stream(3600, 100, 7), 1800), 7).f("stamina") < marathon.f("stamina"));
}

#[test]
fn hand_patterns() {
    let col = |c: usize, gap: i64, n: i64| -> Vec<Note> { (0..n).map(|i| (1000 + gap * i, c, None)).collect() };
    // same row rate, different hands: one-hand trill > 7-key staircase roll
    let trill: Vec<Note> = (0..600).map(|i| (1000 + 100 * i, (i % 2) as usize, None)).collect();
    assert!(sc(&trill, 7).f("overall") > 1.2 * sc(&stream(600, 100, 7), 7).f("overall"));
    // a long single-column run is Longjack, the slice of Jacks it fills; repeated chords are chordjack
    assert_eq!(top(&col(2, 150, 400), 7, 1), ["longjack"]);
    assert_eq!(top(&col(2, 150, 400), 4, 1), ["longjack"]);
    // an anchor with notes of the other hand between is not a Longjacks run: any row without the column ends it (NANO DEATH
    // read Longjacks, user 2026-11-14: Jumptrill)
    let anchor: Vec<Note> = (0..800i64).map(|i| (1000 + 100 * i, if i % 2 == 1 { 1 } else { (5 + (i / 2) % 2) as usize }, None)).collect();
    let t = top(&anchor, 7, 2);
    assert!(!t.contains(&"longjack"), "{t:?}");
    let cj = rows(&[&[0, 3, 4, 5], &[0, 2, 4, 6]], 160, 400);
    assert_eq!(top(&cj, 7, 1), ["chordjack"]);
    assert!(!top(&cj, 7, 3).contains(&"bracket"));
    // chords without repeats are chordstream, fast light rice is delay (7777's Delay packs)
    let hs = sc(&rows(&[&[1, 3, 6], &[0, 2, 5]], 160, 400), 7);
    assert!(hs.f("chordstream").max(hs.f("bracket")) > hs.f("chordjack")); // Bracket is a slice of Chordstream
    let rice = |gap: i64| -> Vec<Note> {
        (0..1500i64).flat_map(|i| {
            let mut cols = vec![((i * 3) % 7) as usize];
            if i % 3 == 0 {
                cols.push(((i * 3 + 4) % 7) as usize);
            }
            cols.into_iter().map(move |c| (1000 + gap * i, c, None))
        }).collect()
    };
    assert_eq!(top(&rice(60), 7, 1), ["delay"]);
    // the same texture slower is Stream, not Delay
    assert_eq!(top(&rice(100), 7, 1), ["stream"]);
    // bracket: each hand trills between disjoint finger groups, one a chord (13 / 2)
    let br = rows(&[&[1, 5], &[0, 2, 4, 6]], 120, 800);
    assert!(top(&br, 7, 3).contains(&"bracket"));
    assert!(sc(&br, 7).f("bracket") > 2. * sc(&stream(800, 120, 7), 7).f("bracket"));
    // disjoint chord moves that never interleave are chordstream (user 2026-10-11: cigarettes)
    let cs = rows(&[&[0, 1, 4, 5], &[2, 6]], 120, 800);
    assert_eq!(top(&cs, 7, 1), ["chordstream"]);
    assert!(sc(&cs, 7).f("bracket") < 0.5 * sc(&cs, 7).f("chordstream"));
    // a smooth roll is not technical; broken rhythm is
    assert!(sc(&stream(600, 100, 7), 7).f("technical") < 0.25);
    let swing: Vec<Note> = (0..600).map(|i| (1000 + 100 * i + if i % 3 == 1 { 37 } else { 0 }, (i % 7) as usize, None)).collect();
    assert!(sc(&swing, 7).f("technical") > 1.); // a modifier: a tag on the card, never a row
    // smooth fast rolls back onto the 1/4 grid and tap -> LN accents are not technical
    let roll: Vec<Note> = (0..300).flat_map(|i| [(0, 0), (19, 1), (38, 2), (57, 3), (150, 5), (225, 6)].map(|(dt, c)| (1000 + 300 * i + dt, c, None))).collect();
    assert!(sc(&roll, 7).f("technical") < 0.25);
    let accent: Vec<Note> = (0..500i64).flat_map(|i| [(1000 + 150 * i, ((i * 3) % 7) as usize, None), (1075 + 150 * i, ((i * 3) % 7) as usize, Some(1135 + 150 * i))]).collect();
    assert!(sc(&accent, 7).f("technical") < 0.25);
}

#[test]
fn sv_reading() {
    let base = stream(1200, 100, 7);
    let plain = sc(&base, 7);
    let timed = |timing: &[String]| parse(&osu(&base, 7, 3, false, timing)).unwrap();
    // decorative lines (SV 1, or changes after the last note) change nothing
    let harmless = ["0,500,4,1,0,100,1,0", "5000,-100,4,1,0,100,0,0", "999000,-25,4,1,0,100,0,0"].map(String::from);
    assert_eq!(run(&timed(&harmless), 1.).dict("scores").unwrap().values_f(), plain.values_f());
    // scroll jumping between 0.5x and 2x while notes approach is reading work
    let mut active = vec![DEFAULT_TIMING.to_string()];
    active.extend((0..300).map(|k| format!("{},{},4,1,0,100,0,0", 1000 + 400 * k, if k % 2 == 1 { -200 } else { -50 })));
    let sv = run(&timed(&active), 1.);
    assert!(score(&sv, "overall") > 1.05 * plain.f("overall") && score(&sv, "sv") > 0.);
    assert_eq!(sv.get("sv"), Some(&Val::Str("included".into())));
    // Constant Speed: the same chart without scroll changes
    let cs = compute(&timed(&active), 1., false, &standard_params()).unwrap();
    assert!((score(&cs, "overall") - plain.f("overall")).abs() < 1e-9);
    assert_eq!(cs.get("sv"), Some(&Val::Str("ignored".into())));
}

#[test]
fn ln_interaction() {
    let taps = |hold: fn(i64, usize) -> Option<i64>| -> Vec<Note> { (0..300).flat_map(|i| [0, 1].map(|c| (1000 + 300 * i, c, hold(1000 + 300 * i, c)))).collect() };
    let (a, b, c) = (sc(&taps(|_, _| None), 7), sc(&taps(|t, _| Some(t + 250)), 7), sc(&taps(|t, c| Some(t + 250 - 70 * c as i64)), 7));
    assert!(a.f("ln") == 0. && a.f("overall") < b.f("overall") && b.f("overall") < c.f("overall"));
    // a long simple hold is not harder than a shorter one, each release 1.6 s before the next press (a fixed 3 s period put the
    // long hold's release 0.6 s before the next head: closer notes, not a longer hold, made it harder)
    let holds = |len: i64| -> Vec<Note> { (0..40).map(|i| (1000 + (len + 1600) * i, 3, Some(1000 + len + (len + 1600) * i))).collect() };
    let (long, short) = (sc(&holds(2400), 7).f("overall"), sc(&holds(1400), 7).f("overall"));
    // 21660e31a4f6: +2.4 % at 0.5★ from the fitted hold-share columns (no evidence under 3★); the old bound was ±0.12 stars.
    // Plan 2026-12-02 final (families trees depth 7, 128 bins, leaf .002): +12.7 % at 1.5★, the trees' reading far under the
    // played levels; the lowest error decides (user 2026-12-02), this only bounds it.
    assert!(long <= short * 1.15, "{long} {short}");
    // tapping under a same-hand hold costs more than under an other-hand hold
    let under = |low: i64| -> Vec<Note> {
        let mut n: Vec<Note> = (0..30).map(|i| (1000 + 4000 * i, 0, Some(4900 + 4000 * i))).collect();
        n.extend((0..600).filter(|i| (200 * i) % 4000 > 200).map(|i| (1000 + 200 * i, (low + i % 2) as usize, None)));
        n
    };
    assert!(sc(&under(1), 7).f("ln") > 1.3 * sc(&under(5), 7).f("ln"));
}

#[test]
fn mashed_rolls_read_as_vibro_not_stream() {
    // "Vibro Dansen": a 4-key roll 21 ms apart, short holds, each column every 83 ms, is mashed
    let order = [2, 3, 0, 1];
    let roll: Vec<Note> = (0..1600).map(|i| (1000 + 21 * i, order[i as usize % 4], Some(1000 + 21 * i + 42))).collect();
    let r = res(&roll, 4);
    // Vibro and Dump both slice the roll's stream (one rule for every slice): Vibro leads or follows Dump, over plain rice
    let n: Vec<String> = card(&r).iter().take(2).map(name_of).collect();
    let s = |k: &str| score(&r, k);
    assert!(n.iter().any(|x| x == "Vibro"), "{n:?} vibro {} dump {} stream {} stamina {} jackspeed {}", s("vibro"), s("dump"), s("stream"), s("stamina"), s("jackspeed"));
    assert!(score(&r, "vibro") > 2. * score(&r, "stream").max(score(&r, "ln")));
    // the same roll at a hittable 60 ms per row stays rice
    let slow: Vec<Note> = (0..600).map(|i| (1000 + 60 * i, order[i as usize % 4], None)).collect();
    assert!(sc(&slow, 4).f("vibro") < 0.1);
}

#[test]
fn card_taxonomy() {
    // a long single-column run is a Longjack (it replaces Jack); a lone pair inside rice is a Minijack
    let long: Vec<Note> = (0..400).map(|i| (1000 + 150 * i, 2, None)).collect();
    assert_eq!(names(&long, 7)[0], "Longjacks");
    let mini: Vec<Note> = (0..1200i64).map(|i| (1000 + 110 * i, (if i % 4 < 2 { (i / 2) * 3 % 7 } else { (i * 3) % 7 }) as usize, None)).collect();
    let n = names(&mini, 7);
    assert!(n.iter().any(|x| x == "Minijacks") && !n.iter().any(|x| x.contains("Longjack")), "{n:?}");
    // tap -> hold in the same column (1/4 apart) is Shield; release -> re-press right away is Inverse
    let shield: Vec<Note> = (0..300i64).flat_map(|i| [(1000 + 400 * i, (i % 7) as usize, None), (1100 + 400 * i, (i % 7) as usize, Some(1350 + 400 * i))]).collect();
    let ss = sc(&shield, 7);
    assert!(names(&shield, 7).iter().any(|x| x == "LN Shields"), "{:?} shield {} ln {} minijack {} stream {} stamina {}", names(&shield, 7), ss.f("shield"), ss.f("ln"), ss.f("minijack"), ss.f("stream"), ss.f("stamina"));
    let inverse: Vec<Note> = (0..300).flat_map(|i| [1, 5].map(|c| (1000 + 300 * i, c, Some(1250 + 300 * i)))).collect();
    assert!(names(&inverse, 7).iter().any(|x| x == "LN Inverse"), "{:?}", names(&inverse, 7));
    // broken rhythm tags the pattern Tech, never a bare Technical row; a component never repeats
    let swing: Vec<Note> = (0..600).map(|i| (1000 + 100 * i + if i % 3 == 1 { 37 } else { 0 }, (i % 7) as usize, None)).collect();
    let entries = card(&res(&swing, 7));
    let tagged = |e: &Val| matches!(e, Val::Dict(d) if matches!(d.get("tags"), Some(Val::Tuple(t)) | Some(Val::List(t)) if t.iter().any(|x| matches!(x, Val::Str(s) if s == "Tech"))));
    assert!(tagged(&entries[0]) && !entries.iter().any(|e| name_of(e) == "Technical"));
    let mut parts: Vec<String> = entries.iter().flat_map(parts_of).collect();
    let all = parts.len();
    parts.sort();
    parts.dedup();
    assert_eq!(parts.len(), all);
}

#[test]
fn chord_trills_and_dump() {
    // names only: overall comes from the same demand whatever the rows are called
    assert_eq!(top(&rows(&[&[0, 1], &[2, 3]], 90, 800), 4, 1), ["jumptrill"]);
    assert_eq!(top(&rows(&[&[0, 2], &[1, 3]], 90, 800), 4, 1), ["splittrill"]);
    assert_eq!(top(&rows(&[&[0, 1, 2], &[4, 5, 6]], 90, 800), 7, 1), ["jumptrill"]);
    assert!(!skills(7).contains(&Sk::splittrill) && !skills(7).contains(&Sk::dump), "7K: Bracket, Delay");
    assert!(["chordstream", "bracket"].contains(&top(&rows(&[&[0, 2, 4], &[1, 3, 5]], 90, 800), 7, 1)[0]));
    // A B A inside jumpstream is not a trill; A B A B is
    let js = rows(&[&[0, 2], &[1, 3], &[0, 2], &[1], &[3], &[0, 1], &[2], &[3]], 90, 800);
    assert_eq!(sc(&js, 4).f("splittrill"), 0.);
    // 4K Dump: fast rice on an uneven rhythm (mapper-tagged dumps, 2026-11-14); an even 1/4 stream is Stream, not Dump
    let uneven = |g: &[i64]| sc(&dump(g, 1200, &[0, 2, 1, 3, 1, 0, 3, 2]), 4);
    let (fast, slow) = (uneven(&[35, 60]), uneven(&[85, 140]));
    let even = sc(&stream(1200, 45, 4), 4);
    assert!(fast.f("dump") >= 0.5 * fast.f("stream") && slow.f("dump") < 0.1 * fast.f("dump") && even.f("dump") < 0.2 * fast.f("dump"), "{} {} {} {}", fast.f("dump"), fast.f("stream"), slow.f("dump"), even.f("dump"));
}

#[test]
fn changing_jumptrill() {
    let changing: &[&[usize]] = &[&[0, 1], &[4, 5], &[1, 2], &[5, 6]]; // 12 / 56 / 23 / 67
    for keys in [7, 8] {
        let c = file(&rows(changing, 90, 400), keys);
        // Recognition does not change physical demand. The score calibration is pattern-sensitive, checked separately.
        let result = run_with(&c, 1., &empty_model());
        assert_eq!(ranked(&result, 1.0)[0].0.name(), "jumptrill");
        let plain = run_with(&c, 1., &Params::new(json!({}), &json!({"TRILL_GAP": 0})).unwrap());
        for k in ["overall", "stamina"] {
            assert_eq!(score(&result, k), score(&plain, k));
        }
        {
            let k = "timeline";
            assert_eq!(result.get(k), plain.get(k));
        }
    }
    assert_eq!(top(&rows(&[&[0, 1, 2], &[4, 5], &[1, 2], &[4, 5, 6]], 90, 400), 7, 1), ["jumptrill"]);
    // Alternating hands already costs far less than repeating chords at the same row speed.
    let chordjack: &[&[usize]] = &[&[0, 1], &[0, 1], &[1, 2], &[1, 2]];
    assert!(sc(&rows(chordjack, 100, 400), 7).f("overall") > 2. * sc(&rows(changing, 100, 400), 7).f("overall"));
    let same_hand: &[&[usize]] = &[&[0, 1], &[1, 2], &[4, 5], &[5, 6]];
    let single: &[&[usize]] = &[&[0, 1], &[4], &[1, 2], &[5, 6]];
    let both_hands: &[&[usize]] = &[&[0, 4], &[1, 5], &[2, 6], &[1, 5]];
    for pattern in [same_hand, single, both_hands] {
        assert_eq!(sc(&rows(pattern, 90, 400), 7).f("jumptrill"), 0.);
    }
    assert_eq!(sc(&rows(changing, 90, 3), 7).f("jumptrill"), 0.);
    assert_eq!(sc(&rows(changing, 220, 400), 7).f("jumptrill"), 0.);
}

#[test]
fn fast_changing_chords_lose_mirror_discount() {
    let changing = rows(&[&[1, 2, 5, 6], &[0, 1, 4, 5]], 110, 400);
    let fixed = rows(&[&[0, 1, 4, 5]], 110, 400);
    let slow: Vec<Note> = changing.iter().map(|n| (n.0 * 2, n.1, None)).collect();
    let mirror = Params::new(standard_params().model, &json!({"MIRROR": 1.0})).unwrap();
    let with = |notes: &[Note]| score(&run_with(&file(notes, 7), 1., &mirror), "overall");
    assert_eq!(with(&changing), sc(&changing, 7).f("overall"), "fast partial repeats are separate movements");
    assert!(with(&fixed) > sc(&fixed, 7).f("overall"), "complete repeats still share one bounce");
    assert!(with(&slow) > sc(&slow, 7).f("overall"), "slower changing chords keep the discount");
}

#[test]
fn rhythm_tech() {
    // 1/4 <-> 1/6 switching inside fast rice is rhythm tech; the same rice on one pulse is not
    let switching = dump(&[40, 40, 40, 60, 60], 900, &DUMP_COLS);
    let (mixed, even) = (sc(&switching, 4), sc(&dump(&[50], 900, &DUMP_COLS), 4));
    assert!(mixed.f("rhythmtech") > 0.8 * mixed.f("overall") && even.f("rhythmtech") == 0.);
    // a whole multiple of the pulse stays on it (50 50 50 150); a long roll changing speed is one sweep
    assert_eq!(sc(&dump(&[50, 50, 50, 150], 900, &DUMP_COLS), 4).f("rhythmtech"), 0.);
    let mut t = 1000;
    let roll: Vec<Note> = (0..900usize).map(|i| {
        let note = (t, 6 - i % 7, None);
        t += [25, 37, 50][(i / 14) % 3];
        note
    }).collect();
    let r = sc(&roll, 7);
    assert!(r.f("rhythmtech") < 0.2 * r.f("overall"));
    // scroll changes do not move Tech: the same notes with and without SV
    let mut sv = vec![DEFAULT_TIMING.to_string()];
    sv.extend((1..30).map(|i| format!("{},-{},4,1,0,100,0,0", 2000 * i, 50 + 50 * (i % 3))));
    let raw = empty_model();
    let (a, b) = (run_with(&file(&switching, 4), 1., &raw), run_with(&parse(&osu(&switching, 4, 3, false, &sv)).unwrap(), 1., &raw));
    assert!(score(&b, "sv") > 0. && (score(&a, "rhythmtech") - score(&b, "rhythmtech")).abs() < 1e-6 * score(&a, "rhythmtech"));
}

#[test]
fn pattern_tech() {
    // a minijack inserted into fast moving rice is pattern tech; the same rice without it, or every note doubled, is not
    let plain = sc(&dump(&[60], 900, &[0, 2, 1, 3, 0, 3, 1, 2]), 4);
    let inserted = sc(&dump(&[60], 900, &[0, 2, 1, 3, 3, 0, 1, 2, 0, 3, 1, 2]), 4); // 3 3: entered and left from motion
    let doubled = sc(&dump(&[60], 900, &[0, 0, 2, 2, 1, 1, 3, 3]), 4);
    assert!(plain.f("patterntech") == 0. && doubled.f("patterntech") == 0.);
    assert!(inserted.f("patterntech") > 0.8 * inserted.f("overall"));
    // Smooth rice <-> jumptrill transitions alone are NOT technical: they need repeated-column or rhythm-control evidence.
    let row = |pattern: &[&[usize]]| -> Vec<Note> { pattern.iter().enumerate().flat_map(|(i, cs)| cs.iter().map(move |&c| (1000 + 70 * i as i64, c, None)).collect::<Vec<_>>()).collect() };
    let single: [&[usize]; 4] = [&[0], &[2], &[1], &[3]];
    let chords: [&[usize]; 4] = [&[0, 1], &[2, 3], &[0, 1], &[2, 3]];
    let switching: Vec<&[usize]> = (0..160).flat_map(|i| if i % 2 == 1 { single } else { chords }).collect();
    let sw = sc(&row(&switching), 4);
    assert!(sw.f("patterntech") < 0.1 * sw.f("overall"));
    let jt: Vec<&[usize]> = std::iter::repeat_n([&[0, 1][..], &[2, 3][..]], 320).flatten().collect();
    assert_eq!(sc(&row(&jt), 4).f("patterntech"), 0.);
}

#[test]
fn hand_descriptors() {
    // 1H Trill: one hand carrying the rows alternating two fingers; two-hand alternation is not
    let one: Vec<Note> = (0..600).map(|i| (1000 + 90 * i, (i % 2) as usize, None)).collect();
    let two: Vec<Note> = (0..600).map(|i| (1000 + 90 * i, [0, 3, 1, 2][i as usize % 4], None)).collect();
    assert!(sc(&one, 4).f("trill1h") > 0.9 * sc(&one, 4).f("overall"));
    assert_eq!(sc(&two, 4).f("trill1h"), 0.);
    // Anchor: one column every other row around the other three; an even roll is not
    let anchor: Vec<Note> = (0..600usize).map(|i| (1000 + 80 * i as i64, if i % 2 == 0 { 1 } else { [0, 2, 3][(i / 2) % 3] }, None)).collect();
    let roll: Vec<Note> = (0..600).map(|i| (1000 + 80 * i, (i % 4) as usize, None)).collect();
    assert!(sc(&anchor, 4).f("anchor") > 0.9 * sc(&anchor, 4).f("overall"));
    assert_eq!(sc(&roll, 4).f("anchor"), 0.);
}

#[test]
fn tech_card() {
    // tech inside the dump passage: Dump with a Tech tag; Technical, Pattern/Rhythm Tech never rows; no part twice
    let r = res(&dump(&[40, 40, 40, 60, 60], 900, &DUMP_COLS), 4);
    let entries = card(&r);
    let n: Vec<String> = entries.iter().map(name_of).collect();
    let tagged = |e: &Val| matches!(e, Val::Dict(d) if matches!(d.get("tags"), Some(Val::Tuple(t)) | Some(Val::List(t)) if t.iter().any(|x| matches!(x, Val::Str(s) if s == "Tech"))));
    assert!(n[0] == "Dump" && tagged(&entries[0]), "{n:?}");
    assert!(!n.iter().any(|x| ["Technical", "Pattern Tech", "Rhythm Tech"].contains(&x.as_str())));
    let mut parts: Vec<String> = entries.iter().flat_map(parts_of).collect();
    let all = parts.len();
    parts.sort();
    parts.dedup();
    assert_eq!(parts.len(), all);
    let Some(Val::List(places)) = r.get("tech_where") else { panic!() };
    let Val::Dict(first) = &places[0] else { panic!() };
    assert!(first.f("rhythm") > 0.9);
    // tech in one half, harder plain dump in the other: Dump keeps its entry, no Tech Dump beside it
    let mut half = dump(&[60], 400, &DUMP_COLS);
    half.extend(dump(&[40, 40, 40, 60, 60], 300, &DUMP_COLS).into_iter().map(|n| (n.0 + 30000, n.1, n.2)));
    let n = names(&half, 4);
    assert!(!(n.iter().any(|x| x == "Dump") && n.iter().any(|x| x == "Tech Dump")), "{n:?}");
}

#[test]
fn interleaved_bracket_is_harder_than_a_plain_bracket() {
    // user 2026-10-06: "they get rated the same as regular brackets but they constantly alternate fingers"
    let inter = rows(&[&[1, 5], &[0, 2, 4, 6]], 110, 800);
    let plain = rows(&[&[2, 4], &[0, 1, 5, 6]], 110, 800);
    assert!(sc(&inter, 7).f("overall") > 1.1 * sc(&plain, 7).f("overall"));
}

// ---- whole-chart Tech qualification ----

fn profile_of(c: &Chart, rate: f64) -> [f64; 3] {
    let prm = standard_params();
    let r = compute(c, rate, true, &prm).unwrap();
    let t = r.dict("tech_profile").unwrap();
    [t.f("technical"), t.f("patterntech"), t.f("rhythmtech")]
}

#[test]
fn constant_global_pulse_with_skipped_hand_strokes_is_not_rhythm_tech() {
    for rate in [0.83, 1., 1.24] {
        for offset in [1000., 61037.] {
            let c = rice((0..400).map(|i| (offset + 80. * i as f64, [0, 4, 5, 1, 6][i % 5])), 7, 8.);
            assert_eq!(profile_of(&c, rate)[2], 0.);
        }
    }
}

#[test]
fn irregular_five_gap_control_remains_technical() {
    let mut t = 1000.;
    let notes: Vec<(f64, u8)> = (0..400usize).map(|i| {
        t += [60., 93., 47., 111., 75.][i % 5];
        (t, (i % 4) as u8)
    }).collect();
    assert!(profile_of(&rice(notes, 4, 8.), 1.)[2] > 0.9);
}

#[test]
fn regular_inserted_jacks_retain_pattern_evidence() {
    let pattern: [[u8; 2]; 5] = [[0, 1], [4, 5], [4, 6], [1, 2], [5, 6]];
    let c = rice((0..400).flat_map(|i| pattern[i % 5].map(|c| (1000. + 40. * i as f64, c))), 7, 8.);
    assert_eq!(profile_of(&c, 1.), [1., 1., 0.]);
}

#[test]
fn a_one_note_chart_carries_the_structure_stamp() {
    // The library counts a chart analysed when its nps.version is current; a 1-note chart had none and was analysed forever.
    let data = osu(&[(1000, 0, None)], 7, 3, false, &[DEFAULT_TIMING.to_string()]);
    let out = ms_calc::features::chart_features(&data, &[1.], &standard_params()).unwrap();
    let nps = out[0].1.dict("nps").expect("nps");
    assert_eq!(nps.get("version").map(Val::f), Some(ms_calc::structure::STRUCTURE_VERSION as f64));
}

#[test]
fn an_ln_type_names_the_ln_entry_instead_of_a_second_rating() {
    // Rolling holds read "LN 4.8 · LN General 4.1" before (a family total beside its type): one LN row, named by its type.
    let holds: Vec<Note> = (0..400i64).map(|i| (1000 + 200 * i, (i % 7) as usize, Some(1000 + 200 * i + 150 + 40 * (i % 3)))).collect();
    let n = names(&holds, 7);
    assert!(n.first().is_some_and(|x| x.starts_with("LN ")) && n.iter().filter(|x| x.starts_with("LN")).count() == 1, "{n:?}");
}

#[test]
fn a_chart_row_stores_the_ln_types() {
    // Stats and skill picks read a chart's LN types from its row's `sk`; without them every LN type counted 0 charts.
    let holds: Vec<Note> = (0..400i64).map(|i| (1000 + 200 * i, (i % 7) as usize, Some(1000 + 200 * i + 150 + 40 * (i % 3)))).collect();
    let data = osu(&holds, 7, 3, false, &[DEFAULT_TIMING.to_string()]);
    let out = ms_calc::features::chart_features(&data, &[1.], &standard_params()).unwrap();
    let sk = out[0].1.dict("sk").expect("sk");
    assert!(sk.get("ln").is_some_and(|v| v.f() > 0.) && sk.get("ln_release").is_some(), "{:?}", sk.get("ln"));
}


#[test]
fn sv_lifting_the_rating_over_its_square_root_reads_as_memorization() {
    let res = |with: f64, without: f64| {
        let mut sc = ms_calc::val::Dict::new();
        sc.set("overall", with);
        let mut r = ms_calc::val::Dict::new();
        r.set("scores", ms_calc::val::Val::Dict(sc));
        r.set("no_sv_overall", without);
        r
    };
    assert!(ms_calc::card::memorized(&res(11.3, 6.8)), "Bring Our Ignition Back [suppression vip] 1.73");
    assert!(!ms_calc::card::memorized(&res(9.24, 6.38)), "Check this out [Jacks rains from above !] 1.13: predictable rhythm");
    assert!(ms_calc::card::memorized(&res(9.23, 6.27)), "Carry me away [7K SV Challenge] 1.18: the 4K diff's SV");
    assert!(!ms_calc::card::memorized(&res(9.36, 0.0)), "no SV pass");
}

#[test]
fn the_families_correction_fades_to_the_fitted_top_constant() {
    // REFORM Eta (under 4K's top) kept ×1.15 while Theta (over it) got ×1.0 and rated under Eta (user 2026-11-15)
    let l = ms_calc::flow::LEVEL;
    let model = serde_json::json!({"columns": [0], "low": [-10.0], "high": [10.0], "mean": [0.0], "sd": [1.0], "coeff": [0.2],
                                   "top": 1.3, "fade": 0.1, "top_shift": 0.05});
    let at = |level: f64| { let mut row = vec![1.0; l + 1]; row[l] = level; ms_calc::model::joint_shift(&model, None, 7., &row) };
    assert!((at(1.0) - 0.2).abs() < 1e-12, "under the band: the chart's own correction");
    assert!((at(1.5) - 0.05).abs() < 1e-12, "over the top: the fitted constant");
    assert!((at(1.25) - 0.125).abs() < 1e-12, "half way: half each");
}

#[test]
fn slow_half_beat_rehits_are_not_minijacks() {
    // KORO-KO-LOID / DUN DUN (2026-11-16): re-hits at ~235 and ~171 ms read Minijacks first; at ~100 ms it is one
    // 1/4 rice at 1000 + i·step ms with one repeated column per bar; the 1/2 version's re-hits are 2·step apart
    let pattern = |step: f64| rice((0..600).map(move |i| (1000. + i as f64 * step, [0u8, 2, 4, 6, 6, 1, 3, 5, 0, 4][i % 10])), 7, 8.);
    let (slow, fast) = (run(&pattern(171.), 1.), run(&pattern(100.), 1.));
    assert!(score(&slow, "minijack") < 0.05 * score(&slow, "overall"), "slow minijack {} of {}", score(&slow, "minijack"), score(&slow, "overall"));
    assert!(score(&fast, "minijack") > 0.3 * score(&fast, "overall"), "fast minijack {} of {}", score(&fast, "minijack"), score(&fast, "overall"));
}
