//! skill_practice: the keymode-specific Skills taxonomy. Parent selections mean the whole family; selecting a child
//! narrows it; separate selections remain a union. Views of chart demand, not extra strain charges or fitted
//! coefficients. A selection is a list of signed keys: "!" means excluded.
use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;

#[derive(Clone, Debug)]
pub struct Skill {
    pub key: String,
    pub name: &'static str,
    pub members: Vec<&'static str>,
    pub children: Vec<Skill>,
    pub tip: &'static str,
}

/// One keymode's tree from the skill table (ms_calc::taxonomy): each family label a parent whose members are its rows, each
/// row with a child key a child of its own.
/// Vibro and Mash are rows of their own, as on the card (user 2026-11-14: "add vibro and mash here").
fn tree_of(keys: usize) -> Vec<Skill> {
    use ms_calc::taxonomy::{family, measured, of, FAMILIES};
    use ms_calc::skills::Sk;
    let on = |r: &&ms_calc::taxonomy::Row| (r.keys.0..=r.keys.1).contains(&keys) && ms_calc::taxonomy::shown(r.sk) && r.sk != Sk::vibro;
    let mut out: Vec<Skill> = FAMILIES.iter().filter_map(|&(key, name, _, tip)| {
        let rows: Vec<&ms_calc::taxonomy::Row> = family(key).filter(on).collect();
        (!rows.is_empty()).then(|| Skill {
            key: key.to_string(), name, tip, members: rows.iter().map(|r| r.sk.name()).collect(),
            children: rows.iter().filter_map(|r| Some(Skill { key: format!("{key}/{}", r.child?), name: r.name, members: vec![r.sk.name()], children: Vec::new(), tip: r.tip })).collect(),
        })
    }).collect();
    for sk in [Sk::vibro, Sk::mash].into_iter().filter(|&s| measured(s, keys)) {
        let r = of(sk);
        out.push(Skill { key: sk.name().to_string(), name: r.name, members: vec![sk.name()], children: Vec::new(), tip: r.tip });
    }
    out
}

struct Trees {
    four: Vec<Skill>,
    wide: Vec<Skill>,
    all: Vec<Skill>, // every node of both trees, 4K's order first, each key once
}

fn trees() -> &'static Trees {
    static T: OnceLock<Trees> = OnceLock::new();
    T.get_or_init(|| {
        let (four, wide) = (tree_of(4), tree_of(7));
        // A family in both trees with different children (Stream, Trills) holds the union, so a selection made on one
        // keymode keeps its meaning on the other.
        let mut all: Vec<Skill> = Vec::new();
        for tree in [&four, &wide] {
            for parent in tree {
                for node in std::iter::once(parent).chain(&parent.children) {
                    match all.iter_mut().find(|n| n.key == node.key) {
                        Some(n) => {
                            n.members.extend(node.members.iter().filter(|m| !n.members.contains(m)).copied().collect::<Vec<_>>());
                            n.children.extend(node.children.iter().filter(|c| !n.children.iter().any(|x| x.key == c.key)).cloned().collect::<Vec<_>>());
                        }
                        None => all.push(node.clone()),
                    }
                }
            }
        }
        Trees { four, wide, all }
    })
}

/// The Skills tab's "Inverse mod" (user 2026-11-20, R10): any chart played with lazer's Invert at the player's level, offered
/// with the mod on. A dimension of every keymode after the pattern tree; a chart counts as it only when rated under Invert
/// (its features' "invert"). Separate from LN Inverse (charts written as inverse).
pub const INVERT_MOD: &str = "invert_mod";

fn invert_node() -> &'static Skill {
    static N: OnceLock<Skill> = OnceLock::new();
    N.get_or_init(|| Skill { key: INVERT_MOD.to_string(), name: "Inverse mod", members: vec![INVERT_MOD], children: Vec::new(),
                             tip: "Any map at your level, played with osu!lazer's Invert mod (every note a hold, the gaps between them the holds). Not LN Inverse: those maps are written that way." })
}

pub fn tree(keys: i64) -> &'static [Skill] {
    if keys == 4 { &trees().four } else { &trees().wide }
}

/// The tree's nodes, parents before their children.
pub fn dimensions(keys: i64) -> Vec<&'static Skill> {
    tree(keys).iter().flat_map(|p| std::iter::once(p).chain(&p.children)).chain(std::iter::once(invert_node())).collect()
}

pub fn node(key: &str) -> Option<&'static Skill> {
    trees().all.iter().find(|n| n.key == key).or_else(|| (key == INVERT_MOD).then(invert_node))
}

pub fn name(key: &str) -> &'static str {
    node(key).map_or("", |n| n.name)
}

/// The strongest of a dimension's members.
pub fn member_value<S: AsRef<str>>(f: &ms_calc::val::Dict, members: &[S]) -> f64 {
    let sk = f.dict("sk");
    members.iter().filter_map(|m| if m.as_ref() == INVERT_MOD { Some(f.fget("invert", 0.)) } else { Some(sk?.get(m.as_ref())?.f().max(0.)) }).fold(0f64, f64::max)
}

/// Per skill series (4K, 5K–10K): the median share of the map it is present in (`ms_calc::card::presence`) over the charts
/// it counts on (≥ SHOW of the top family; 53,449 local charts at 1.0×, 2026-11-23; a tree under 200 charts takes both's).
/// A practice offer for a skill needs at least that much of it (user 2026-11-23: Vibro offered on BanYa - Moonlight with
/// vibro in 5 % of the map, "minimum 30-40 of that skill throughout the map"; one flat share would leave Jumptrill, Shield,
/// LN Tech and the other short-burst skills nothing: their median is 0.5–9 %).
const PRESENCE_FLOOR: [(&str, f64, f64); 29] = [
    ("stream", 0.191, 0.476), ("jumpstream", 0.400, 0.399), ("handstream", 0.208, 0.208), ("jumptrill", 0.068, 0.073), ("splittrill", 0.089, 0.089),
    ("jackspeed", 0.163, 0.164), ("chordjack", 0.256, 0.137), ("minijack", 0.073, 0.081), ("longjack", 0.128, 0.131), ("vibro", 0.258, 0.143),
    ("ln", 0.350, 0.547), ("ln_general", 0.289, 0.363), ("ln_tech", 0.005, 0.004), ("ln_inverse", 0.029, 0.022), ("ln_release", 0.055, 0.068),
    ("shield", 0.069, 0.040), ("mash", 0.065, 0.104), ("chordstream", 0.399, 0.399), ("bracket", 0.238, 0.238), ("trill1h", 0.090, 0.101),
    ("anchor", 0.105, 0.122), ("dump", 0.117, 0.117), ("quadstream", 0.113, 0.153), ("sv", 0.163, 0.136), ("sv_fast", 0.088, 0.074),
    ("sv_slow", 0.068, 0.068), ("sv_accel", 0.060, 0.055), ("sv_stutter", 0.028, 0.028), ("sv_brake", 0.081, 0.086),
];

/// Whether a dimension (its `members`) covers enough of the chart to be practised on it: any member at its `PRESENCE_FLOOR`.
/// Charts analysed before `presence` existed, and members without a floor (Technical, Inverse mod, Stamina), pass.
pub fn present<S: AsRef<str>>(f: &ms_calc::val::Dict, members: &[S]) -> bool {
    let (Some(p), t) = (f.dict("presence"), tree_index(f.get("keys").map_or(7, |k| k.f() as i64))) else { return true };
    let floors: Vec<(f64, f64)> = members.iter().filter_map(|m| Some((PRESENCE_FLOOR.iter().find(|x| x.0 == m.as_ref())?, p.get(m.as_ref())?.f()))).map(|(x, v)| (if t == 0 { x.1 } else { x.2 }, v)).collect();
    floors.is_empty() || floors.iter().any(|(floor, v)| v >= floor)
}

/// skill_practice.strengths and practice_strengths of one chart-rate: (key, raw, practice) per dimension.
fn strengths(f: &ms_calc::val::Dict) -> Vec<(&'static str, f64, f64)> {
    let keys = f.get("keys").map_or(7, |k| k.f() as i64);
    let profile = f.dict("tech_profile");
    dimensions(keys).into_iter().map(|node| {
        // A chart rated under Invert counts only as Inverse mod: its holds are the mod's, not the map's LN.
        let raw = if (node.key == INVERT_MOD) == (f.fget("invert", 0.) > 0.) { member_value(f, &node.members) } else { 0. };
        // Technical practice needs actual technical character, not just an awkward local peak in a smooth chart.
        let leaf = node.key.rsplit('/').next().unwrap_or("");
        let technical = node.key.split('/').next() == Some("technical");
        let practice = profile.and_then(|p| p.get(leaf)).filter(|_| technical).map_or(raw, |v| raw.min(v.f().max(0.).sqrt()));
        (node.key.as_str(), raw, practice)
    }).collect()
}

/// A value against the chart's strongest card family (ms_calc::card: Technical and Stamina are tags there, not families), the
/// card's rule for "counts as X" (plan 2026-11-12; a population percentile per skill before).
pub fn relative(f: &ms_calc::val::Dict, value: f64) -> f64 {
    let keys = f.get("keys").map_or(7, |k| k.f() as i64);
    let top = tree(keys).iter().filter(|n| !matches!(n.key.as_str(), "technical" | "stamina")).map(|n| member_value(f, &n.members)).fold(0., f64::max);
    if top > 0. { (value / top).min(1.) } else { 0. }
}

/// Per dimension of the chart's keymode tree: (key, its share, its standing, the raw share's standing), standing = `relative`;
/// a technical dimension read at its practice value (actual technical character, not an awkward local peak); avoidance reads
/// the raw one (a material forbidden passage stays forbidden).
pub fn standing(f: &ms_calc::val::Dict) -> Vec<(&'static str, f64, f64, f64)> {
    // Inverse mod's value is the chart's Invert flag, not a rating beside the others: a chart under Invert stands wholly as
    // it (read against its strongest skill it stood at 1/8 and never counted: no Invert map reached the list, user 2026-11-21)
    strengths(f).into_iter().map(|(key, raw, practice)| if key == INVERT_MOD { (key, raw, raw.min(1.), raw.min(1.)) } else { (key, raw, relative(f, practice.min(raw)), relative(f, raw)) }).collect()
}

/// The standing a skill needs to count on a chart: the card's SHOW.
pub fn cut() -> f64 {
    ms_calc::card::SHOW
}

/// The dimensions a chart counts as (percentile ≥ `at`; skills::cut for "demanded").
pub fn counted_at(f: &ms_calc::val::Dict, at: f64) -> Vec<&'static str> {
    standing(f).into_iter().filter(|v| v.2 >= at).map(|v| v.0).collect()
}

/// The skills a chart counts as.
pub fn demanded(f: &ms_calc::val::Dict) -> Vec<&'static str> {
    counted_at(f, cut())
}

/// Per dimension of a tree, a chart's (practice, raw) standing (Tree order).
pub fn percentiles(f: &ms_calc::val::Dict) -> Vec<(f64, f64)> {
    standing(f).into_iter().map(|v| (v.2, v.3)).collect()
}

/// match(f)[1]: the top-level skills a chart demands.
pub fn matched_families(f: &ms_calc::val::Dict) -> Vec<&'static str> {
    demanded(f).into_iter().filter(|k| !k.contains('/')).collect()
}

/// session_skill: the session form skill of a Stats group.
pub fn session_skill(key: &str, keys: i64) -> Option<&'static str> {
    dimensions(keys).into_iter().find(|n| n.key == key).and_then(|n| n.members.first().copied())
}

/// dimensions() of 4K and of wider keymodes as [(key, members)], for FeatStore's match.
pub fn feat_trees() -> Vec<Vec<(String, Vec<String>)>> {
    [4, 7].iter().map(|&k| dimensions(k).iter().map(|n| (n.key.clone(), n.members.iter().map(|m| m.to_string()).collect())).collect()).collect()
}

/// Saved keys of older trees → their place now. Exclusions keep their "!".
const LEGACY: [(&str, &[&str]); 17] = [
    ("rice", &["stream", "jumpstream", "handstream"]),
    ("chords", &["jumpstream", "handstream", "chordstream"]),
    ("jack", &["jackspeed"]),
    ("trill", &["trills", "chordstream/bracket"]),
    ("jumpstream/jumptrill", &["trills/jumptrill"]),
    ("chordstream/jumptrill", &["trills/jumptrill"]),
    ("jumpstream/splittrill", &["trills/splittrill"]),
    // 2026-11-02 regroup: Delay merged into Stream; 1H Trill, Jumptrill and Split Trill under Trills; Bracket under Chordstream.
    ("delay", &["stream"]),
    ("delay/stream", &["stream"]),
    ("delay/anchor", &["stream/anchor"]),
    ("delay/trill1h", &["trills/trill1h"]),
    ("stream/trill1h", &["trills/trill1h"]),
    ("bracket", &["chordstream/bracket"]),
    ("jumptrill", &["trills/jumptrill"]),
    ("splittrill", &["trills/splittrill"]),
    // 2026-11-04 (a player): Hybrid LN deleted; its closest skill is LN Tech.
    ("ln/hybrid", &["ln/tech"]),
    // 2026-11-14: Vibro its own row
    ("jackspeed/vibro", &["vibro"]),
];

/// A saved key's current keys (settings keep weights and avoid levels under these too).
pub fn migrate(key: &str) -> Vec<&str> {
    LEGACY.iter().find(|l| l.0 == key).map_or_else(|| vec![key], |l| l.1.to_vec())
}

/// The skill trees' scopes: 4K and 5K–10K pick skills apart (user 2026-11-15: "vibro checked only for 4k"). A token
/// without a scope is picked on both; `4k:vibro` on 4K only.
pub const SCOPES: [&str; 2] = ["4k:", "wide:"];

/// The tree a keymode's charts use (`SCOPES`, `tree`).
pub fn tree_index(keys: i64) -> usize {
    usize::from(keys != 4)
}

/// One tree's choices, canonical and unscoped.
pub fn for_tree(selected: &[String], t: usize) -> Vec<String> {
    let mine: Vec<String> = selected.iter().filter_map(|k| match k.strip_prefix(SCOPES[t]) {
        Some(k) => Some(k.to_string()),
        None => (!SCOPES.iter().any(|s| k.starts_with(s))).then(|| k.clone()),
    }).collect();
    normalize_plain(&mine)
}

/// Skills picked in the other tree only: `keys`' tree takes no part (an empty tree would match every chart).
pub fn left_out(selected: &[String], keys: i64) -> bool {
    let picked = |t: usize| for_tree(selected, t).iter().any(|k| !k.starts_with('!'));
    !picked(tree_index(keys)) && picked(1 - tree_index(keys))
}

/// Both trees' choices as one list: what both share unscoped, the rest under its tree's scope.
fn join(views: [Vec<String>; 2]) -> Vec<String> {
    let shared: Vec<String> = views[0].iter().filter(|k| views[1].contains(k)).cloned().collect();
    let own = |t: usize| views[t].iter().filter(|k| !shared.contains(k)).map(|k| format!("{}{k}", SCOPES[t])).collect::<Vec<_>>();
    shared.iter().cloned().chain(own(0)).chain(own(1)).collect()
}

/// `selected` with tree `t`'s choices replaced by `view`.
pub fn with_tree(selected: &[String], t: usize, view: Vec<String>) -> Vec<String> {
    let mut views = [for_tree(selected, 0), for_tree(selected, 1)];
    views[t] = normalize_plain(&view);
    join(views)
}

/// Canonical signed choices of both trees (`SCOPES`).
pub fn normalize(selected: &[String]) -> Vec<String> {
    join([for_tree(selected, 0), for_tree(selected, 1)])
}

/// The included skills of either tree, once each.
fn included(selected: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for k in for_tree(selected, 0).into_iter().chain(for_tree(selected, 1)) {
        if !k.starts_with('!') && !out.contains(&k) {
            out.push(k);
        }
    }
    out
}

/// Canonical signed choices of one tree. Opposite child overrides survive; positive-only preferences migrate.
fn normalize_plain(selected: &[String]) -> Vec<String> {
    let mut states: HashMap<String, i8> = HashMap::new();
    for token in selected {
        let (negative, key) = token.strip_prefix('!').map_or((false, token.as_str()), |k| (true, k));
        for k in migrate(key) {
            if node(k).is_some() {
                // An explicit exclusion wins conflicting restored preferences.
                let at = states.entry(k.to_string()).or_insert(1);
                *at = (*at).min(if negative { -1 } else { 1 });
            }
        }
    }
    // Inherited exceptions the same way as a live child click: keeping !parent + child would display an included
    // child while the match filter still rejected its whole family.
    for n in &trees().all {
        if let Some(&inherited) = states.get(&n.key) {
            // Only an excluded parent: an included one keeps its own members (plain Stream) beside an excluded child.
            if inherited < 0 && !n.children.is_empty() && n.children.iter().any(|c| states.get(&c.key) == Some(&-inherited)) {
                for child in &n.children {
                    states.entry(child.key.clone()).or_insert(inherited);
                }
                states.remove(&n.key);
            }
        }
    }
    trees().all.iter().chain(std::iter::once(invert_node())).filter(|n| {
        states.get(&n.key).is_some_and(|s| !n.key.contains('/') || states.get(n.key.split('/').next().unwrap()) != Some(s))
    }).map(|n| format!("{}{}", if states[&n.key] < 0 { "!" } else { "" }, n.key)).collect()
}

/// A tree view's (`for_tree`) state of `key`.
pub fn state(selected: &[String], key: &str) -> i8 {
    let values = normalize_plain(selected);
    let has = |k: String| values.contains(&k);
    if has(format!("!{key}")) {
        return -1;
    }
    if has(key.to_string()) {
        return 1;
    }
    if let Some((parent, _)) = key.split_once('/') {
        return if has(format!("!{parent}")) { -1 } else if has(parent.to_string()) { 1 } else { 0 };
    }
    0
}

pub fn mixed(selected: &[String], key: &str) -> bool {
    let Some(n) = node(key).filter(|n| !n.children.is_empty()) else { return false };
    let states: BTreeSet<i8> = n.children.iter().map(|c| state(selected, &c.key)).collect();
    states.len() > 1 || !states.contains(&state(selected, key))
}

/// Parent operates on the whole family; a child can override or narrow it.
pub fn set_state(selected: &[String], key: &str, new: i8) -> Vec<String> {
    if node(key).is_none() || !(-1..=1).contains(&new) {
        return normalize_plain(selected);
    }
    let mut values: BTreeSet<String> = normalize_plain(selected).into_iter().collect();
    let as_list = |v: &BTreeSet<String>| v.iter().cloned().collect::<Vec<_>>();
    if let Some((parent, _)) = key.split_once('/') {
        // Expand inherited state before editing a child: neutral really means untargeted, not re-included by its parent.
        // An included family minus one type stays the family ("Stream" ✓ + "Anchors" ✕ kept plain stream; expanded, it
        // asked for no stream at all on 7K, user 2026-11-09).
        let keep = state(&as_list(&values), parent) == 1 && new == -1;
        if !keep && state(&as_list(&values), parent) != 0 {
            for child in &node(parent).unwrap().children {
                let s = state(&as_list(&values), &child.key);
                if s != 0 {
                    values.insert(format!("{}{}", if s < 0 { "!" } else { "" }, child.key));
                }
            }
            values.remove(parent);
            values.remove(&format!("!{parent}"));
        }
    } else {
        let prefix = format!("{key}/");
        values.retain(|v| !v.trim_start_matches('!').starts_with(&prefix));
    }
    values.remove(key);
    values.remove(&format!("!{key}"));
    if new != 0 {
        values.insert(format!("{}{key}", if new < 0 { "!" } else { "" }));
    }
    normalize_plain(&as_list(&values))
}

/// none → ✓ → ✕ → none
pub fn cycle(selected: &[String], key: &str) -> Vec<String> {
    let current = if mixed(selected, key) { 0 } else { state(selected, key) };
    set_state(selected, key, match current { 0 => 1, 1 => -1, _ => 0 })
}

pub fn label(selected: &[String]) -> String {
    let keys: Vec<String> = for_tree(selected, 0).into_iter().chain(for_tree(selected, 1)).collect();
    let mut positive: Vec<&str> = keys.iter().filter(|k| !k.starts_with('!')).map(|k| name(k)).collect();
    let mut negative: Vec<&str> = keys.iter().filter_map(|k| k.strip_prefix('!')).map(name).collect();
    let once = |v: &mut Vec<&str>| {
        let mut seen = BTreeSet::new();
        v.retain(|x| seen.insert(*x));
    };
    once(&mut positive);
    once(&mut negative);
    let text = if positive.is_empty() { "Any".to_string() } else { positive.join(" + ") };
    if negative.is_empty() { text } else { format!("{text} · exclude {}", negative.join(", ")) }
}

/// The avoid steps (saved codes) and their names. A map is out when the avoided skill's percentile reaches the step's:
/// "A lot of it" = counts (skills::cut), "Led by it" halfway from there to the top, "Any of it" half the cut.
pub const AVOID: [(f64, &str); 3] = [(0.9, "Led by it"), (0.6, "A lot of it"), (0.3, "Any of it")];

/// The percentile an avoid step (saved code) keeps a map under.
pub fn avoid_percentile(hold: f64) -> f64 {
    let c = cut();
    if hold >= 0.9 { (1. + c) / 2. } else if hold >= 0.6 { c } else { c / 2. }
}

/// The sliders that change which maps are in the list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tuning {
    pub avoid: HashMap<String, f64>, // avoided skill: see AVOID
    pub other: f64,                  // slider of maps with no included skill; 0 keeps only included skills
    pub by_count: bool,              // shares follow each skill's map counts (`choices::mix_shares`), as keymodes can
    pub on_top: bool,                // a skill's share comes on top of its maps' place among the other maps (not Invert)
}

impl Tuning {
    pub fn hold(&self, key: &str) -> f64 {
        self.avoid.get(key).copied().unwrap_or(0.6)
    }
}

/// Each slot's share of the list: [(skill or "" for other maps, slider, its maps here)] mixed by `choices::mix_shares`. On top
/// (user 2026-11-28: chordjack at 5 % gave fewer chordjack maps than none ticked, its maps leaving the other maps): the other
/// maps' share is dealt over every map, so each ticked skill also keeps its maps' part of it. The Inverse mod is a way to play
/// any chart, not a kind of map: it gets no part.
pub fn shares(entries: &[(String, f64, usize)], t: &Tuning) -> std::collections::BTreeMap<String, f64> {
    let mut out = crate::choices::mix_shares(entries, t.by_count);
    let Some(rest) = out.get("").copied().filter(|_| t.on_top) else { return out };
    let counted = |k: &str| k != INVERT_MOD;
    let maps: usize = entries.iter().filter(|e| counted(&e.0)).map(|e| e.2).sum();
    if maps == 0 {
        return out;
    }
    for e in entries.iter().filter(|e| counted(&e.0)) {
        let part = rest * e.2 as f64 / maps as f64;
        *out.get_mut(&e.0).unwrap() += if e.0.is_empty() { part - rest } else { part };
    }
    out
}

/// {included skill: slider, "": other maps' slider} (the share inputs of `choices::mix_shares`); None for Any.
pub fn sliders(selected: &[String], weights: &HashMap<String, f64>, other: f64) -> Option<Vec<(String, f64)>> {
    let mut out: Vec<(String, f64)> = included(selected).into_iter().map(|k| { let w = weights.get(&k).copied().unwrap_or(1.); (k, w) }).collect();
    if other > 0. && !out.is_empty() {
        out.push((String::new(), other));
    }
    (out.len() > 1).then_some(out) // Any or one skill alone: nothing to mix
}

/// [Vibro, Mash] picked: charts led by one are offered only to a Skills playlist that picks it (user 2026-11-14: "not a
/// real map … unless you want to play the mash skill"); per tree (`for_tree`).
pub fn wants_special(selected: &[String], t: usize) -> [bool; 2] {
    let keys = for_tree(selected, t);
    ["vibro", "mash"].map(|s| keys.iter().any(|k| k == s))
}

#[cfg(test)]
mod tests {
    #[test]
    fn on_top_a_skill_keeps_its_part_of_the_other_maps() {
        let e = |k: &str, w: f64, n: usize| (k.to_string(), w, n);
        let entries = [e("chordjack", 0.05, 100), e(INVERT_MOD, 0.05, 50), e("", 0.9, 900)];
        let off = shares(&entries, &Tuning::default());
        let on = shares(&entries, &Tuning { on_top: true, ..Tuning::default() });
        assert!((off["chordjack"] - 0.05).abs() < 1e-12 && (off[""] - 0.9).abs() < 1e-12);
        assert!((on["chordjack"] - (0.05 + 0.9 * 0.1)).abs() < 1e-12, "{on:?}");
        assert!((on[""] - 0.9 * 0.9).abs() < 1e-12 && on[INVERT_MOD] == off[INVERT_MOD]);
        assert!((on.values().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    use super::*;

    fn v(x: &[&str]) -> Vec<String> {
        x.iter().map(|s| s.to_string()).collect()
    }

    /// One rule for every skill, the card's: a skill counts at SHOW of the chart's strongest family (Technical aside).
    #[test]
    fn a_tree_with_nothing_picked_is_left_out_while_the_other_has_picks() {
        let four = vec!["4k:vibro".to_string()];
        assert!(!left_out(&four, 4) && left_out(&four, 7) && left_out(&four, 10));
        assert!(!left_out(&[], 7) && !left_out(&["vibro".to_string()], 7));
    }

    #[test]
    fn each_tree_picks_its_own_skills() {
        let both = normalize(&v(&["vibro", "stream"]));
        assert_eq!(normalize(&both), both, "unscoped picks stay as they were");
        let four = with_tree(&both, 1, set_state(&for_tree(&both, 1), "vibro", 0));
        assert_eq!(for_tree(&four, 0), for_tree(&both, 0));
        assert!(for_tree(&four, 0).contains(&"vibro".to_string()) && !for_tree(&four, 1).contains(&"vibro".to_string()));
        assert!(four.contains(&"4k:vibro".to_string()) && four.contains(&"stream".to_string()), "{four:?}");
        assert_eq!(normalize(&four), four);
        assert!(wants_special(&four, 0)[0] && !wants_special(&four, 1)[0]);
        assert_eq!(sliders(&four, &HashMap::new(), 1.).unwrap().len(), 3, "vibro, stream, other");
    }

    #[test]
    fn a_skill_counts_against_the_charts_top_family() {
        let mut sk = ms_calc::val::Dict::new();
        for (k, v) in [("stream", 1.), ("jumptrill", 0.35), ("ln", 0.2), ("technical", 3.)] {
            sk.set(k, v);
        }
        let mut f = ms_calc::val::Dict::new();
        f.set("keys", 7i64);
        f.set("sk", ms_calc::val::Val::Dict(sk));
        let d = demanded(&f);
        assert!(d.contains(&"stream") && d.contains(&"trills") && !d.contains(&"ln"), "{d:?}");
        assert_eq!(relative(&f, 3.), 1.);
    }

    #[test]
    fn a_skill_is_practised_only_where_it_covers_the_map() {
        let mut f = ms_calc::val::Dict::new();
        f.set("keys", 4i64);
        assert!(present(&f, &["vibro"]), "analysed before presence");
        let mut p = ms_calc::val::Dict::new();
        p.set("vibro", 0.051); // BanYa - Moonlight 1.1×: 4.5 s of vibro in 82
        p.set("jumpstream", 0.45);
        p.set("stream", 0.3); // 4K's median .191, 5K–10K's .476
        f.set("presence", ms_calc::val::Val::Dict(p));
        assert!(!present(&f, &["vibro"]) && present(&f, &["jumpstream"]) && present(&f, &["technical"]));
        assert!(present(&f, &["vibro", "jumpstream"]) && present(&f, &["stream"]), "a dimension passes on any member");
        f.set("keys", 7i64);
        assert!(!present(&f, &["stream"]), "5K–10K reads its own floor");
    }

    #[test]
    fn a_chart_under_invert_counts_only_as_inverse_mod() {
        let mut sk = ms_calc::val::Dict::new();
        sk.set("stream", 8.); // ratings on the skill scale: the flag must not be read against them
        sk.set("ln", 6.4);
        let mut f = ms_calc::val::Dict::new();
        f.set("keys", 7i64);
        f.set("sk", ms_calc::val::Val::Dict(sk));
        assert!(!demanded(&f).contains(&INVERT_MOD) && demanded(&f).contains(&"stream"));
        f.set("invert", 1.);
        assert_eq!(demanded(&f), vec![INVERT_MOD]);
        assert_eq!(normalize(&[INVERT_MOD.to_string(), "stream".to_string()]), vec!["stream".to_string(), INVERT_MOD.to_string()], "a pick that stays picked");
    }

    /// consts.json's fit families are the skill table's `fit` column (P3 generates them from it).
    #[test]
    fn the_fit_families_are_the_tables() {
        let c: serde_json::Value = serde_json::from_str(include_str!("consts.json")).unwrap();
        let set = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<BTreeSet<_>>();
        let consts: Vec<(String, BTreeSet<String>)> = c["members"].as_array().unwrap().iter().map(|m| (m[0].as_str().unwrap().to_string(), set(&m[1]))).collect();
        let table: Vec<(String, BTreeSet<String>)> = ms_calc::taxonomy::fit_groups().into_iter().map(|(k, m)| (k.to_string(), m.iter().map(|s| s.name().to_string()).collect())).collect();
        assert_eq!(consts.iter().cloned().collect::<HashMap<_, _>>(), table.into_iter().collect::<HashMap<_, _>>());
    }

    #[test]
    fn a_signed_cycle_covers_the_children_and_their_exceptions() {
        let sv = node("sv").unwrap();
        let on = cycle(&[], "sv");
        let off = cycle(&on, "sv");
        assert_eq!((on.clone(), off.clone()), (v(&["sv"]), v(&["!sv"])));
        for child in &sv.children {
            assert_eq!((state(&on, &child.key), state(&off, &child.key)), (1, -1));
        }
        assert!(cycle(&off, "sv").is_empty());
        let excepted = cycle(&v(&["ln"]), "ln/inverse");
        assert_eq!((state(&excepted, "ln/inverse"), state(&excepted, "ln/release")), (-1, 1));
        assert!(mixed(&excepted, "ln"));
        let neutral = cycle(&excepted, "ln/inverse");
        assert_eq!((state(&neutral, "ln/inverse"), state(&neutral, "ln/release")), (0, 1));
        assert_eq!(cycle(&neutral, "ln"), v(&["ln"]));
        assert!(label(&v(&["!sv"])).contains("exclude SV"));
    }

    #[test]
    fn a_family_minus_one_type_keeps_the_family() {
        let s = cycle(&cycle(&[], "stream"), "stream/anchor");
        assert_eq!(s, v(&["stream", "!stream/anchor"]));
        assert!(mixed(&s, "stream") && state(&s, "stream/anchor") == -1);
        assert_eq!(cycle(&s, "stream"), v(&["stream"]));
    }

    #[test]
    fn cycling_a_parent_and_a_child() {
        let one = cycle(&[], "ln");
        assert_eq!(one, v(&["ln"]));
        assert_eq!(cycle(&one, "ln"), v(&["!ln"]));
        assert!(cycle(&v(&["!ln"]), "ln").is_empty());
        // Python's result: a child cycled out of an included parent expands the parent, the child neutral.
        assert_eq!(cycle(&cycle(&one, "ln/release"), "ln/release"), v(&["ln/general", "ln/tech", "ln/inverse", "ln/shield"]));
    }

    #[test]
    fn legacy_and_conflicts() {
        assert_eq!(normalize(&v(&["jack"])), v(&["jackspeed"]));
        assert_eq!(normalize(&v(&["ln", "!ln"])), v(&["!ln"]));
        let n = normalize(&v(&["!ln", "ln/release"]));
        assert!(n.contains(&"ln/release".to_string()) && n.contains(&"!ln/inverse".to_string()) && !n.contains(&"!ln".to_string()));
    }

    #[test]
    fn the_trees_follow_the_model_families_and_old_keys_move_with_their_sign() {
        let parents = |k: i64| tree(k).iter().map(|n| n.name).collect::<Vec<_>>();
        assert_eq!(parents(7), ["Stream", "Chordstream", "Trills", "Jacks", "Chordjack", "LN", "Technical", "Stamina", "SV", "Vibro", "Mash"]);
        assert_eq!(parents(4), ["Stream", "Jumpstream", "Handstream", "Trills", "Jacks", "Chordjack", "LN", "Technical", "Stamina", "SV", "Vibro", "Mash"]);
        let children = |k: i64, p: &str| tree(k).iter().find(|n| n.key == p).unwrap().children.iter().map(|c| c.key.as_str()).collect::<Vec<_>>();
        assert_eq!(children(7, "stream"), ["stream/anchor"]);
        assert_eq!(children(7, "trills"), ["trills/jumptrill", "trills/trill1h"]);
        assert_eq!(children(4, "trills"), ["trills/jumptrill", "trills/splittrill", "trills/trill1h"]);
        for (old, new) in [("delay", "stream"), ("delay/stream", "stream"), ("delay/anchor", "stream/anchor"), ("delay/trill1h", "trills/trill1h"),
                           ("stream/trill1h", "trills/trill1h"), ("bracket", "chordstream/bracket"), ("jumptrill", "trills/jumptrill"), ("splittrill", "trills/splittrill"),
                           ("jackspeed/vibro", "vibro")] {
            assert_eq!(normalize(&v(&[old])), v(&[new]), "{old}");
            assert_eq!(normalize(&v(&[&format!("!{old}")])), v(&[&format!("!{new}")]), "!{old}");
        }
    }

    #[test]
    fn ln_children_read_their_own_ln_skill_and_hybrid_moves_to_tech() {
        let ln = node("ln").unwrap();
        assert_eq!(ln.children.iter().map(|c| (c.key.as_str(), c.members[0])).collect::<Vec<_>>(),
                   [("ln/general", "ln_general"), ("ln/tech", "ln_tech"), ("ln/inverse", "ln_inverse"), ("ln/release", "ln_release"), ("ln/shield", "shield")]);
        assert_eq!(normalize(&v(&["ln/hybrid"])), v(&["ln/tech"]));
        assert_eq!(normalize(&v(&["!ln/hybrid"])), v(&["!ln/tech"]));
    }

    #[test]
    fn labels() {
        assert_eq!(label(&[]), "Any");
        assert_eq!(label(&v(&["ln", "!chordjack"])), "LN · exclude Chordjack");
    }
}
