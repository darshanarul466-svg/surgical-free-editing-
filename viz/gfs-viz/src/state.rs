//! What the screen shows, built only from events. Applying the same events in the same order
//! always gives the same state, which is what makes replay work.

use crate::feed::Event;
use serde_json::Value;
use std::collections::{BTreeMap, VecDeque};

/// Layers in a Gradient-Free Surgery run (Gemma 4 E2B). A frame-gen training run says how many it has.
pub const LAYERS: usize = 35;
/// The most layers the viewer draws.
pub const MAX_LAYERS: usize = 64;
/// The most neurons (or output channels) drawn per layer.
pub const ROWS: usize = 64;

/// Which kind of run the events come from.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum RunKind {
    /// Opus and the Haiku editors editing Gemma (probe, assign, edit, judge, ... events)
    #[default]
    Surgery,
    /// frame-gen training on Kaggle (net, weights, epoch, ckpt, phase events)
    Training,
}
pub const EXPERTS: usize = 16;

#[derive(Clone, Default)]
pub struct Layer {
    pub top: Vec<(u32, f32)>,     // most active neurons on the probe prompts, strongest first
    pub experts: Vec<f32>,        // router counts per expert (carved layers only)
    pub accepted: u32,            // accepted edits that touched this layer
    pub pending: u32,             // candidates being judged
    pub flash_at: f64,            // last revert involving this layer
    pub carved: bool,
    pub rows: usize,              // how many neurons or channels this layer has, at most ROWS
    pub name: String,             // the layer's name in the model (training runs)
    pub change: f32,              // how much its weights moved in the last snapshot, relative (training runs)
}

#[derive(Clone, PartialEq, Debug)]
pub enum Status {
    Pending,
    Accepted,
    Rejected,
    Reverted,
}

#[derive(Clone)]
pub struct Candidate {
    pub editor: String,
    pub layers: Vec<usize>,
    pub status: Status,
    pub control: bool,
    pub reason: String,
}

#[derive(Clone, Default)]
pub struct Editor {
    pub hypothesis_id: String,
    pub hypothesis: String,
    pub layer: Option<usize>,
    pub expert: Option<usize>,
    pub checks: u32,
    pub best_delta: i64,
    pub submitted: u32,
    pub accepted: u32,
    pub last: String,
    pub active_at: f64,
}

#[derive(Clone)]
pub struct Particle {
    pub editor: String,
    pub layer: usize,
    pub row: usize,
    pub born: f64,
    pub life: f64,
    pub strength: f32,
    pub hue: f32,
}

#[derive(Clone)]
pub struct Score {
    pub t: f64,
    pub set: String,
    pub version: String,
    pub value: f64,
}

/// One game of a 2D task (tiny-net's Snake), frame by frame: rows of '.', 'o' body, 'H' head, '*' apple.
#[derive(Clone, Default)]
pub struct Game {
    pub frames: Vec<Vec<String>>,
    pub round: i64,
    pub version: String,
    pub apples: i64,
    pub crashed: bool,
    /// goes up with every new game, so the view restarts its animation
    pub seq: u64,
}

/// One round of a language-model LoRA run (qwen-coder): scores, fit and what the round cost.
#[derive(Clone, Default)]
pub struct Lm {
    pub round: i64,
    pub model: String,
    pub train_acc: f64,
    pub heldout_acc: f64,
    pub train_loss: f64,
    pub heldout_loss: f64,
    pub humaneval: Option<f64>,
    pub start_humaneval: f64,
    pub target: f64,
    pub points: Option<f64>,
    pub fit: String,
    pub fit_why: String,
    pub kept: Vec<String>,
    pub round_usd: f64,
    pub opus_usd: f64,
    pub haiku_usd: f64,
    pub opus_tokens: (i64, i64),
    pub haiku_tokens: (i64, i64),
    pub total_usd: f64,
}

#[derive(Default)]
pub struct State {
    /// the latest round of a qwen-coder run, and every round so far (for the cost table)
    pub lm: Option<Lm>,
    pub lm_rounds: Vec<Lm>,
    /// what the run is doing right now ("round 2 candidate 1: step 40/150, train loss 0.61")
    pub now: String,
    pub game: Option<Game>,
    pub layers: Vec<Layer>,
    pub editors: BTreeMap<String, Editor>,
    pub candidates: BTreeMap<String, Candidate>,
    pub particles: Vec<Particle>,
    pub scores: Vec<Score>,
    pub versions: Vec<(String, String, String)>, // version, parent, edit
    pub last_good: String,
    pub arm: String,
    pub round: i64,
    pub cost_usd: f64,
    pub log: VecDeque<(f64, String)>,
    pub max_particles: usize,
    pub events_applied: usize,
    pub kind: RunKind,
    pub n_layers: usize,
    /// goes up each time the set of layers changes, so the view knows to rebuild its web
    pub topo: u32,
    pub model: String,
    pub fit: String,
    pub teacher_psnr: Option<f64>,
    pub epoch_step: Option<i64>,
}

pub fn hue_for(name: &str) -> f32 {
    let mut h: u32 = 2166136261;
    for b in name.bytes() {
        h = (h ^ b as u32).wrapping_mul(16777619);
    }
    (h % 360) as f32 / 360.0
}

fn layer_of(v: &Value) -> Option<usize> {
    v.get("layer").and_then(|x| x.as_u64()).map(|x| x as usize).filter(|&l| l < MAX_LAYERS)
}

/// Reads `[[index, value], ...]` pairs.
fn pairs(v: Option<&Value>) -> Vec<(u32, f32)> {
    v.and_then(|x| x.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|p| {
                    let p = p.as_array()?;
                    Some((p.first()?.as_u64()? as u32, p.get(1)?.as_f64()? as f32))
                })
                .collect()
        })
        .unwrap_or_default()
}

impl State {
    pub fn new(max_particles: usize) -> Self {
        let mut s = State { max_particles, last_good: "v0".into(), n_layers: LAYERS, ..Default::default() };
        s.layers = vec![Layer { rows: ROWS, ..Default::default() }; MAX_LAYERS];
        s
    }

    fn note(&mut self, t: f64, msg: String) {
        self.log.push_front((t, msg));
        self.log.truncate(300);
    }

    pub fn row_for(&self, layer: usize, neuron: u32) -> usize {
        self.layers[layer]
            .top
            .iter()
            .position(|(n, _)| *n == neuron)
            .unwrap_or(neuron as usize % self.layers[layer].rows.max(1))
    }

    pub fn apply(&mut self, e: &Event) {
        self.events_applied += 1;
        let t = e.t;
        match e.kind.as_str() {
            "probe" => {
                // a small network can say how many layers it has, its name, and each layer's size
                if let Some(n) = e.num("n_layers") {
                    let n = (n as usize).clamp(2, MAX_LAYERS);
                    if n != self.n_layers {
                        self.n_layers = n;
                        self.topo += 1;
                    }
                }
                let m = e.str("model");
                if !m.is_empty() {
                    self.model = m;
                }
                if let Some(Value::Array(ls)) = e.v.get("layers") {
                    for l in ls {
                        let Some(i) = layer_of(l) else { continue };
                        if let Some(n) = l.get("size").and_then(|x| x.as_u64()) {
                            self.layers[i].rows = (n as usize).clamp(1, ROWS);
                        }
                        let mut top: Vec<(u32, f32)> = l
                            .get("top")
                            .and_then(|x| x.as_array())
                            .map(|a| {
                                a.iter()
                                    .filter_map(|p| {
                                        let p = p.as_array()?;
                                        Some((p.first()?.as_u64()? as u32, p.get(1)?.as_f64()? as f32))
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        top.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap_or(std::cmp::Ordering::Equal));
                        top.truncate(ROWS);
                        self.layers[i].top = top;
                    }
                }
                if let Some(Value::Array(xs)) = e.v.get("experts") {
                    for x in xs {
                        let Some(i) = layer_of(x) else { continue };
                        let counts: Vec<f32> = x
                            .get("counts")
                            .and_then(|c| c.as_array())
                            .map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect())
                            .unwrap_or_default();
                        self.layers[i].experts = counts;
                        self.layers[i].carved = true;
                    }
                }
                if let Some(Value::Array(c)) = e.v.get("carved") {
                    for x in c {
                        if let Some(i) = x.as_u64().map(|i| i as usize).filter(|&i| i < MAX_LAYERS) {
                            self.layers[i].carved = true;
                        }
                    }
                }
                let a = e.str("arm");
                if !a.is_empty() {
                    self.arm = a;
                }
            }
            "round" => {
                self.round = e.num("round").unwrap_or(self.round as f64) as i64;
                // cost_usd is the cumulative spend for the run so far, not a per-round amount
                if let Some(c) = e.num("cost_usd") {
                    self.cost_usd = self.cost_usd.max(c);
                }
                let a = e.str("arm");
                if !a.is_empty() {
                    self.arm = a;
                }
                let msg = format!("round {} {}", self.round, e.str("status"));
                self.note(t, msg);
            }
            "assign" => {
                let id = e.str("editor");
                let ed = self.editors.entry(id.clone()).or_default();
                ed.hypothesis_id = e.str("hypothesis_id");
                ed.hypothesis = e.str("hypothesis");
                ed.layer = layer_of(&e.v);
                ed.expert = e.num("expert").map(|x| x as usize);
                ed.active_at = t;
                ed.last = "assigned".into();
                let at = match (ed.layer, ed.expert) {
                    (Some(l), Some(x)) => format!("layer {} expert {}", l, x),
                    (Some(l), None) => format!("layer {}", l),
                    _ => "no layer yet".to_string(),
                };
                let msg = format!("{} gets {} at {}", id, ed.hypothesis_id, at);
                self.note(t, msg);
            }
            "practice" => {
                let id = e.str("editor");
                let d = e.num("delta").unwrap_or(0.0) as i64;
                let ed = self.editors.entry(id.clone()).or_default();
                ed.checks += 1;
                ed.best_delta = if ed.checks == 1 { d } else { ed.best_delta.max(d) };
                ed.active_at = t;
                ed.last = format!("practice {:+} (check batch {})", d, e.str("check"));
                if let Some(l) = ed.layer {
                    let hue = hue_for(&id);
                    for k in 0..12 {
                        self.particles.push(Particle {
                            editor: id.clone(), layer: l, row: (k * 5) % self.layers[l].rows.max(1), born: t, life: 1.2,
                            strength: 0.3, hue,
                        });
                    }
                }
            }
            "submit" => {
                let id = e.str("editor");
                let ed = self.editors.entry(id.clone()).or_default();
                ed.submitted += 1;
                ed.last = "submitted".into();
                ed.active_at = t;
            }
            "edit" => {
                let cid = e.str("candidate");
                let editor = e.str("editor");
                let control = e.boolean("control");
                let hue = if control { 0.0 } else { hue_for(&editor) };
                let mut layers = Vec::new();
                let mut spawn = Vec::new();
                if let Some(Value::Array(ts)) = e.v.get("tensors") {
                    for tv in ts {
                        let Some(l) = layer_of(tv) else { continue };
                        layers.push(l);
                        let rel = tv.get("rel").and_then(|x| x.as_f64()).unwrap_or(0.01) as f32;
                        let n = ((rel * 4000.0) as usize).clamp(20, 300);
                        let tops: Vec<u32> = tv
                            .get("top")
                            .and_then(|x| x.as_array())
                            .map(|a| a.iter().filter_map(|p| p.as_array()?.first()?.as_u64()).map(|x| x as u32).collect())
                            .unwrap_or_default();
                        for k in 0..n {
                            let row = if tops.is_empty() { k % self.layers[l].rows.max(1) } else { self.row_for(l, tops[k % tops.len()]) };
                            spawn.push(Particle {
                                editor: editor.clone(), layer: l, row, born: t + (k as f64) * 0.004,
                                life: 1.6, strength: (rel * 20.0).clamp(0.2, 1.0), hue,
                            });
                        }
                    }
                }
                layers.sort();
                layers.dedup();
                for &l in &layers {
                    self.layers[l].pending += 1;
                }
                self.particles.extend(spawn);
                self.candidates.insert(
                    cid.clone(),
                    Candidate { editor: editor.clone(), layers, status: Status::Pending, control, reason: String::new() },
                );
                let msg = format!("{} candidate {} from {}", if control { "control" } else { "agent" }, cid, editor);
                self.note(t, msg);
            }
            "judge" => {
                let cid = e.str("candidate");
                // a random control is never accepted; the judge reports whether it would have been
                let accepted = e.boolean("accepted") || e.boolean("would_accept");
                let reason = e.str("reason");
                let mut touched = Vec::new();
                let mut ed_name = String::new();
                let mut was_control = false;
                if let Some(c) = self.candidates.get_mut(&cid) {
                    if c.status == Status::Pending {
                        touched = c.layers.clone();
                    }
                    c.status = if accepted { Status::Accepted } else { Status::Rejected };
                    c.reason = reason.clone();
                    ed_name = c.editor.clone();
                    was_control = c.control;
                }
                for &l in &touched {
                    let ly = &mut self.layers[l];
                    ly.pending = ly.pending.saturating_sub(1);
                    if accepted && !was_control {
                        ly.accepted += 1;
                    }
                }
                if !was_control {
                    if let Some(ed) = self.editors.get_mut(&ed_name) {
                        if accepted {
                            ed.accepted += 1;
                            ed.last = "accepted".into();
                        } else {
                            ed.last = "rejected".into();
                        }
                    }
                }
                let v = e.str("version_after");
                if accepted && !was_control && !v.is_empty() {
                    self.last_good = v;
                }
                let msg = format!(
                    "judge: {} {} ({}){}",
                    cid,
                    match (accepted, was_control) {
                        (true, false) => "accepted",
                        (false, false) => "rejected",
                        (true, true) => "would pass",
                        (false, true) => "would fail",
                    },
                    reason,
                    if was_control { " [control]" } else { "" }
                );
                self.note(t, msg);
            }
            "version" => {
                let v = e.str("version");
                self.versions.push((v.clone(), e.str("parent"), e.str("edit")));
                if !e.boolean("control") {
                    self.last_good = v;
                }
            }
            "revert" => {
                let from = e.str("from");
                let to = e.str("to");
                if let Some(Value::Array(ls)) = e.v.get("layers") {
                    for l in ls {
                        if let Some(i) = l.as_u64().map(|i| i as usize).filter(|&i| i < MAX_LAYERS) {
                            self.layers[i].flash_at = t;
                            self.layers[i].accepted = self.layers[i].accepted.saturating_sub(1);
                        }
                    }
                }
                if let Some(Value::Array(ids)) = e.v.get("candidates") {
                    for id in ids.iter().filter_map(|x| x.as_str()) {
                        if let Some(c) = self.candidates.get_mut(id) {
                            c.status = Status::Reverted;
                        }
                    }
                }
                self.last_good = to.clone();
                let msg = format!("REVERT {} -> {}: {}", from, to, e.str("reason"));
                self.note(t, msg);
            }
            "net" => {
                // a frame-gen training run: the student's layers, in order
                self.kind = RunKind::Training;
                self.model = e.str("model");
                let ls = e.v.get("layers").and_then(|x| x.as_array()).cloned().unwrap_or_default();
                self.n_layers = ls.len().clamp(1, MAX_LAYERS);
                for (i, l) in ls.iter().take(MAX_LAYERS).enumerate() {
                    let ch = l.get("channels").and_then(|x| x.as_u64()).unwrap_or(ROWS as u64) as usize;
                    let ly = &mut self.layers[i];
                    ly.rows = ch.clamp(1, ROWS);
                    ly.name = l.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    ly.top.clear();
                    ly.carved = false;
                }
                self.topo += 1;
                let msg = format!("model {}: {} layers", self.model, self.n_layers);
                self.note(t, msg);
            }
            "weights" => {
                // per layer: the strongest output channels, and the channels that moved most since the last snapshot
                self.kind = RunKind::Training;
                if let Some(Value::Array(ls)) = e.v.get("layers") {
                    for l in ls {
                        let Some(i) = layer_of(l).filter(|&i| i < self.n_layers) else { continue };
                        let mut top = pairs(l.get("top"));
                        top.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap_or(std::cmp::Ordering::Equal));
                        top.truncate(self.layers[i].rows);
                        self.layers[i].top = top;
                    }
                }
                if let Some(Value::Array(cs)) = e.v.get("change") {
                    let rels: Vec<f32> = cs.iter().map(|c| c.get("rel").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32).collect();
                    let max_rel = rels.iter().cloned().fold(1e-12f32, f32::max);
                    let mut spawn = Vec::new();
                    for (c, rel) in cs.iter().zip(rels) {
                        let Some(l) = layer_of(c).filter(|&i| i < self.n_layers) else { continue };
                        let k = (rel / max_rel).clamp(0.0, 1.0);
                        self.layers[l].change = rel;
                        let chans = pairs(c.get("top"));
                        if chans.is_empty() {
                            continue;
                        }
                        let n = 6 + (34.0 * k) as usize;
                        for j in 0..n {
                            let row = self.row_for(l, chans[j % chans.len()].0);
                            spawn.push(Particle {
                                editor: String::new(), layer: l, row, born: t + j as f64 * 0.01, life: 1.5,
                                strength: 0.3 + 0.7 * k, hue: 0.11,
                            });
                        }
                    }
                    self.particles.extend(spawn);
                }
                if let Some(ep) = e.num("epoch") {
                    self.round = ep as i64;
                }
                self.epoch_step = e.num("step").map(|x| x as i64);
                let ph = e.str("phase");
                if !ph.is_empty() {
                    self.arm = ph;
                }
            }
            "epoch" => {
                self.kind = RunKind::Training;
                let ep = e.num("epoch").unwrap_or(self.round as f64) as i64;
                self.round = ep;
                self.epoch_step = None;
                let ph = e.str("phase");
                if !ph.is_empty() {
                    self.arm = ph.clone();
                }
                let fit = e.str("fit");
                if !fit.is_empty() {
                    self.fit = fit.clone();
                }
                if let Some(tp) = e.num("teacher_psnr") {
                    self.teacher_psnr = Some(tp);
                }
                let version = format!("ep{}", ep);
                for (key, set) in [("val_psnr", "val PSNR"), ("train_psnr", "train PSNR")] {
                    if let Some(value) = e.num(key) {
                        self.scores.push(Score { t, set: set.into(), version: version.clone(), value: (value * 100.0).round() / 100.0 });
                    }
                }
                let msg = format!(
                    "epoch {} {}: val PSNR {} dB{}",
                    ep,
                    ph,
                    e.num("val_psnr").map(|v| format!("{:.2}", v)).unwrap_or("?".into()),
                    if fit.is_empty() { String::new() } else { format!(" · {}", fit) }
                );
                self.note(t, msg);
            }
            "ckpt" => {
                self.kind = RunKind::Training;
                let ep = e.num("epoch").unwrap_or(self.round as f64) as i64;
                let v = format!("ep{}", ep);
                let parent = if self.last_good == "v0" { "start".to_string() } else { self.last_good.clone() };
                self.versions.push((v.clone(), parent, e.str("which")));
                self.last_good = v;
                let msg = format!(
                    "new {} checkpoint at epoch {} (val PSNR {})",
                    e.str("which"),
                    ep,
                    e.num("val_psnr").map(|v| format!("{:.2} dB", v)).unwrap_or("?".into())
                );
                self.note(t, msg);
            }
            "phase" => {
                self.kind = RunKind::Training;
                let name = e.str("name");
                if name == "reward_start" {
                    self.arm = "reward".into();
                }
                let msg = format!("phase: {}", name.replace('_', " "));
                self.note(t, msg);
            }
            "game" => {
                let frames: Vec<Vec<String>> = e
                    .v
                    .get("frames")
                    .and_then(|f| f.as_array())
                    .map(|fs| {
                        fs.iter()
                            .filter_map(|fr| fr.as_array())
                            .map(|rows| rows.iter().filter_map(|r| r.as_str().map(String::from)).collect())
                            .collect()
                    })
                    .unwrap_or_default();
                if !frames.is_empty() {
                    let seq = self.game.as_ref().map(|g| g.seq + 1).unwrap_or(1);
                    self.game = Some(Game {
                        frames,
                        round: e.num("round").unwrap_or(0.0) as i64,
                        version: e.str("version"),
                        apples: e.num("apples").unwrap_or(0.0) as i64,
                        crashed: e.boolean("crashed"),
                        seq,
                    });
                }
            }
            "lm" => {
                let c = e.v.get("cost").cloned().unwrap_or(Value::Null);
                let cn = |k: &str| c.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
                let lm = Lm {
                    round: e.num("round").unwrap_or(0.0) as i64,
                    model: e.str("model"),
                    train_acc: e.num("train_acc").unwrap_or(0.0),
                    heldout_acc: e.num("heldout_acc").unwrap_or(0.0),
                    train_loss: e.num("train_loss").unwrap_or(0.0),
                    heldout_loss: e.num("heldout_loss").unwrap_or(0.0),
                    humaneval: e.num("humaneval"),
                    start_humaneval: e.num("start_humaneval").unwrap_or(0.0),
                    target: e.num("target").unwrap_or(0.0),
                    points: e.num("points"),
                    fit: e.str("fit"),
                    fit_why: e.str("fit_why"),
                    kept: e
                        .v
                        .get("kept")
                        .and_then(|x| x.as_array())
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                        .unwrap_or_default(),
                    round_usd: cn("round_usd"),
                    opus_usd: cn("opus_usd"),
                    haiku_usd: cn("haiku_usd"),
                    // input counts every prompt token, cached or not
                    opus_tokens: (
                        (cn("opus_in") + cn("opus_cache_read") + cn("opus_cache_write")) as i64,
                        cn("opus_out") as i64,
                    ),
                    haiku_tokens: (
                        (cn("haiku_in") + cn("haiku_cache_read") + cn("haiku_cache_write")) as i64,
                        cn("haiku_out") as i64,
                    ),
                    total_usd: cn("total_usd"),
                };
                self.round = lm.round;
                self.cost_usd = self.cost_usd.max(lm.total_usd);
                self.fit = lm.fit.clone();
                if !lm.model.is_empty() {
                    self.model = lm.model.clone();
                }
                let msg = format!(
                    "round {}: HumanEval {}{} · held-out {:.1}% · {} · cost ${:.2}",
                    lm.round,
                    lm.humaneval.map(|v| format!("{:.1}%", v)).unwrap_or("?".into()),
                    lm.points.map(|p| format!(" ({:+.1} pts)", p)).unwrap_or_default(),
                    lm.heldout_acc,
                    lm.fit,
                    lm.round_usd
                );
                self.note(t, msg);
                self.lm_rounds.retain(|r| r.round != lm.round);
                self.lm_rounds.push(lm.clone());
                self.lm = Some(lm);
            }
            "status" => {
                self.now = e.str("text");
            }
            "lead" => {
                let stage = e.str("stage");
                let notes = e.str("notes");
                if !notes.is_empty() {
                    let short: String = notes.chars().take(160).collect();
                    let msg = format!("Opus {}: {}", stage, short);
                    self.note(t, msg);
                }
                if let Some(Value::Array(ps)) = e.v.get("problems") {
                    for p in ps.iter().filter_map(|x| x.as_str()) {
                        self.note(t, format!("code: {}", p));
                    }
                }
                if let Some(Value::Array(cs)) = e.v.get("candidates") {
                    for c in cs {
                        let msg = format!(
                            "Opus proposes {}: {}",
                            c.get("name").and_then(|x| x.as_str()).unwrap_or("?"),
                            c.get("spec").and_then(|x| x.as_str()).unwrap_or("")
                        );
                        self.note(t, msg);
                    }
                }
            }
            "candidate" => {
                let msg = format!(
                    "candidate {} {}: train {:.1}% · held-out {:.1}% · {}",
                    e.str("n"),
                    e.str("name"),
                    e.num("train_acc").unwrap_or(0.0),
                    e.num("heldout_acc").unwrap_or(0.0),
                    e.str("fit")
                );
                self.note(t, msg);
            }
            "score" => {
                if let Some(value) = e.num("value") {
                    self.scores.push(Score { t, set: e.str("set"), version: e.str("version"), value });
                }
            }
            _ => {}
        }
        if self.particles.len() > self.max_particles {
            let extra = self.particles.len() - self.max_particles;
            self.particles.drain(0..extra);
        }
    }

    /// Drop particles that have finished. `scale` stretches their life in event time (see App::life_scale).
    pub fn expire(&mut self, now: f64, scale: f64) {
        self.particles.retain(|p| now < p.born + p.life * scale);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feed::parse_line;

    fn ev(s: &str) -> Event {
        parse_line(s).unwrap()
    }

    #[test]
    fn accept_and_revert_flow() {
        let mut s = State::new(1000);
        s.apply(&ev(r#"{"t":1,"kind":"probe","arm":"M","layers":[{"layer":20,"top":[[5,2.0],[9,3.0]]}],"experts":[{"layer":20,"counts":[1,2,3]}]}"#));
        assert_eq!(s.layers[20].top[0].0, 9);
        assert!(s.layers[20].carved);
        s.apply(&ev(r#"{"t":2,"kind":"assign","editor":"e1","hypothesis_id":"h1","layer":20,"expert":3}"#));
        s.apply(&ev(r#"{"t":3,"kind":"edit","candidate":"c1","editor":"e1","tensors":[{"layer":20,"rel":0.02,"top":[[9,0.1]]}]}"#));
        assert_eq!(s.layers[20].pending, 1);
        assert!(!s.particles.is_empty());
        s.apply(&ev(r#"{"t":4,"kind":"judge","candidate":"c1","accepted":true,"reason":"selection p=0.03","version_after":"v1"}"#));
        assert_eq!(s.layers[20].pending, 0);
        assert_eq!(s.layers[20].accepted, 1);
        assert_eq!(s.last_good, "v1");
        assert_eq!(s.editors["e1"].accepted, 1);
        s.apply(&ev(r#"{"t":5,"kind":"revert","from":"v1","to":"v0","reason":"merge test","layers":[20]}"#));
        assert_eq!(s.last_good, "v0");
        assert_eq!(s.layers[20].accepted, 0);
        s.expire(100.0, 1.0);
        assert!(s.particles.is_empty());
    }

    #[test]
    fn control_never_moves_last_good() {
        let mut s = State::new(1000);
        s.apply(&ev(r#"{"t":1,"kind":"edit","candidate":"r1","editor":"random","control":true,"tensors":[{"layer":3}]}"#));
        s.apply(&ev(r#"{"t":2,"kind":"judge","candidate":"r1","accepted":true,"version_after":"v9"}"#));
        assert_eq!(s.last_good, "v0");
        assert_eq!(s.layers[3].accepted, 0);
    }

    #[test]
    fn game_frames() {
        let mut s = State::new(100);
        s.apply(&ev(r#"{"t":1,"kind":"game","round":2,"version":"v3","apples":1,"crashed":true,"frames":[["H.*",".o."],["oH*","..."]]}"#));
        let g = s.game.as_ref().unwrap();
        assert_eq!(g.frames.len(), 2);
        assert_eq!(g.frames[1][0], "oH*");
        assert_eq!((g.round, g.apples, g.crashed, g.seq), (2, 1, true, 1));
        s.apply(&ev(r#"{"t":2,"kind":"game","frames":[["H"]]}"#));
        assert_eq!(s.game.as_ref().unwrap().seq, 2);
    }

    #[test]
    fn small_network_probe() {
        let mut s = State::new(1000);
        assert_eq!(s.n_layers, LAYERS);
        s.apply(&ev(r#"{"t":1,"kind":"probe","model":"tiny","n_layers":3,"layers":[{"layer":0,"size":8,"top":[[2,0.5]]},{"layer":1,"size":200,"top":[]}]}"#));
        assert_eq!(s.kind, RunKind::Surgery);
        assert_eq!((s.n_layers, s.model.as_str()), (3, "tiny"));
        assert_eq!((s.layers[0].rows, s.layers[1].rows, s.layers[2].rows), (8, ROWS, ROWS));
        // a probe without the new fields changes nothing
        let mut d = State::new(1000);
        d.apply(&ev(r#"{"t":1,"kind":"probe","layers":[{"layer":0,"top":[[2,0.5]]}]}"#));
        assert_eq!((d.n_layers, d.layers[0].rows), (LAYERS, ROWS));
    }

    #[test]
    fn training_run_snapshots() {
        let mut s = State::new(1000);
        s.apply(&ev(r#"{"t":1,"kind":"net","model":"RIFE student","layers":[{"layer":0,"name":"a","channels":16},{"layer":1,"name":"b","channels":5}]}"#));
        assert_eq!(s.kind, RunKind::Training);
        assert_eq!(s.n_layers, 2);
        assert_eq!(s.layers[1].rows, 5);
        s.apply(&ev(r#"{"t":2,"kind":"weights","epoch":0,"phase":"baseline","step":null,"layers":[{"layer":0,"top":[[3,0.5],[7,0.9]]},{"layer":1,"top":[[0,1.0]]},{"layer":9,"top":[[0,1.0]]}],"change":[]}"#));
        assert_eq!(s.layers[0].top[0].0, 7);
        assert!(s.layers[9].top.is_empty());
        s.apply(&ev(r#"{"t":3,"kind":"weights","epoch":1,"phase":"distill","step":3,"layers":[],"change":[{"layer":0,"rel":0.001,"top":[[3,0.0001]]}]}"#));
        assert!(!s.particles.is_empty());
        assert!(s.particles.iter().all(|p| p.layer == 0 && p.row == 1));
        s.apply(&ev(r#"{"t":4,"kind":"epoch","epoch":1,"phase":"distill","val_psnr":22.014,"train_psnr":22.9,"fit":"GOOD FIT","teacher_psnr":21.88}"#));
        assert_eq!(s.round, 1);
        assert_eq!(s.scores.len(), 2);
        s.apply(&ev(r#"{"t":5,"kind":"ckpt","which":"best","epoch":1,"val_psnr":22.01}"#));
        assert_eq!(s.last_good, "ep1");
    }

    #[test]
    fn cost_is_cumulative_not_summed() {
        let mut s = State::new(1000);
        s.apply(&ev(r#"{"t":1,"kind":"round","round":1,"status":"done","cost_usd":4.2}"#));
        s.apply(&ev(r#"{"t":2,"kind":"round","round":2,"status":"start","cost_usd":4.2}"#));
        s.apply(&ev(r#"{"t":3,"kind":"round","round":2,"status":"done","cost_usd":8.4}"#));
        assert!((s.cost_usd - 8.4).abs() < 1e-9);
    }

    #[test]
    fn control_that_would_pass_is_counted_but_never_moves_last_good() {
        let mut s = State::new(1000);
        s.apply(&ev(r#"{"t":1,"kind":"edit","candidate":"r1","editor":"random","control":true,"tensors":[{"layer":3}]}"#));
        s.apply(&ev(r#"{"t":2,"kind":"judge","candidate":"r1","accepted":false,"would_accept":true,"control":true,"reason":"passed every test","version_after":"v0"}"#));
        assert_eq!(s.candidates["r1"].status, Status::Accepted);
        assert_eq!(s.last_good, "v0");
        assert!(s.log.iter().any(|(_, m)| m.contains("would pass")));
    }

    #[test]
    fn lm_round_and_status() {
        let mut s = State::new(100);
        s.apply(&ev(r#"{"t":1,"kind":"lm","round":2,"model":"Qwen2.5-Coder-0.5B","train_acc":41.2,"heldout_acc":33.0,"train_loss":0.61,"heldout_loss":0.72,"humaneval":30.5,"start_humaneval":28.0,"target":38.0,"points":2.5,"fit":"GOOD FIT","fit_why":"ok","kept":["a"],"cost":{"round_usd":1.25,"opus_usd":1.2,"haiku_usd":0.05,"opus_in":9000,"opus_out":3000,"haiku_in":40000,"haiku_out":2000,"total_usd":2.5}}"#));
        s.apply(&ev(r#"{"t":2,"kind":"status","text":"round 3 candidate 1: step 10/100"}"#));
        let lm = s.lm.as_ref().unwrap();
        assert_eq!(lm.round, 2);
        assert_eq!(lm.points, Some(2.5));
        assert_eq!(lm.opus_tokens, (9000, 3000));
        assert_eq!(s.cost_usd, 2.5);
        assert_eq!(s.fit, "GOOD FIT");
        assert_eq!(s.now, "round 3 candidate 1: step 10/100");
        // a later round with no HumanEval measured keeps the field empty, not zero
        s.apply(&ev(r#"{"t":3,"kind":"lm","round":3,"humaneval":null,"cost":{}}"#));
        assert_eq!(s.lm.as_ref().unwrap().humaneval, None);
        assert_eq!(s.lm_rounds.len(), 2);
    }
}
