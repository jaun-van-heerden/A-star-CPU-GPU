//! WebAssembly bindings for the lazystar arm planner (interactive demo).
//!
//! The interface is a plain C ABI over shared `f64` buffers, with no
//! `wasm-bindgen` and no dependencies beyond the workspace. The host:
//!
//! 1. writes a request into the buffer at [`input_ptr`];
//! 2. calls an entry point ([`solve`], [`cspace`], [`validate`],
//!    [`random_valid`]);
//! 3. reads the answer from [`output_ptr`] / [`output_len`]. Re-read the
//!    pointer after every call, because the output buffer may move.
//!
//! Request layout (all `f64`):
//! `[d, resolution, link_radius, fold_deg, policy (0 eager, 1 lazy), weight,
//!   sub_arm_k (0 = weighted Manhattan), max_events, max_expansions,
//!   lengths[d], start[d], goal[d], n_circles, (x, y, r)*, n_walls,
//!   (ax, ay, bx, by, half_width)*]`
//!
//! The crate contains no `unsafe` blocks; `#[no_mangle]` exports only.

use lazystar::{Config, Cost, Evaluation, Problem, Searcher, Status, Weight};
use lazystar_domains::arm::{ArmProblem, ArmSpec, ArmState, Circle, SubArmHeuristic, Wall};
use lazystar_domains::fleet::{Fleet, FleetConfig};
use lazystar_domains::grid2d::{Connectivity, Grid2D};
use lazystar_domains::smooth::{count_turns, TurnPenalty};
use std::cell::RefCell;

thread_local! {
    static INPUT: RefCell<Vec<f64>> = RefCell::new(vec![0.0; 4096]);
    static OUTPUT: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static FLEET: RefCell<Option<Fleet>> = const { RefCell::new(None) };
}

/// Request buffer (4096 `f64`s).
#[no_mangle]
pub extern "C" fn input_ptr() -> *mut f64 {
    INPUT.with(|b| b.borrow_mut().as_mut_ptr())
}

/// Answer buffer of the last call.
#[no_mangle]
pub extern "C" fn output_ptr() -> *const f64 {
    OUTPUT.with(|b| b.borrow().as_ptr())
}

/// Length of the answer buffer.
#[no_mangle]
pub extern "C" fn output_len() -> usize {
    OUTPUT.with(|b| b.borrow().len())
}

/// A parsed request.
#[derive(Clone, Debug)]
pub struct Request {
    d: usize,
    resolution: u16,
    link_radius: f64,
    fold_deg: f64,
    lazy: bool,
    weight: f64,
    sub_k: usize,
    max_events: usize,
    max_expansions: u64,
    lengths: Vec<f64>,
    start: Vec<u16>,
    goal: Vec<u16>,
    circles: Vec<Circle>,
    walls: Vec<Wall>,
    turn_penalty: Cost,
    shortcut: bool,
}

/// Parse the request layout described in the crate docs.
pub fn parse(v: &[f64]) -> Option<Request> {
    let d = *v.first()? as usize;
    if !(2..=6).contains(&d) {
        return None;
    }
    let mut i = 9;
    let mut take = |n: usize| -> Option<Vec<f64>> {
        let s = v.get(i..i + n)?.to_vec();
        i += n;
        Some(s)
    };
    let lengths = take(d)?;
    let resolution = v[1] as u16;
    let joint = |x: f64| (x.round() as i64).rem_euclid(resolution.max(1) as i64) as u16;
    let start = take(d)?.into_iter().map(joint).collect();
    let goal = take(d)?.into_iter().map(joint).collect();
    let nc = take(1)?[0] as usize;
    let circles = (0..nc)
        .map(|_| take(3).map(|c| Circle { center: [c[0], c[1]], radius: c[2].max(0.0) }))
        .collect::<Option<Vec<_>>>()?;
    let nw = take(1)?[0] as usize;
    let walls = (0..nw)
        .map(|_| take(5).map(|w| Wall { a: [w[0], w[1]], b: [w[2], w[3]], half_width: w[4].max(0.0) }))
        .collect::<Option<Vec<_>>>()?;
    // Optional trailing fields (older requests omit them).
    let turn_penalty = take(1).map_or(0.0, |x| x[0]).max(0.0) as Cost;
    let shortcut = take(1).is_some_and(|x| x[0] != 0.0);
    Some(Request {
        d,
        resolution,
        link_radius: v[2],
        fold_deg: v[3],
        lazy: v[4] != 0.0,
        weight: v[5].max(1.0),
        sub_k: v[6] as usize,
        max_events: v[7] as usize,
        max_expansions: (v[8] as u64).max(1),
        lengths,
        start,
        goal,
        circles,
        walls,
        turn_penalty,
        shortcut,
    })
}

fn problem<const D: usize>(r: &Request) -> ArmProblem<D> {
    let mut spec = ArmSpec::new(std::array::from_fn(|i| r.lengths[i]), r.resolution);
    spec.link_radius = r.link_radius;
    spec.fold_limit = r.fold_deg.to_radians();
    spec.circles = r.circles.clone();
    spec.walls = r.walls.clone();
    ArmProblem::new(spec, std::array::from_fn(|i| r.goal[i]))
}

/// Records what the search does, projected onto joints 0 and 1:
/// `(kind, j0, j1)` with kind 0 = expanded, 1 = vertex valid,
/// 2 = vertex invalid, 3 = edge rejected.
struct Logged<'a, P: Problem> {
    p: &'a P,
    events: RefCell<Vec<f64>>,
    cap: usize,
    dropped: RefCell<u64>,
    on_vertex: fn(&Logged<'a, P>, &P::State, bool),
    on_edge_fail: fn(&Logged<'a, P>, &P::State),
}

impl<P: Problem> Logged<'_, P> {
    fn log(&self, kind: u8, a: u16, b: u16) {
        let mut e = self.events.borrow_mut();
        if e.len() / 3 < self.cap {
            e.extend([kind as f64, a as f64, b as f64]);
        } else {
            *self.dropped.borrow_mut() += 1;
        }
    }
}

/// A search state that carries an arm configuration (plain, or with a
/// heading from [`TurnPenalty`]).
trait ArmLike<const D: usize> {
    fn arm(&self) -> ArmState<D>;
}
impl<const D: usize> ArmLike<D> for ArmState<D> {
    fn arm(&self) -> ArmState<D> {
        *self
    }
}
impl<const D: usize> ArmLike<D> for (ArmState<D>, u8) {
    fn arm(&self) -> ArmState<D> {
        self.0
    }
}

impl<P: Problem> Problem for Logged<'_, P> {
    type State = P::State;
    fn successors(&self, s: &P::State, out: &mut Vec<(P::State, Cost)>) {
        self.p.successors(s, out)
    }
    fn heuristic(&self, s: &P::State) -> Cost {
        self.p.heuristic(s)
    }
    fn is_goal(&self, s: &P::State) -> bool {
        self.p.is_goal(s)
    }
    fn vertex_valid(&self, s: &P::State) -> bool {
        let ok = self.p.vertex_valid(s);
        (self.on_vertex)(self, s, ok);
        ok
    }
    fn edge_valid(&self, a: &P::State, b: &P::State) -> bool {
        let ok = self.p.edge_valid(a, b);
        if !ok {
            (self.on_edge_fail)(self, b);
        }
        ok
    }
}

fn status_code(s: Status) -> f64 {
    match s {
        Status::Found => 0.0,
        Status::NoPath => 1.0,
        Status::InvalidStart => 2.0,
        Status::ExpansionLimit => 3.0,
        Status::TimeLimit => 4.0,
    }
}

/// Logs expansions too (the only hook that sees them is `successors`).
struct Expanding<'a, P: Problem>(Logged<'a, P>, fn(&Logged<'a, P>, &P::State));

impl<P: Problem> Problem for Expanding<'_, P> {
    type State = P::State;
    fn successors(&self, s: &P::State, out: &mut Vec<(P::State, Cost)>) {
        (self.1)(&self.0, s);
        self.0.successors(s, out)
    }
    fn heuristic(&self, s: &P::State) -> Cost {
        self.0.heuristic(s)
    }
    fn is_goal(&self, s: &P::State) -> bool {
        self.0.is_goal(s)
    }
    fn vertex_valid(&self, s: &P::State) -> bool {
        self.0.vertex_valid(s)
    }
    fn edge_valid(&self, a: &P::State, b: &P::State) -> bool {
        self.0.edge_valid(a, b)
    }
}

/// Run one search, returning `(header[..12], path, events)`.
fn search<const D: usize, P: Problem>(p: &P, start: P::State, cfg: &Config, cap: usize, sub: impl Fn() -> u64) -> (Vec<f64>, Vec<ArmState<D>>, Vec<f64>)
where
    P::State: ArmLike<D>,
{
    let logged = Logged {
        p,
        events: RefCell::new(Vec::new()),
        cap,
        dropped: RefCell::new(0),
        on_vertex: |l, s, ok| {
            let a = s.arm();
            l.log(if ok { 1 } else { 2 }, a[0], a[1]);
        },
        on_edge_fail: |l, b| {
            let a = b.arm();
            l.log(3, a[0], a[1]);
        },
    };
    let wrapped = Expanding(logged, |l, s| {
        let a = s.arm();
        l.log(0, a[0], a[1]);
    });
    let sol = Searcher::new().solve(&wrapped, start, cfg);
    let st = &sol.stats;
    let logged = wrapped.0;
    let dropped = *logged.dropped.borrow();
    let events = logged.events.into_inner();
    let header = vec![
        status_code(sol.status),
        sol.cost as f64,
        st.expansions as f64,
        st.pushes as f64,
        st.pops as f64,
        st.stale_pops as f64,
        st.vertex_checks as f64,
        st.edge_checks as f64,
        sub() as f64,
        sol.path.len() as f64,
        (events.len() / 3) as f64,
        dropped as f64,
    ];
    (header, sol.path.iter().map(|s| s.arm()).collect(), events)
}

/// Header (14): `[status, cost, expansions, pushes, pops, stale,
/// vertex_checks, edge_checks, sub_arm_states, path_len, n_events,
/// events_dropped, turns, n_smooth]`, then the path (`path_len × d`), then
/// events (`n_events × 3`), then shortcut waypoints (`n_smooth × d`, f64).
/// `cost` includes turn penalties. Status 5 = invalid goal.
fn run<const D: usize>(r: &Request) -> Vec<f64> {
    let p = problem::<D>(r);
    let start: ArmState<D> = std::array::from_fn(|i| r.start[i]);
    if !p.vertex_valid(&p.goal()) {
        let mut out = vec![0.0; 14];
        out[0] = 5.0;
        return out;
    }
    let cfg = Config {
        evaluation: if r.lazy { Evaluation::Lazy } else { Evaluation::Eager },
        weight: Weight::from_f64(r.weight.min(60.0)),
        max_expansions: Some(r.max_expansions),
        time_limit: None,
    };
    // Optionally wrap the (plain or sub-arm guided) problem in a turn penalty.
    fn go<const D: usize, P: Problem<State = ArmState<D>>>(
        arm: &ArmProblem<D>,
        base: &P,
        r: &Request,
        start: ArmState<D>,
        cfg: &Config,
        sub: impl Fn() -> u64,
    ) -> (Vec<f64>, Vec<ArmState<D>>, Vec<f64>) {
        if r.turn_penalty > 0 {
            let tp = TurnPenalty::new(base, (2 * D) as u8, r.turn_penalty, |a: &ArmState<D>, b: &ArmState<D>| arm.move_label(a, b));
            search(&tp, tp.start(start), cfg, r.max_events, sub)
        } else {
            search(base, start, cfg, r.max_events, sub)
        }
    }
    macro_rules! with_sub {
        ($k:literal) => {{
            let h = SubArmHeuristic::<D, $k>::new(&p, start);
            go(&p, &h, r, start, &cfg, || h.sub_expansions())
        }};
    }
    let (mut out, path, events) = match r.sub_k {
        1 if D > 1 => with_sub!(1),
        2 if D > 2 => with_sub!(2),
        3 if D > 3 => with_sub!(3),
        _ => go(&p, &p, r, start, &cfg, || 0),
    };
    let turns = count_turns(&path, |a, b| p.move_label(a, b));
    let smooth = if r.shortcut && path.len() > 2 { p.shortcut(&path) } else { Vec::new() };
    out.extend([turns as f64, smooth.len() as f64]);
    out.extend(path.iter().flat_map(|s| s.iter().map(|&v| v as f64)));
    out.extend(events);
    out.extend(smooth.iter().flatten());
    out
}

fn dispatch(r: &Request, f: fn(&Request, usize) -> Vec<f64>) -> Vec<f64> {
    f(r, r.d)
}

/// Plan from start to goal. Returns 0, or a negative code on a bad request.
#[no_mangle]
pub extern "C" fn solve() -> i32 {
    let Some(r) = INPUT.with(|b| parse(&b.borrow())) else { return -1 };
    let out = dispatch(&r, |r, d| match d {
        2 => run::<2>(r),
        3 => run::<3>(r),
        4 => run::<4>(r),
        5 => run::<5>(r),
        _ => run::<6>(r),
    });
    OUTPUT.with(|o| *o.borrow_mut() = out);
    0
}

fn slice<const D: usize>(r: &Request) -> Vec<f64> {
    let p = problem::<D>(r);
    let res = r.resolution;
    let mut out = Vec::with_capacity(res as usize * res as usize);
    for j1 in 0..res {
        for j0 in 0..res {
            let mut s: ArmState<D> = std::array::from_fn(|i| r.start[i]);
            s[0] = j0;
            s[1] = j1;
            out.push(p.vertex_valid(&s) as u8 as f64);
        }
    }
    out
}

/// Validity grid over joints 0 and 1 (row-major, `j1` rows), with joints
/// 2.. fixed at the start configuration: the exact C-space for 2 links, a
/// slice for more.
#[no_mangle]
pub extern "C" fn cspace() -> i32 {
    let Some(r) = INPUT.with(|b| parse(&b.borrow())) else { return -1 };
    let out = dispatch(&r, |r, d| match d {
        2 => slice::<2>(r),
        3 => slice::<3>(r),
        4 => slice::<4>(r),
        5 => slice::<5>(r),
        _ => slice::<6>(r),
    });
    OUTPUT.with(|o| *o.borrow_mut() = out);
    0
}

fn check<const D: usize>(r: &Request) -> Vec<f64> {
    let p = problem::<D>(r);
    let s: ArmState<D> = std::array::from_fn(|i| r.start[i]);
    let g: ArmState<D> = std::array::from_fn(|i| r.goal[i]);
    vec![p.vertex_valid(&s) as u8 as f64, p.vertex_valid(&g) as u8 as f64, p.clearance(&s), p.clearance(&g)]
}

/// `[start_valid, goal_valid, start_clearance, goal_clearance]`.
#[no_mangle]
pub extern "C" fn validate() -> i32 {
    let Some(r) = INPUT.with(|b| parse(&b.borrow())) else { return -1 };
    let out = dispatch(&r, |r, d| match d {
        2 => check::<2>(r),
        3 => check::<3>(r),
        4 => check::<4>(r),
        5 => check::<5>(r),
        _ => check::<6>(r),
    });
    OUTPUT.with(|o| *o.borrow_mut() = out);
    0
}

fn sample<const D: usize>(r: &Request, seed: u64) -> Vec<f64> {
    let p = problem::<D>(r);
    let mut seed = seed;
    match p.sample_valid(&mut seed, 50_000) {
        Some(s) => s.iter().map(|&v| v as f64).collect(),
        None => Vec::new(),
    }
}

/// A random valid configuration (`d` joint indices; empty if none found).
#[no_mangle]
pub extern "C" fn random_valid(seed: u32) -> i32 {
    let Some(r) = INPUT.with(|b| parse(&b.borrow())) else { return -1 };
    let seed = seed as u64 * 2654435761 + 1;
    let out = match r.d {
        2 => sample::<2>(&r, seed),
        3 => sample::<3>(&r, seed),
        4 => sample::<4>(&r, seed),
        5 => sample::<5>(&r, seed),
        _ => sample::<6>(&r, seed),
    };
    OUTPUT.with(|o| *o.borrow_mut() = out);
    0
}

// ---------------------------------------------------------------------------
// Lifelong AGV fleet
// ---------------------------------------------------------------------------

fn floor(w: u32, h: u32, kind: u32, seed: u64) -> Grid2D {
    let mut g = Grid2D::new(w, h, Connectivity::Four);
    let mut s = seed | 1;
    let mut rnd = |n: u64| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) % n
    };
    match kind {
        // Warehouse: shelf rows with cross aisles.
        0 => {
            for y in (2..h.saturating_sub(2)).step_by(3) {
                for x in 3..w.saturating_sub(3) {
                    if x % 7 != 0 {
                        g.set_blocked(x, y, true);
                    }
                }
            }
        }
        // Open floor with scattered pillars.
        1 => {
            for _ in 0..(w * h / 14) {
                let (x, y) = (rnd(w as u64) as u32, rnd(h as u64) as u32);
                g.set_blocked(x, y, true);
            }
        }
        // Corridors: walls every 4 rows with two doors each.
        _ => {
            for y in (3..h.saturating_sub(1)).step_by(4) {
                let (d1, d2) = (rnd(w as u64) as u32, rnd(w as u64) as u32);
                for x in 0..w {
                    if x != d1 && x != d2 && x.abs_diff(d1) > 0 && x.abs_diff(d2) > 0 {
                        g.set_blocked(x, y, true);
                    }
                }
            }
        }
    }
    g
}

/// Start a fleet. Request: `[width, height, map_kind (0 warehouse, 1 open,
/// 2 corridors), agents, horizon, turn_penalty, seed]`. Answer: `[width,
/// height, blocked[width·height]]`.
#[no_mangle]
pub extern "C" fn fleet_init() -> i32 {
    let v = INPUT.with(|b| b.borrow()[..7].to_vec());
    let (w, h) = (v[0] as u32, v[1] as u32);
    if !(4..=200).contains(&w) || !(4..=200).contains(&h) {
        return -1;
    }
    let g = floor(w, h, v[2] as u32, v[6] as u64);
    let blocked: Vec<f64> = (0..w * h).map(|c| f64::from(u8::from(!lazystar_domains::spatial::SpatialGraph::is_free(&g, c)))).collect();
    let cfg = FleetConfig { horizon: (v[4] as u32).max(8), turn_penalty: v[5].max(0.0) as Cost, ..FleetConfig::default() };
    let fleet = Fleet::new(g, v[3] as usize, v[6] as u64, cfg);
    FLEET.with(|f| *f.borrow_mut() = Some(fleet));
    let mut out = vec![w as f64, h as f64];
    out.extend(blocked);
    OUTPUT.with(|o| *o.borrow_mut() = out);
    0
}

/// Advance `ticks` ticks. Answer: `[tick, deliveries, replans, failed,
/// expansions, conflicts, turns, n]`, then per agent `[pos, target,
/// deliveries, k, plan[k]]` with up to 48 upcoming cells.
#[no_mangle]
pub extern "C" fn fleet_step(ticks: u32) -> i32 {
    let out = FLEET.with(|f| {
        let mut f = f.borrow_mut();
        let fleet = f.as_mut()?;
        for _ in 0..ticks {
            fleet.step();
        }
        let st = &fleet.stats;
        let mut out =
            vec![st.tick as f64, st.deliveries as f64, st.replans as f64, st.failed as f64, st.expansions as f64, st.conflicts as f64, st.turns as f64, fleet.agents.len() as f64];
        for a in &fleet.agents {
            let k = a.plan.len().min(48);
            out.extend([a.pos as f64, a.target as f64, a.deliveries as f64, k as f64]);
            out.extend(a.plan.iter().take(k).map(|&c| c as f64));
        }
        Some(out)
    });
    match out {
        Some(o) => {
            OUTPUT.with(|b| *b.borrow_mut() = o);
            0
        }
        None => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(d: usize, start: &[f64], goal: &[f64], sub_k: f64, lazy: bool) -> Vec<f64> {
        let mut v = vec![d as f64, 72.0, 0.05, 15.0, lazy as u8 as f64, 1.0, sub_k, 1000.0, 200_000.0];
        v.extend(std::iter::repeat_n(1.0, d));
        v.extend(start);
        v.extend(goal);
        v.extend([1.0, 1.2, 1.0, 0.3, 0.0]);
        v
    }

    fn call(v: &[f64], f: extern "C" fn() -> i32) -> Vec<f64> {
        INPUT.with(|b| b.borrow_mut()[..v.len()].copy_from_slice(v));
        assert_eq!(f(), 0);
        OUTPUT.with(|o| o.borrow().clone())
    }

    #[test]
    fn solve_round_trip_matches_native() {
        let v = request(3, &[0.0, 36.0, 36.0], &[30.0, 36.0, 36.0], 0.0, true);
        let out = call(&v, solve);
        assert_eq!(out[0], 0.0, "found");
        let path_len = out[9] as usize;
        assert!(path_len > 1);
        // Same query natively.
        let r = parse(&v).unwrap();
        let p = problem::<3>(&r);
        let native = Searcher::new().solve(&p, [0, 36, 36], &Config::lazy().with_max_expansions(200_000));
        assert_eq!(out[1] as u32, native.cost);
        assert_eq!(path_len, native.path.len());
        assert_eq!(&out[14..17], &[0.0, 36.0, 36.0]);
    }

    #[test]
    fn sub_arm_and_eager_agree_on_cost() {
        let base = call(&request(4, &[0.0, 36.0, 36.0, 36.0], &[40.0, 30.0, 36.0, 42.0], 0.0, true), solve);
        let sub = call(&request(4, &[0.0, 36.0, 36.0, 36.0], &[40.0, 30.0, 36.0, 42.0], 2.0, true), solve);
        let eager = call(&request(4, &[0.0, 36.0, 36.0, 36.0], &[40.0, 30.0, 36.0, 42.0], 0.0, false), solve);
        assert_eq!(base[0], 0.0);
        assert_eq!((base[1], base[1]), (sub[1], eager[1]));
        assert!(sub[2] <= base[2], "sub-arm expands no more");
        assert!(sub[8] > 0.0, "sub-arm states reported");
    }

    #[test]
    fn cspace_validate_and_sample() {
        let v = request(2, &[0.0, 36.0], &[36.0, 36.0], 0.0, true);
        let grid = call(&v, cspace);
        assert_eq!(grid.len(), 72 * 72);
        assert!(grid.contains(&0.0) && grid.contains(&1.0));
        let chk = call(&v, validate);
        assert_eq!(chk.len(), 4);
        INPUT.with(|b| b.borrow_mut()[..v.len()].copy_from_slice(&v));
        assert_eq!(random_valid(7), 0);
        assert_eq!(output_len(), 2);
    }

    #[test]
    fn turn_penalty_and_shortcut_round_trip() {
        let mut v = request(3, &[0.0, 36.0, 36.0], &[30.0, 50.0, 20.0], 0.0, true);
        let plain = call(&v, solve);
        v.extend([20.0, 1.0]); // turn penalty 20, shortcut on
        let smooth = call(&v, solve);
        assert_eq!((plain[0], smooth[0]), (0.0, 0.0));
        assert!(smooth[12] <= plain[12], "fewer or equal turns");
        let (d, n, ne, ns) = (3, smooth[9] as usize, smooth[10] as usize, smooth[13] as usize);
        assert!(ns >= 2 && ns <= n);
        let wp = &smooth[14 + n * d + ne * 3..];
        assert_eq!(wp.len(), ns * d);
        assert_eq!(&wp[..3], &[0.0, 36.0, 36.0]);
    }

    #[test]
    fn fleet_round_trip() {
        INPUT.with(|b| b.borrow_mut()[..7].copy_from_slice(&[24.0, 14.0, 0.0, 10.0, 64.0, 0.0, 5.0]));
        assert_eq!(fleet_init(), 0);
        let grid = OUTPUT.with(|o| o.borrow().clone());
        assert_eq!(grid.len(), 2 + 24 * 14);
        assert_eq!(fleet_step(50), 0);
        let st = OUTPUT.with(|o| o.borrow().clone());
        assert_eq!(st[0], 50.0, "ticks");
        assert_eq!(st[5], 0.0, "no conflicts");
        assert!(st[1] > 0.0, "deliveries");
        assert_eq!(st[7], 10.0, "agents");
    }

    #[test]
    fn bad_requests_are_rejected() {
        INPUT.with(|b| b.borrow_mut()[0] = 9.0);
        assert_eq!(solve(), -1);
    }
}
