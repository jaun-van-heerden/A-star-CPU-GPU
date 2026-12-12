//! # lazystar
//!
//! A generic A* engine with lazy validity evaluation.
//!
//! A domain describes its problem by implementing [`Problem`]: states,
//! successors with costs, a heuristic and a goal predicate, plus optional vertex
//! and edge validity checks that may be expensive. The [`Searcher`] runs A* (or
//! weighted A*) with either [`Evaluation::Eager`] or [`Evaluation::Lazy`]
//! validity checking, and reuses its buffers across queries.
//!
//! ```
//! use lazystar::{Config, Cost, Problem, solve};
//!
//! /// Walk along the integer line from 0 to 10; 5 is blocked, so jump over it.
//! struct Line;
//! impl Problem for Line {
//!     type State = i32;
//!     fn successors(&self, s: &i32, out: &mut Vec<(i32, Cost)>) {
//!         out.extend([(s + 1, 1), (s - 1, 1), (s + 2, 3)]);
//!     }
//!     fn heuristic(&self, s: &i32) -> Cost { (10 - s).unsigned_abs() / 2 }
//!     fn is_goal(&self, s: &i32) -> bool { *s == 10 }
//!     fn vertex_valid(&self, s: &i32) -> bool { *s != 5 }
//! }
//!
//! let sol = solve(&Line, 0, &Config::default());
//! assert!(sol.found());
//! assert!(!sol.path.contains(&5));
//! ```
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod hash;
mod nodemap;
mod problem;
mod search;

pub use hash::{FxBuildHasher, FxHashMap, FxHashSet, FxHasher};
pub use problem::{Cost, Problem, INFINITE};
pub use search::{solve, Config, Evaluation, Searcher, Solution, Stats, Status, Weight};
