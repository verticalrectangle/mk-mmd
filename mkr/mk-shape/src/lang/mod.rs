//! The language of shape files: Python's syntax and meaning without classes, files, network and clock; numpy's arrays
//! under numpy's names; the host's functions for everything that is not maths.
//!
//! ```ignore
//! let mut engine = Engine::new();
//! let run = engine.run(&source, "mug.shape", &params, &mut host)?;   // Err: lang::Error, says file, line, column
//! run.name("height");                                               // a top-level name's value
//! run.steps;                                                        // every top-level statement, and whether it ran
//! engine.run(&edited, "mug.shape", &params, &mut host)?;             // runs only what the edit reaches
//! engine.run(&edited, "mug.shape", &moved, &mut host)?;              // the same for a parameter or `t`
//! ```
//!
//! **What runs again.** Each top-level statement keeps its results with its source and the statements its values came
//! from. It is run again when its text changed, or when something it read was made anew. A statement that changes what an
//! earlier one made (`out.append(...)`, `v[0] = ...`, a draw from a random stream) is tied to it: neither is kept without
//! the other. `t` and the parameters are inputs like any other, so asking for another moment runs what depends on `t`
//! and nothing else: [`Run::reads`] says which names do.
//!
//! **Its own**: `param`, `record(a=1)` (attributes, by reference), `@cached` (a function's results are kept for the same
//! arguments, as long as what it read stands; they are not to be changed), `spectral`, `moved`, `hashed`, and vectors:
//! an array of 2 to 4 numbers has `.x`, `.length`, `.cross(b)`.
//!
//! **Left out**, each an error that says what to write instead: classes, `with`, `yield`, `global`, other decorators, `async`.
//! Whole numbers are 64 bits; an array holds `f64`, `i64` or flags; `float32` rounds to it.
//!
//! **Threads.** An engine and its values stay on one thread. Work over many parameters: one engine a thread.
//!
//! | File | What |
//! |---|---|
//! | [`ast`] | the tree, names bound to slots: what `formula/` compiles |
//! | `lex`, `parse` | source to tree |
//! | [`value`], `dict` | values |
//! | [`array`] | arrays of any rank: views, broadcasting, indexing |
//! | `native`, `np`, `methods`, `linalg`, `more` | the functions of the language and of `np`, `math` |
//! | [`vm`] | running |
//! | `typed` | functions that only compute, run as typed code |
//! | `plain` | expressions that only read and reckon, run the short way |
//! | `blas` | `@` to the last bit |
//! | `later` | whole expressions over large arrays, done in one go |
//! | [`engine`] | statements kept over an edit, parameters, budgets |
//! | `cache` | what `@cached` functions gave, and what that hung on |
//! | `sweep` | frees what only holds itself |
//! | [`host`] | the program around it |

pub mod array;
pub mod ast;
pub mod dict;
pub mod engine;
pub mod error;
pub mod host;
pub mod value;
pub mod vm;

mod bind;
mod blas;
mod cache;
pub mod classes;
mod index;
mod lanes;
mod later;
mod lex;
mod linalg;
mod methods;
mod more;
mod native;
mod np;
mod ops;
mod parse;
mod plain;
mod sweep;
mod typed;
pub(crate) use sweep::record;
mod words;
mod watch;
pub use watch::on_over;
pub(crate) use bind::params;

pub use array::Array;
pub use dict::{Dict, Watch};
pub use engine::{Budget, Engine, Param, Run, Step};
pub use error::{Error, Place, Res, error, fail, nearest, type_error, value_error};
pub use host::{At, Bare, Call, Host};
pub use value::{Func, Handle, Value};
pub use vm::Vm;
