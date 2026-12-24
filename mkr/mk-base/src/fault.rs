//! A panic is a fault of the program. Where a thread's end is waited for, it is caught and told as an error: the run ends
//! with its message instead of waiting for ever.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

use anyhow::{Result, anyhow};

/// What a caught panic said.
pub fn said(p: &(dyn Any + Send)) -> &str {
    p.downcast_ref::<String>().map(String::as_str).or_else(|| p.downcast_ref::<&str>().copied()).unwrap_or("no message")
}

/// What `f` gives; its panic as an error of `what`.
pub fn caught<T>(what: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| Err(anyhow!("{what}: a fault of the program: {}", said(&*p))))
}

/// `all`, which ends with an error of `what` where it panics: who takes them does not mistake that for their end.
pub fn told<T>(what: &'static str, mut all: impl Iterator<Item = Result<T>>) -> impl Iterator<Item = Result<T>> {
    let mut over = false;
    std::iter::from_fn(move || {
        if over {
            return None;
        }
        caught(what, || Ok(all.next())).unwrap_or_else(|e| {
            over = true;
            Some(Err(e))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_that_panic_end_with_an_error() {
        let all = (0..5).map(|i| if i == 2 { panic!("no job {i}") } else { Ok(i) });
        let got: Vec<_> = told("the jobs", all).map(|r| r.map_err(|e| e.to_string())).collect();
        assert_eq!(got, [Ok(0), Ok(1), Err("the jobs: a fault of the program: no job 2".into())]);
    }
}
