//! What is on the card now, for the one sentence said when it is lost.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// What each submission not yet done is of, the oldest first, and how many there were.
struct Now {
    given: u64,
    out: VecDeque<(u64, Arc<str>)>,
}

static NOW: Mutex<Now> = Mutex::new(Now { given: 0, out: VecDeque::new() });

thread_local! {
    /// What this thread is recording.
    static RECORDING: RefCell<Arc<str>> = RefCell::new("".into());
}

fn now() -> MutexGuard<'static, Now> {
    NOW.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Say what the work this thread records from here on draws ("the effect blur on frame 12"), in the words a person knows
/// it by.
pub fn drawing(what: impl Into<Arc<str>>) {
    RECORDING.set(what.into());
}

/// What is being recorded.
pub(crate) fn recording() -> Arc<str> {
    RECORDING.with_borrow(Arc::clone)
}

/// A submission about to go to the card, of `what`: its number, for `done`.
pub(crate) fn given(what: Arc<str>) -> u64 {
    let mut n = now();
    n.given += 1;
    let number = n.given;
    n.out.push_back((number, what));
    number
}

/// The submission numbered `n` is done, and all before it.
pub(crate) fn done(number: u64) {
    let mut n = now();
    while n.out.front().is_some_and(|(i, _)| *i <= number) {
        n.out.pop_front();
    }
}

/// The sentence said when the card is lost, `why` in the driver's words: the oldest work it had not finished is what it
/// was lost over.
pub fn sentence(why: &str) -> String {
    let oldest = now().out.front().map(|(_, w)| w.clone());
    let what = oldest.unwrap_or_else(recording);
    let what = if what.is_empty() { String::new() } else { format!(" while drawing {what}") };
    if why.to_lowercase().contains("memory") {
        format!("the graphics card ran out of memory{what}")
    } else {
        format!("the graphics card stopped answering{what}, and nothing more is drawn: what it was given takes too long, or its driver failed")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_oldest_work_still_out_is_named() {
        drawing("frame 4, the effect of a.wgsl");
        let a = given(recording());
        drawing("frame 5, the effect of b.wgsl");
        given(recording());
        assert!(sentence("Device is lost").contains("while drawing frame 4, the effect of a.wgsl,"));
        done(a);
        assert!(sentence("Device is lost").contains("frame 5, the effect of b.wgsl"));
        assert!(sentence("Not enough memory left.").starts_with("the graphics card ran out of memory while drawing frame 5"));
    }
}
