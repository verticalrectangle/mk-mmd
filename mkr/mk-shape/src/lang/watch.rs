//! A run that takes too long is stopped by the interpreter between two steps ([`super::engine::Budget`]). One word can take
//! as long by itself, and nothing asks the time within it: a program somebody waits for names here what is to be done then.
//! It is told the line, and has to end: the run's thread does not come back.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use super::ast::{Piece, Span};

type Over = Box<dyn Fn(&str) + Send + Sync>;
static OVER: OnceLock<Over> = OnceLock::new();
static RUNS: Mutex<Vec<Run>> = Mutex::new(Vec::new());

struct Run {
    until: Instant,
    limit: Duration,
    word: Arc<Word>,
}
struct Word {
    /// The span of the word in the text, or [`NOWHERE`].
    at: AtomicU64,
    text: Mutex<Text>,
}
#[derive(Default)]
struct Text {
    file: String,
    text: String,
    line: u32,
}
const NOWHERE: u64 = u64::MAX;

/// What to do with a run that does not end in its time; it gets what to say. For programs, once.
pub fn on_over(f: impl Fn(&str) + Send + Sync + 'static) {
    if OVER.set(Box::new(f)).is_ok() {
        std::thread::spawn(look);
    }
}
fn look() {
    loop {
        std::thread::sleep(Duration::from_millis(100));
        let late = {
            let runs = RUNS.lock().unwrap_or_else(PoisonError::into_inner);
            let now = Instant::now();
            runs.iter().filter(|r| now > r.until).find_map(|r| {
                let at = r.word.at.load(Relaxed);
                if at == NOWHERE {
                    return None;
                }
                let t = r.word.text.lock().unwrap_or_else(PoisonError::into_inner);
                let piece = Piece { file: t.file.as_str().into(), text: t.text.as_str().into(), line: t.line.into() };
                let at = Span { from: (at >> 32) as u32, to: at as u32 };
                let ((line, column), said) = (piece.place(at), piece.source(at).lines().next().unwrap_or(""));
                Some(format!("{}:{line}:{column}: BudgetError: the file runs longer than {} s, and was stopped in this:\n    {said}", t.file, r.limit.as_secs_f64()))
            })
        };
        if let (Some(says), Some(over)) = (late, OVER.get()) {
            over(&says);
            return;
        }
    }
}

/// The statement, and in it the word, a watched run is in. Entering one is cheap: the text is copied only when it is another statement's.
pub(super) struct Watch {
    word: Arc<Word>,
    piece: Cell<*const Piece>,
}
/// Where the run was before.
pub(super) struct Before(Option<(Text, *const Piece)>, u64);

impl Watch {
    /// None when nobody asked for it.
    pub(super) fn new(limit: Duration) -> Option<Watch> {
        OVER.get()?;
        let word = Arc::new(Word { at: AtomicU64::new(NOWHERE), text: Mutex::default() });
        // the interpreter itself comes first
        let until = Instant::now() + limit + Duration::from_secs(1);
        RUNS.lock().unwrap_or_else(PoisonError::into_inner).push(Run { until, limit, word: word.clone() });
        Some(Watch { word, piece: Cell::new(std::ptr::null()) })
    }
    pub(super) fn enter(&self, piece: &Piece, at: Span) -> Before {
        let mut old = None;
        if !std::ptr::eq(self.piece.get(), piece) {
            let new = Text { file: piece.file.to_string(), text: piece.text.to_string(), line: piece.line.get() };
            let text = std::mem::replace(&mut *self.word.text.lock().unwrap_or_else(PoisonError::into_inner), new);
            old = Some((text, self.piece.replace(piece)));
        }
        Before(old, self.word.at.swap((at.from as u64) << 32 | at.to as u64, Relaxed))
    }
    pub(super) fn back(&self, Before(old, at): Before) {
        // the statement stays known if the run was in none before: the next word is most often of the same
        if at != NOWHERE && let Some((text, piece)) = old {
            *self.word.text.lock().unwrap_or_else(PoisonError::into_inner) = text;
            self.piece.set(piece);
        }
        self.word.at.store(at, Relaxed);
    }
}
impl Drop for Watch {
    fn drop(&mut self) {
        RUNS.lock().unwrap_or_else(PoisonError::into_inner).retain(|r| !Arc::ptr_eq(&r.word, &self.word));
    }
}
