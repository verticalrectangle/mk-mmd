//! Threads that have run out of solves of their own help with those still running: a running solve lays out a round of
//! small, equal pieces on its [`Board`], works through them itself, and whoever is free takes some.

use std::any::Any;
use std::cell::UnsafeCell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Do piece `i` of the round at `what`.
pub type Piece = unsafe fn(what: *const (), i: usize);

#[derive(Clone, Copy)]
struct Round {
    what: *const (),
    piece: Piece,
}

/// One round of pieces at a time. `ticket` is the round's number, how many pieces it has and the next to be taken
/// (32, 16 and 16 bits): whoever moves the last number on by one has that piece.
pub struct Board {
    ticket: AtomicU64,
    done: AtomicU32,
    round: UnsafeCell<Round>,
    fault: Fault,
}

/// The first panic of threads that are waited for: kept until all of them are done, then raised where they are waited for.
#[derive(Default)]
struct Fault {
    any: AtomicBool,
    what: Mutex<Option<Box<dyn Any + Send>>>,
}

impl Fault {
    fn keep(&self, f: impl FnOnce()) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(f)) {
            self.what.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(p);
            self.any.store(true, Ordering::Release);
        }
    }

    fn any(&self) -> bool {
        self.any.load(Ordering::Acquire)
    }

    fn raise(&self) {
        if self.any() && let Some(p) = self.what.lock().unwrap_or_else(|e| e.into_inner()).take() {
            resume_unwind(p);
        }
    }
}

// SAFETY: `round` is written only by the board's owner, in `share`, before the round's ticket is out (release) and never
// before every piece of the round before is done; it is read only by who holds a piece of the round (acquire).
unsafe impl Sync for Board {}

fn nothing(_: *const (), _: usize) {}

impl Default for Board {
    fn default() -> Board {
        let round = UnsafeCell::new(Round { what: std::ptr::null(), piece: nothing });
        Board { ticket: AtomicU64::new(0), done: AtomicU32::new(0), round, fault: Fault::default() }
    }
}

impl Board {
    fn take(&self) -> Option<usize> {
        let mut t = self.ticket.load(Ordering::Acquire);
        loop {
            let (i, n) = (t & 0xffff, t >> 16 & 0xffff);
            if i >= n {
                return None;
            }
            match self.ticket.compare_exchange_weak(t, t + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(i as usize),
                Err(now) => t = now,
            }
        }
    }

    /// Do the `n` pieces of a round, with whoever helps; back when all are done.
    ///
    /// # Safety
    /// Only the board's owner calls this. `piece(what, i)` for the i in 0..n may run at once on several threads; what
    /// it reads stays as it is until this returns.
    pub unsafe fn share(&self, n: usize, what: *const (), piece: Piece) {
        debug_assert!(n < 0xffff);
        self.done.store(0, Ordering::Relaxed);
        // SAFETY: every piece of the last round is done and its ticket is used up: nobody reads `round`.
        unsafe { *self.round.get() = Round { what, piece } };
        let number = (self.ticket.load(Ordering::Relaxed) >> 32) + 1;
        self.ticket.store(number << 32 | (n as u64) << 16, Ordering::Release);
        while let Some(i) = self.take() {
            // SAFETY: the caller's word.
            self.fault.keep(|| unsafe { piece(what, i) });
            self.done.fetch_add(1, Ordering::Release);
        }
        while self.done.load(Ordering::Acquire) < n as u32 {
            std::hint::spin_loop();
        }
        self.fault.raise();
    }

    /// Do one piece if there is one to take.
    pub fn help(&self) -> bool {
        let Some(i) = self.take() else { return false };
        // SAFETY: the piece is ours, so its round cannot end, nor `round` change, before `done` counts it.
        self.fault.keep(|| unsafe {
            let r = *self.round.get();
            (r.piece)(r.what, i);
        });
        self.done.fetch_add(1, Ordering::Release);
        true
    }
}

/// Do the `n` jobs side by side on every processor thread, each with a board of its own: a thread with no job left to
/// start helps those still running. A job's panic is this one's, once those running are done.
pub fn all(n: usize, job: impl Fn(usize, &Board) + Sync) {
    let boards: Vec<Board> = (0..n).map(|_| Board::default()).collect();
    let (running, next) = (AtomicUsize::new(n), AtomicUsize::new(0));
    let fault = Fault::default();
    let work = || {
        loop {
            let j = next.fetch_add(1, Ordering::Relaxed);
            if j >= n {
                break;
            }
            if !fault.any() {
                fault.keep(|| job(j, &boards[j]));
            }
            running.fetch_sub(1, Ordering::Release);
        }
        // nothing left to start: help the jobs still running
        let mut idle = 0;
        while running.load(Ordering::Acquire) > 0 {
            let mut helped = false;
            for b in &boards {
                while b.help() {
                    helped = true;
                }
            }
            idle = if helped { 0 } else { idle + 1 };
            if idle > 2000 {
                std::thread::yield_now(); // (another program may want the processor more)
            } else {
                std::hint::spin_loop();
            }
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    std::thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(work);
        }
        work();
    });
    fault.raise();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    /// What `f` panicked with; it has ten seconds.
    fn fault(f: impl FnOnce() + Send + 'static) -> String {
        let (told, hear) = channel();
        std::thread::spawn(move || told.send(std::thread::spawn(f).join().unwrap_err()));
        let p = hear.recv_timeout(Duration::from_secs(10)).expect("it waits for ever for the thread that panicked");
        p.downcast_ref::<&str>().map_or_else(|| "?".into(), |s| s.to_string())
    }

    #[test]
    fn a_job_that_panics_ends_them_all() {
        assert_eq!(fault(|| all(50, |j, _| if j == 7 { panic!("the seventh") })), "the seventh");
    }

    #[test]
    fn a_piece_that_panics_ends_its_round() {
        unsafe fn piece(_: *const (), i: usize) {
            std::thread::sleep(Duration::from_millis(2)); // time for the others to take theirs
            assert!(i != 3, "the third piece");
        }
        // SAFETY: a piece reads nothing.
        let round = || all(1, |_, b| unsafe { b.share(40, std::ptr::null(), piece) });
        assert_eq!(fault(round), "the third piece");
    }
}
