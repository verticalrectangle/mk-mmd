//! Threads that have run out of solves of their own help with those still running: a running solve lays out a round of
//! small, equal pieces on its [`Board`], works through them itself, and whoever is free takes some.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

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
}

// SAFETY: `round` is written only by the board's owner, in `share`, before the round's ticket is out (release) and never
// before every piece of the round before is done; it is read only by who holds a piece of the round (acquire).
unsafe impl Sync for Board {}

fn nothing(_: *const (), _: usize) {}

impl Default for Board {
    fn default() -> Board {
        let round = UnsafeCell::new(Round { what: std::ptr::null(), piece: nothing });
        Board { ticket: AtomicU64::new(0), done: AtomicU32::new(0), round }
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
            unsafe { piece(what, i) };
            self.done.fetch_add(1, Ordering::Release);
        }
        while self.done.load(Ordering::Acquire) < n as u32 {
            std::hint::spin_loop();
        }
    }

    /// Do one piece if there is one to take.
    pub fn help(&self) -> bool {
        let Some(i) = self.take() else { return false };
        // SAFETY: the piece is ours, so its round cannot end, nor `round` change, before `done` counts it.
        unsafe {
            let r = *self.round.get();
            (r.piece)(r.what, i);
        }
        self.done.fetch_add(1, Ordering::Release);
        true
    }
}
