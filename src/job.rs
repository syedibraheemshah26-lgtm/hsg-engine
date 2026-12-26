//! Cooperative pause / stop / progress control shared by long-running jobs.
//!
//! Both the training loop (rayon chunks) and the crawler (page loop) poll a
//! [`Control`] at natural boundaries. `pause` blocks the workers in place
//! (no work is lost), `stop` makes them return early; the partial result
//! stays in the graph and is autosaved by the server.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::time::Duration;

pub const RUN: u8 = 0;
pub const PAUSE: u8 = 1;
pub const STOP: u8 = 2;

#[derive(Debug, Default)]
pub struct Control {
    state: AtomicU8,
    done: AtomicU64,
    total: AtomicU64,
}

impl Control {
    pub fn new(total: u64) -> Self {
        Self {
            state: AtomicU8::new(RUN),
            done: AtomicU64::new(0),
            total: AtomicU64::new(total),
        }
    }

    pub fn set_total(&self, total: u64) {
        self.total.store(total, Ordering::Relaxed);
    }

    pub fn add(&self, n: u64) {
        self.done.fetch_add(n, Ordering::Relaxed);
    }

    pub fn progress(&self) -> (u64, u64) {
        (
            self.done.load(Ordering::Relaxed),
            self.total.load(Ordering::Relaxed),
        )
    }

    pub fn state(&self) -> u8 {
        self.state.load(Ordering::Relaxed)
    }

    pub fn pause(&self) {
        let _ = self
            .state
            .compare_exchange(RUN, PAUSE, Ordering::Relaxed, Ordering::Relaxed);
    }

    pub fn resume(&self) {
        let _ = self
            .state
            .compare_exchange(PAUSE, RUN, Ordering::Relaxed, Ordering::Relaxed);
    }

    pub fn stop(&self) {
        self.state.store(STOP, Ordering::Relaxed);
    }

    pub fn is_paused(&self) -> bool {
        self.state() == PAUSE
    }

    pub fn is_stopped(&self) -> bool {
        self.state() == STOP
    }

    /// Block while paused. Returns `true` when the job should stop.
    pub fn wait_if_paused(&self) -> bool {
        loop {
            match self.state() {
                RUN => return false,
                STOP => return true,
                _ => std::thread::sleep(Duration::from_millis(20)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pause_resume_stop_transitions() {
        let c = Control::new(10);
        assert_eq!(c.state(), RUN);
        assert!(!c.wait_if_paused(), "running never blocks");
        c.pause();
        assert!(c.is_paused());
        // wait_if_paused blocks while paused, so resume from another thread.
        let c2 = std::sync::Arc::new(c);
        let c3 = c2.clone();
        let h = std::thread::spawn(move || c3.wait_if_paused());
        let c = c2;
        std::thread::sleep(Duration::from_millis(30));
        assert!(!h.is_finished(), "should still be blocked while paused");
        c.resume();
        assert!(!h.join().unwrap(), "resume lets the waiter through");
        c.stop();
        assert!(c.is_stopped());
        assert!(c.wait_if_paused(), "stopped should signal stop");
    }

    #[test]
    fn stop_wins_over_pause() {
        let c = Control::new(0);
        c.pause();
        c.stop();
        assert!(c.is_stopped());
        c.resume(); // must not clear a stop
        assert!(c.is_stopped());
    }
}
