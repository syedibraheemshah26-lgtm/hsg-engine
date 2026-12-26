//! RAM ceiling enforcement and process memory telemetry via sysinfo.
//!
//! The engine keeps a hard ceiling on active graph memory. When the estimate
//! approaches the ceiling, `SparseGraph::prune` drops stale low-weight edges
//! and cold nodes, and cold subgraphs can be spilled to disk (`persist`).

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

/// Supported RAM ceilings (bytes).
pub const RAM_CEILING_256: u64 = 256 * 1024 * 1024;
pub const RAM_CEILING_512: u64 = 512 * 1024 * 1024;
pub const RAM_CEILING_1G: u64 = 1024 * 1024 * 1024;
/// Default ceiling: 512 MB.
pub const DEFAULT_RAM_CEILING: u64 = RAM_CEILING_512;

/// Approximate bytes per graph node and per edge (vector + string + atomics).
/// Conservative over-estimates so pruning triggers before a real OOM.
pub fn bytes_per_node<const WORDS: usize>() -> u64 {
    (WORDS as u64 * 8) + 96
}

pub fn bytes_per_edge() -> u64 {
    72
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RamCeiling {
    Mb256,
    Mb512,
    Gb1,
}

impl RamCeiling {
    pub fn bytes(self) -> u64 {
        match self {
            RamCeiling::Mb256 => RAM_CEILING_256,
            RamCeiling::Mb512 => RAM_CEILING_512,
            RamCeiling::Gb1 => RAM_CEILING_1G,
        }
    }

    pub fn from_bytes(b: u64) -> Option<Self> {
        match b {
            RAM_CEILING_256 => Some(RamCeiling::Mb256),
            RAM_CEILING_512 => Some(RamCeiling::Mb512),
            RAM_CEILING_1G => Some(RamCeiling::Gb1),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            RamCeiling::Mb256 => "256 MB",
            RamCeiling::Mb512 => "512 MB",
            RamCeiling::Gb1 => "1 GB",
        }
    }
}

/// Tracks the engine's own memory ceiling and real process RSS.
pub struct MemoryMonitor {
    ceiling: AtomicU64,
    last_rss: AtomicU64,
}

impl MemoryMonitor {
    pub fn new(ceiling_bytes: u64) -> Self {
        Self {
            ceiling: AtomicU64::new(ceiling_bytes),
            last_rss: AtomicU64::new(0),
        }
    }

    pub fn ceiling(&self) -> u64 {
        self.ceiling.load(Ordering::Relaxed)
    }

    pub fn set_ceiling(&self, bytes: u64) {
        self.ceiling.store(bytes, Ordering::Relaxed);
    }

    /// Current process resident set size in bytes (0 if unavailable).
    pub fn sample_rss(&self) -> u64 {
        use sysinfo::{Pid, ProcessesToUpdate, System};
        let mut sys = System::new();
        let pid = Pid::from_u32(std::process::id());
        sys.refresh_processes(ProcessesToUpdate::Some(&[pid]));
        let rss = sys.process(pid).map(|p| p.memory()).unwrap_or(0);
        self.last_rss.store(rss, Ordering::Relaxed);
        rss
    }

    pub fn last_rss(&self) -> u64 {
        self.last_rss.load(Ordering::Relaxed)
    }

    /// True when the graph estimate is at/over the configured ceiling.
    pub fn over_ceiling(&self, estimated_graph_bytes: u64) -> bool {
        estimated_graph_bytes >= self.ceiling()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ceilings_round_trip() {
        for c in [RamCeiling::Mb256, RamCeiling::Mb512, RamCeiling::Gb1] {
            assert_eq!(RamCeiling::from_bytes(c.bytes()), Some(c));
        }
        assert_eq!(RamCeiling::Mb512.bytes(), 512 * 1024 * 1024);
    }

    #[test]
    fn monitor_respects_ceiling() {
        let m = MemoryMonitor::new(RAM_CEILING_256);
        assert!(!m.over_ceiling(RAM_CEILING_256 - 1));
        assert!(m.over_ceiling(RAM_CEILING_256));
        m.set_ceiling(RAM_CEILING_1G);
        assert!(!m.over_ceiling(RAM_CEILING_512));
    }

    #[test]
    fn rss_sample_is_reasonable() {
        let m = MemoryMonitor::new(DEFAULT_RAM_CEILING);
        let rss = m.sample_rss();
        // Any running process has a non-zero RSS on every supported OS.
        assert!(rss > 0);
    }
}
