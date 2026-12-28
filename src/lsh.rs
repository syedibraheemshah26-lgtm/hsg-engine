//! Multi-probe Bit-Sampling LSH index.
//!
//! Each of `L` tables samples `K` deterministic bit positions from the
//! HyperVector and maps them to a bucket (2^K buckets per table). Queries scan
//! the buckets of their own buckets across all tables, then compute exact
//! POPCNT Hamming distances to rank candidates — no float comparisons.

use crate::hypervector::HyperVector;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub const DEFAULT_TABLES: usize = 16;
pub const DEFAULT_SAMPLES: usize = 12;
pub const DEFAULT_BUCKETS: usize = 1 << DEFAULT_SAMPLES;
/// Hard cap on the number of node IDs probed from any single table bucket.
/// Bucket occupancy grows with graph size (~N / DEFAULT_BUCKETS); capping the
/// probe depth keeps candidate collection and lookup latency flat at 300k-1M+
/// nodes instead of degrading linearly with the corpus. The most recently
/// inserted IDs are probed first because hot context nodes are allocated late.
pub const MAX_BUCKET_PROBE: usize = 256;

/// Identity hasher for integer bucket keys (fast, deterministic).
#[derive(Default)]
struct IdentityHasher(u64);
impl Hasher for IdentityHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut v = 0u64;
        for (i, &b) in bytes.iter().enumerate() {
            v |= (b as u64) << ((i % 8) * 8);
        }
        self.0 = v;
    }
    fn write_u32(&mut self, v: u32) {
        self.0 = v as u64;
    }
}
type IntMap<V> = HashMap<u64, V, BuildHasherDefault<IdentityHasher>>;

pub struct LshIndex<const WORDS: usize> {
    tables: Vec<IntMap<Vec<u32>>>,
    bit_positions: Vec<Vec<usize>>,
}

impl<const WORDS: usize> LshIndex<WORDS> {
    pub fn new(seed: u64) -> Self {
        let mut tables = Vec::with_capacity(DEFAULT_TABLES);
        let mut bit_positions = Vec::with_capacity(DEFAULT_TABLES);
        for t in 0..DEFAULT_TABLES {
            tables.push(IntMap::default());
            bit_positions.push(HyperVector::<WORDS>::lsh_bit_positions(
                seed.wrapping_add(t as u64).wrapping_mul(0x9E3779B97F4A7C15),
                DEFAULT_SAMPLES,
            ));
        }
        Self { tables, bit_positions }
    }

    #[inline]
    fn bucket_key<const W: usize>(bits: &[usize], v: &HyperVector<W>) -> u64 {
        let mut key = 0u64;
        for (j, &pos) in bits.iter().enumerate() {
            let bit = (v.words[pos / 64] >> (pos % 64)) & 1;
            key |= bit << j;
        }
        key
    }

    /// Index a node ID under its vector fingerprint.
    pub fn insert(&mut self, node_id: u32, v: &HyperVector<WORDS>) {
        for t in 0..self.tables.len() {
            let key = Self::bucket_key(&self.bit_positions[t], v);
            self.tables[t].entry(key).or_default().push(node_id);
        }
    }

    /// Collect unique candidate node IDs matching the query across all tables.
    ///
    /// Dedupe is sort + `dedup_unstable` (O(C log C)) instead of a linear
    /// `seen.contains` scan per id (O(C^2)), and each table probes at most
    /// `MAX_BUCKET_PROBE` ids, so candidate collection stays bounded as the
    /// graph grows. IDs are returned in ascending order, which makes downstream
    /// ranking deterministic.
    pub fn candidates(&self, query: &HyperVector<WORDS>) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        for t in 0..self.tables.len() {
            let key = Self::bucket_key(&self.bit_positions[t], query);
            if let Some(bucket) = self.tables[t].get(&key) {
                // Newest-first probe: hot context nodes are allocated late.
                let probe = bucket.len().min(MAX_BUCKET_PROBE);
                for &id in bucket[bucket.len() - probe..].iter() {
                    out.push(id);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    pub fn len(&self) -> usize {
        self.tables.iter().map(|t| t.values().map(|v| v.len()).sum::<usize>()).sum::<usize>() / self.tables.len().max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.tables.iter().all(|t| t.is_empty())
    }

    /// Approximate bytes held by the index, counted from live entries so the
    /// figure shrinks as pruning reclaims buckets. Used by the graph's memory
    /// estimate so LSH growth is accounted for alongside nodes and edges.
    pub fn estimated_bytes(&self) -> u64 {
        let mut bytes = 0u64;
        for table in &self.tables {
            // One bucket header (key + vec header) per live bucket, plus the
            // node-id slots it holds.
            bytes += table.len() as u64 * 40;
            for bucket in table.values() {
                bytes += bucket.len() as u64 * 4;
            }
        }
        // Per-table bit-position samples.
        bytes += (self.tables.len() * DEFAULT_SAMPLES) as u64 * 8;
        bytes
    }

    /// Drop node ids that are no longer in `live` from every bucket and shrink
    /// the maps/vectors so the memory is actually reclaimed. Called by pruning
    /// so removed nodes do not keep occupying LSH memory or producing dead
    /// candidates.
    pub fn compact(&mut self, live: &std::collections::HashSet<u32>) -> usize {
        let mut removed = 0usize;
        for table in &mut self.tables {
            table.retain(|_, bucket| {
                let before = bucket.len();
                bucket.retain(|id| live.contains(id));
                removed += before - bucket.len();
                bucket.shrink_to_fit();
                !bucket.is_empty()
            });
            table.shrink_to_fit();
        }
        removed
    }

    /// Rebuild the index from scratch from `(node_id, vector)` pairs, dropping
    /// stale duplicates that repeated inserts may have left behind.
    pub fn rebuild(&mut self, entries: &[(u32, HyperVector<WORDS>)]) {
        for table in &mut self.tables {
            table.clear();
        }
        for (id, v) in entries {
            self.insert(*id, v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lsh_scales_cleanly_and_finds_near_neighbors() {
        let mut index = LshIndex::<32>::new(1);
        let target = HyperVector::<32>::from_seed(b"needle", 5);
        for id in 0..200u32 {
            let v = HyperVector::<32>::from_seed(format!("hay{id}").as_bytes(), 5);
            if id == 77 {
                index.insert(id, &target);
            } else {
                index.insert(id, &v);
            }
        }
        let cands = index.candidates(&target);
        assert!(cands.contains(&77), "exact match must be a candidate");
        // Exact Hamming ranking over candidates.
        let mut best: Vec<(u32, u32)> = cands
            .iter()
            .map(|&id| {
                let v = if id == 77 {
                    target.clone()
                } else {
                    HyperVector::<32>::from_seed(format!("hay{id}").as_bytes(), 5)
                };
                (id, target.hamming_distance(&v))
            })
            .collect();
        best.sort_by_key(|&(_, d)| d);
        assert_eq!(best[0].0, 77);
        assert!(best.iter().take(3).any(|&(id, _)| id == 77));
    }

    #[test]
    fn every_vector_is_retrievable_by_exact_match() {
        let mut index = LshIndex::<16>::new(9);
        let v = HyperVector::<16>::from_seed(b"only", 9);
        index.insert(3, &v);
        assert_eq!(index.candidates(&v), vec![3]);
    }

    #[test]
    fn compact_drops_dead_ids_and_shrinks_estimate() {
        let mut index = LshIndex::<32>::new(5);
        for id in 0..64u32 {
            let v = HyperVector::<32>::from_seed(format!("v{id}").as_bytes(), 5);
            index.insert(id, &v);
        }
        let before = index.estimated_bytes();
        let live: std::collections::HashSet<u32> = (0..8u32).collect();
        let removed = index.compact(&live);
        assert!(removed > 0, "dead ids must be removed");
        assert!(index.estimated_bytes() < before, "estimate must shrink");
        for id in 0..8u32 {
            let v = HyperVector::<32>::from_seed(format!("v{id}").as_bytes(), 5);
            assert_eq!(index.candidates(&v), vec![id]);
        }
        for id in 8..64u32 {
            let v = HyperVector::<32>::from_seed(format!("v{id}").as_bytes(), 5);
            assert!(
                !index.candidates(&v).contains(&id),
                "dead id {id} must not resurface"
            );
        }
    }
}
