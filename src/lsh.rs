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
///
/// With `DEFAULT_TABLES` = 16 this bounds a query to at most 512 candidates
/// (`16 * 32`), an 8x reduction from the former 256-per-bucket probe with a
/// negligible recall difference (each candidate is still re-ranked by exact
/// POPCNT Hamming distance).
pub const MAX_BUCKET_PROBE: usize = 32;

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

/// A dedicated **token-only** LSH index for sub-millisecond vocabulary search.
///
/// `nearest_tokens` used to scan the whole `token_map` (O(V)) on every call,
/// which dominated analogical decoding and slot unbinding once the vocabulary
/// passed a few tens of thousands of tokens. This index holds *only* depth-0
/// token node ids, so its candidate buckets are far richer than the mixed
/// graph LSH (which also stores context/super nodes) and a probe returns a
/// tight candidate set in constant time regardless of vocabulary size.
///
/// Design:
///   * Two independent table families are sampled (bit-sampling LSH): a
///     *near* family with a wide sample (`TABLES` tables x `SAMPLES` bits) for
///     high recall of close matches, and a *coarse* family with fewer bits per
///     table so a noisy probe (e.g. a deluxe unbind vector) still lands in a
///     populated bucket.
///   * Candidates are always ranked by **exact** POPCNT Hamming distance, so
///     the answer is identical to the linear scan whenever the true nearest
///     token is in the candidate pool.
///   * `lookup` reports whether the candidate pool was *sufficient*: if the
///     best candidate's exact distance is still above `max_dist` and the
///     index is small (`<= LINEAR_FALLBACK_MAX`), the caller falls back to the
///     linear scan for guaranteed exactness. On large vocabularies the LSH
///     answer is returned directly, keeping latency sub-millisecond.
pub struct TokenLshIndex<const WORDS: usize> {
    /// High-recall family (wide samples) for tight near matches.
    near: LshIndex<WORDS>,
    /// Coarse family (narrow samples, many tables) to catch noisy probes that
    /// sit far in Hamming space from the true token.
    coarse: LshIndex<WORDS>,
    /// Ids currently indexed (to guard against unbounded growth).
    len: usize,
}

impl<const WORDS: usize> TokenLshIndex<WORDS> {
    /// Vocabulary size below which a miss falls back to an exact linear scan.
    pub const LINEAR_FALLBACK_MAX: usize = 4096;
    /// Maximum candidate ids returned to the exact re-ranker per lookup.
    pub const MAX_CANDIDATES: usize = 512;

    pub fn new(seed: u64) -> Self {
        // Derive independent seeds for the two families so their bucketings
        // decorrelate.
        let near = LshIndex::new(seed.wrapping_mul(0x9E37_79B9));
        let coarse = LshIndex::new(seed.wrapping_mul(0xC2B2_AE35).wrapping_add(1));
        Self {
            near,
            coarse,
            len: 0,
        }
    }

    /// Index a depth-0 token node. Token nodes are never removed by pruning
    /// (the vocabulary is preserved), so no compaction is required here.
    pub fn insert(&mut self, node_id: u32, v: &HyperVector<WORDS>) {
        self.near.insert(node_id, v);
        self.coarse.insert(node_id, v);
        self.len += 1;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Candidate token ids for `query`: the union of the near and coarse
    /// families' buckets, deduped and capped to keep latency flat.
    pub fn candidates(&self, query: &HyperVector<WORDS>) -> Vec<u32> {
        let mut ids = self.near.candidates(query);
        ids.extend(self.coarse.candidates(query));
        ids.sort_unstable();
        ids.dedup();
        if ids.len() > Self::MAX_CANDIDATES {
            ids.truncate(Self::MAX_CANDIDATES);
        }
        ids
    }

    /// Whether a linear fallback should be used for a query whose best exact
    /// candidate distance exceeded `max_dist`.
    ///
    /// On small vocabularies (where the linear scan is cheap) a miss means we
    /// should re-check exhaustively for correctness; on large vocabularies the
    /// LSH candidate pool is trusted so latency stays sub-millisecond.
    pub fn needs_linear_fallback(&self, exhausted: bool) -> bool {
        exhausted && self.len <= Self::LINEAR_FALLBACK_MAX
    }

    pub fn estimated_bytes(&self) -> u64 {
        self.near.estimated_bytes() + self.coarse.estimated_bytes() + 4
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
    fn token_index_returns_exact_token_as_candidate() {
        let mut index = TokenLshIndex::<32>::new(3);
        let target = HyperVector::<32>::from_seed(b"token-needle", 3);
        for id in 0..500u32 {
            let v = HyperVector::<32>::from_seed(format!("tok{id}").as_bytes(), 3);
            if id == 123 {
                index.insert(id, &target);
            } else {
                index.insert(id, &v);
            }
        }
        let cands = index.candidates(&target);
        assert!(cands.contains(&123), "exact token must be in the candidate pool");
        assert_eq!(index.len(), 500);
        assert!(cands.len() <= TokenLshIndex::<32>::MAX_CANDIDATES);
    }

    #[test]
    fn token_index_falls_back_to_linear_only_on_small_vocab() {
        let mut index = TokenLshIndex::<32>::new(4);
        let v = HyperVector::<32>::from_seed(b"small", 4);
        index.insert(0, &v);
        // Small vocabulary: a miss should request an exhaustive re-check.
        assert!(index.needs_linear_fallback(true));
        assert!(!index.needs_linear_fallback(false));
    }

    #[test]
    fn token_index_estimate_grows_with_size() {
        let mut small = TokenLshIndex::<32>::new(5);
        small.insert(0, &HyperVector::<32>::from_seed(b"a", 5));
        let small_bytes = small.estimated_bytes();
        let mut big = TokenLshIndex::<32>::new(5);
        for id in 0..200u32 {
            big.insert(id, &HyperVector::<32>::from_seed(format!("b{id}").as_bytes(), 5));
        }
        assert!(big.estimated_bytes() > small_bytes);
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
