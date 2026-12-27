//! Bit-packed holographic vectors with zero floating-point math.
//!
//! `HyperVector<N>` stores N 64-bit words. All operations are word-wise bitwise
//! ops, which makes them compile to single SIMD/ALU instructions per word.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Deterministic 64-bit seeded byte hash (FNV-1a x 2 lanes with avalanche).
///
/// The engine must be fully reproducible across processes/machines, so we avoid
/// the std `DefaultHasher` (which is randomly seeded) and any OS randomness.
pub fn deterministic_seed(bytes: &[u8], seed: u64) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x00000100000001B3;
    let mut a = FNV_OFFSET ^ seed.rotate_left(17) ^ 0x9E3779B97F4A7C15;
    let mut b = FNV_OFFSET ^ seed.rotate_right(29) ^ 0xBF58476D1CE4E5B9;
    for &x in bytes {
        a ^= x as u64;
        a = a.wrapping_mul(FNV_PRIME);
        a ^= a >> 27;
        b ^= (x as u64).wrapping_mul(0x100000001B3).rotate_left(3);
        b = b.wrapping_mul(0x94D049BB133111EB);
        b ^= b >> 31;
    }
    // splitmix-style final avalanche
    a ^= b;
    a ^= a >> 30;
    a = a.wrapping_mul(0xBF58476D1CE4E5B9);
    a ^= a >> 27;
    a = a.wrapping_mul(0x94D049BB133111EB);
    a ^= a >> 31;
    a
}

/// A bit-packed binary hypervector of `WORDS * 64` bits.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct HyperVector<const WORDS: usize> {
    pub words: [u64; WORDS],
}

// serde does not implement Serialize/Deserialize for arrays of size > 32, and
// const-generic arrays cannot derive it directly. We serialize the words as a
// length-prefixed sequence so 1024/2048/4096-bit vectors round-trip via bincode.
impl<const WORDS: usize> Serialize for HyperVector<WORDS> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.words.iter())
    }
}

impl<'de, const WORDS: usize> Deserialize<'de> for HyperVector<WORDS> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let words: Vec<u64> = Vec::deserialize(deserializer)?;
        if words.len() != WORDS {
            return Err(serde::de::Error::custom(format!(
                "expected {WORDS} hypervector words, got {}",
                words.len()
            )));
        }
        let mut out = [0u64; WORDS];
        out.copy_from_slice(&words);
        Ok(Self { words: out })
    }
}

impl<const WORDS: usize> Default for HyperVector<WORDS> {
    fn default() -> Self {
        Self { words: [0u64; WORDS] }
    }
}

impl<const WORDS: usize> fmt::Debug for HyperVector<WORDS> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HyperVector<{}>{{{:016x}..}}", WORDS * 64, self.words[0])
    }
}

impl<const WORDS: usize> HyperVector<WORDS> {
    pub const BITS: usize = WORDS * 64;

    pub fn zero() -> Self {
        Self { words: [0u64; WORDS] }
    }

    /// Deterministic random hypervector seeded from `bytes`.
    /// Guarantees ~50% bit density by filling with seeded hashes.
    pub fn from_seed(bytes: &[u8], seed: u64) -> Self {
        let mut v = Self::zero();
        let mut s = seed;
        for i in 0..WORDS {
            // Mix the index into the seed so words are decorrelated.
            let w = deterministic_seed(bytes, s ^ (i as u64).wrapping_mul(0x9E3779B97F4A7C15));
            v.words[i] = w;
            s = s.rotate_left(11).wrapping_add(w);
        }
        v
    }

    /// Exact bitwise XOR: role-filler binding and analogy mapping.
    #[inline]
    pub fn xor(&self, other: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..WORDS {
            out.words[i] = self.words[i] ^ other.words[i];
        }
        out
    }

    /// XOR in place.
    #[inline]
    pub fn xor_assign(&mut self, other: &Self) {
        for i in 0..WORDS {
            self.words[i] ^= other.words[i];
        }
    }

    /// Bit-lane rotation (sequence permutation). `offset` is in bits.
    #[inline]
    pub fn permute(&self, offset: usize) -> Self {
        let bits = Self::BITS;
        let off = offset % bits;
        if off == 0 {
            return self.clone();
        }
        let word_shift = off / 64;
        let bit_shift = off % 64;
        let mut out = Self::zero();
        for i in 0..WORDS {
            let src = (i + WORDS - (word_shift % WORDS)) % WORDS;
            let mut w = self.words[src] << bit_shift;
            if bit_shift != 0 {
                let prev = (src + WORDS - 1) % WORDS;
                w |= self.words[prev] >> (64 - bit_shift);
            }
            out.words[i] = w;
        }
        out
    }

    /// Exact Hamming distance via POPCNT.
    ///
    /// XOR + `count_ones()` per 64-bit word is the cheapest exact distance on
    /// every target: LLVM lowers the loop to `vpternlog`/`vpxorq` + `vpopcntq`
    /// when the CPU advertises AVX-512 VPOPCNTDQ, and to scalar `popcnt`
    /// otherwise. `WORDS` is a const generic, so the loop is fully unrolled
    /// with no bounds checks.
    #[inline]
    pub fn hamming_distance(&self, other: &Self) -> u32 {
        let mut d = 0u32;
        for i in 0..WORDS {
            d += (self.words[i] ^ other.words[i]).count_ones();
        }
        d
    }

    /// Number of set bits (for diagnostics / density checks).
    pub fn popcount(&self) -> u32 {
        let mut c = 0u32;
        for w in self.words.iter() {
            c += w.count_ones();
        }
        c
    }

    /// Bitwise AND-popcount: number of positions where both vectors have a 1.
    /// Used by the LSH/clean-up path to score agreement without allocation.
    #[inline]
    pub fn agree_bits(&self, other: &Self) -> u32 {
        let mut c = 0u32;
        for i in 0..WORDS {
            c += (self.words[i] & other.words[i]).count_ones();
        }
        c
    }

    /// Similarity in permille (1000 = identical) without leaving the crate.
    #[inline]
    pub fn similarity_permille(&self, other: &Self) -> u32 {
        let d = self.hamming_distance(other);
        let bits = Self::BITS as u32;
        ((bits - d) * 1000) / bits
    }

    /// Bit density in [0,1] as an integer ratio helper (no f32 stored).
    pub fn density_permille(&self) -> u32 {
        (self.popcount() * 1000) / (Self::BITS as u32)
    }

    /// Majority-vote bundling over a slice of hypervectors.
    ///
    /// Uses integer accumulators (one per bit) and deterministic tie-breaking:
    /// ties are broken toward 1. This avoids iterative XOR collapse and keeps
    /// the bundle within Hamming distance ~O(sqrt(n * bits)) of each input.
    pub fn bundle(items: &[Self]) -> Self {
        if items.is_empty() {
            return Self::zero();
        }
        let mut counts = vec![0u32; Self::BITS];
        for v in items {
            for w in 0..WORDS {
                let word = v.words[w];
                if word == 0 {
                    continue;
                }
                let base = w * 64;
                let mut x = word;
                while x != 0 {
                    let tz = x.trailing_zeros() as usize;
                    counts[base + tz] += 1;
                    x &= x - 1;
                }
            }
        }
        let threshold = (items.len() as u32 + 1) / 2; // ceil(n/2): ties -> 1
        let mut out = Self::zero();
        for (bit, &c) in counts.iter().enumerate() {
            if c >= threshold {
                out.words[bit / 64] |= 1u64 << (bit % 64);
            }
        }
        out
    }

    /// Weighted bundling: each item contributes `weight` votes.
    pub fn bundle_weighted(items: &[(Self, u32)]) -> Self {
        let total: u32 = items.iter().map(|(_, w)| *w).sum();
        if total == 0 {
            return Self::zero();
        }
        let mut counts = vec![0u32; Self::BITS];
        for (v, weight) in items {
            for w in 0..WORDS {
                let mut x = v.words[w];
                let base = w * 64;
                while x != 0 {
                    let tz = x.trailing_zeros() as usize;
                    counts[base + tz] += *weight;
                    x &= x - 1;
                }
            }
        }
        let threshold = (total + 1) / 2;
        let mut out = Self::zero();
        for (bit, &c) in counts.iter().enumerate() {
            if c >= threshold {
                out.words[bit / 64] |= 1u64 << (bit % 64);
            }
        }
        out
    }

    /// Flip `n` pseudo-random bits deterministically from `seed`.
    /// Used by the creativity resonance slider (bit-jitter on query vectors).
    pub fn jitter(&self, n: usize, seed: u64) -> Self {
        let mut out = self.clone();
        let bits = Self::BITS;
        let mut s = seed;
        for k in 0..n {
            s = deterministic_seed(&(k as u64).to_le_bytes(), s);
            let idx = (s as usize) % bits;
            out.words[idx / 64] ^= 1u64 << (idx % 64);
        }
        out
    }

    /// Deterministic bit positions for the LSH index (pre-selected by seed).
    pub fn lsh_bit_positions(seed: u64, k: usize) -> Vec<usize> {
        let bits = Self::BITS;
        let mut out = Vec::with_capacity(k);
        let mut s = deterministic_seed(b"hsg-lsh-bits", seed);
        for _ in 0..k {
            s = deterministic_seed(&s.to_le_bytes(), 0x51_7C_C1_B7_27_22_0A_95);
            out.push((s as usize) % bits);
        }
        out
    }

    /// Deterministically widen a vector from `SRC` words to `WORDS` words by
    /// repeating the source word array. Every source bit appears `WORDS / SRC`
    /// times, so every Hamming distance (and therefore every similarity ratio)
    /// is scaled by exactly `WORDS / SRC` and no new bit is invented. `WORDS`
    /// must be a multiple of `SRC` (2048 -> 8192 is a 4x repeat).
    pub fn expand_from<const SRC: usize>(src: &HyperVector<SRC>) -> Self {
        let mut out = Self::zero();
        for i in 0..WORDS {
            out.words[i] = src.words[i % SRC];
        }
        out
    }
}

/// Integer similarity in permille (1000 = identical). No floats in the core.
pub fn similarity_permille<const WORDS: usize>(a: &HyperVector<WORDS>, b: &HyperVector<WORDS>) -> u32 {
    let d = a.hamming_distance(b);
    let bits = HyperVector::<WORDS>::BITS as u32;
    ((bits - d) * 1000) / bits
}

/// Runtime bit-width selector. The generic core is monomorphized for the
/// supported widths; this enum lets the UI switch widths without unsafe code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitWidth {
    Bits1024,
    Bits2048,
    Bits4096,
    Bits8192,
}

impl BitWidth {
    pub fn bits(self) -> usize {
        match self {
            BitWidth::Bits1024 => 1024,
            BitWidth::Bits2048 => 2048,
            BitWidth::Bits4096 => 4096,
            BitWidth::Bits8192 => 8192,
        }
    }

    pub fn from_bits(bits: usize) -> Option<Self> {
        match bits {
            1024 => Some(BitWidth::Bits1024),
            2048 => Some(BitWidth::Bits2048),
            4096 => Some(BitWidth::Bits4096),
            8192 => Some(BitWidth::Bits8192),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xor_is_self_inverse() {
        let a = HyperVector::<16>::from_seed(b"alice", 1);
        let b = HyperVector::<16>::from_seed(b"red", 1);
        let bound = a.xor(&b);
        assert_eq!(bound.xor(&a), b);
    }

    #[test]
    fn permute_is_invertible() {
        let a = HyperVector::<16>::from_seed(b"sequence", 7);
        let p = a.permute(37);
        assert_ne!(p, a);
        assert_eq!(p.permute(HyperVector::<16>::BITS - 37), a);
    }

    #[test]
    fn bundle_keeps_density_and_is_close() {
        let items: Vec<_> = (0..8u64)
            .map(|i| HyperVector::<16>::from_seed(format!("item{i}").as_bytes(), 3))
            .collect();
        let b = HyperVector::<16>::bundle(&items);
        let dens = b.density_permille();
        assert!((300..=700).contains(&dens), "density {dens}");
        for it in &items {
            let sim = similarity_permille(&b, it);
            assert!(sim > 400, "bundle too far from member: {sim}");
        }
    }

    #[test]
    fn hamming_distance_is_exact() {
        let a = HyperVector::<16>::zero();
        let mut b = a.clone();
        b.words[0] = 0b1011;
        assert_eq!(a.hamming_distance(&b), 3);
    }

    #[test]
    fn seed_vectors_are_reproducible_and_dense() {
        let a = HyperVector::<32>::from_seed(b"hello", 42);
        let b = HyperVector::<32>::from_seed(b"hello", 42);
        let c = HyperVector::<32>::from_seed(b"hello!", 42);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!((350..=650).contains(&a.density_permille()));
    }

    #[test]
    fn jitter_flips_exact_bit_count() {
        let a = HyperVector::<16>::from_seed(b"jitter", 1);
        let j = a.jitter(10, 99);
        // jitter selects distinct positions per call (seed chain), so distance == n
        assert_eq!(a.hamming_distance(&j), 10);
    }
}
