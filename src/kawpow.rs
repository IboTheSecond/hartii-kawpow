//! CPU reference for KawPoW exactly as go-quai implements it (consensus/kawpow/algorithm_kawpow.go):
//! ProgPoW 0.9.4 shape with KawPoW parameters (period 3 blocks, 16 lanes, 32 regs, 11 cache reads, 18 maths, 64 DAG loops)
//! and the RAVENCOINKAWPOW keccak-f800 wrapper.
//!
//! Two implementations live here on purpose:
//!  * `hash_literal`: a straight port, program derived inside every loop/lane (slow, obviously faithful).
//!  * `Program` + `hash_program`: the random program is derived ONCE per period into a flat step list. This is what the
//!    GPU kernel generator consumes, so the CPU interpreter and the generated shader share one source of truth.
//!    Tests prove both agree, and that the literal port reproduces real Ravencoin mainnet blocks.
use crate::keccak::keccak_f800;

pub const LANES: usize = 16;
pub const REGS: usize = 32;
pub const DAG_LOADS: usize = 4;
pub const CNT_CACHE: usize = 11;
pub const CNT_MATH: usize = 18;
pub const CNT_DAG: u32 = 64;
pub const PERIOD_LENGTH: u64 = 3;
pub const CDAG_WORDS: u32 = 4096;
pub const MIX_BYTES: u64 = 256;

pub const RAVENCOIN_KAWPOW: [u32; 15] = [
    0x72, 0x41, 0x56, 0x45, 0x4E, 0x43, 0x4F, 0x49, 0x4E, 0x4B, 0x41, 0x57, 0x50, 0x4F, 0x57,
];

#[inline]
pub fn fnv1a(h: &mut u32, d: u32) -> u32 {
    *h = (*h ^ d).wrapping_mul(0x01000193);
    *h
}

#[derive(Clone, Copy)]
pub struct Kiss99 {
    pub z: u32,
    pub w: u32,
    pub jsr: u32,
    pub jcong: u32,
}
impl Kiss99 {
    #[inline]
    pub fn next(&mut self) -> u32 {
        self.z = 36969u32.wrapping_mul(self.z & 65535).wrapping_add(self.z >> 16);
        self.w = 18000u32.wrapping_mul(self.w & 65535).wrapping_add(self.w >> 16);
        let mwc = (self.z << 16).wrapping_add(self.w);
        self.jsr ^= self.jsr << 17;
        self.jsr ^= self.jsr >> 13;
        self.jsr ^= self.jsr << 5;
        self.jcong = self.jcong.wrapping_mul(69069).wrapping_add(1234567);
        (mwc ^ self.jcong).wrapping_add(self.jsr)
    }
}

fn fill_mix(seed: u64, lane: u32) -> [u32; REGS] {
    let mut h = 0x811c9dc5u32;
    let z = fnv1a(&mut h, seed as u32);
    let w = fnv1a(&mut h, (seed >> 32) as u32);
    let jsr = fnv1a(&mut h, lane);
    let jcong = fnv1a(&mut h, lane);
    let mut st = Kiss99 { z, w, jsr, jcong };
    let mut mix = [0u32; REGS];
    for m in mix.iter_mut() {
        *m = st.next();
    }
    mix
}

#[inline]
pub fn merge(a: &mut u32, b: u32, r: u32) {
    match r % 4 {
        0 => *a = a.wrapping_mul(33).wrapping_add(b),
        1 => *a = (*a ^ b).wrapping_mul(33),
        2 => *a = a.rotate_left(((r >> 16) % 31) + 1) ^ b,
        _ => *a = a.rotate_right(((r >> 16) % 31) + 1) ^ b,
    }
}

#[inline]
pub fn math(a: u32, b: u32, r: u32) -> u32 {
    match r % 11 {
        0 => a.wrapping_add(b),
        1 => a.wrapping_mul(b),
        2 => (((a as u64) * (b as u64)) >> 32) as u32,
        3 => a.min(b),
        4 => a.rotate_left(b % 32),
        5 => a.rotate_right(b % 32),
        6 => a & b,
        7 => a | b,
        8 => a ^ b,
        9 => a.leading_zeros() + b.leading_zeros(),
        _ => a.count_ones() + b.count_ones(),
    }
}

fn init_sequences(period: u64) -> (Kiss99, [u32; 32], [u32; 32]) {
    let mut h = 0x811c9dc5u32;
    let z = fnv1a(&mut h, period as u32);
    let w = fnv1a(&mut h, (period >> 32) as u32);
    let jsr = fnv1a(&mut h, period as u32);
    let jcong = fnv1a(&mut h, (period >> 32) as u32);
    let mut st = Kiss99 { z, w, jsr, jcong };
    let mut dst: [u32; 32] = core::array::from_fn(|i| i as u32);
    let mut src: [u32; 32] = core::array::from_fn(|i| i as u32);
    for i in (1..REGS as u32).rev() {
        let j = st.next() % (i + 1);
        dst.swap(i as usize, j as usize);
        let j = st.next() % (i + 1);
        src.swap(i as usize, j as usize);
    }
    (st, dst, src)
}

/// Header-independent random program of one period.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// merge(mix[dst], cdag[mix[src] % 4096], r)
    Cache { src: u8, dst: u8, r: u32 },
    /// merge(mix[dst], math(mix[s1], mix[s2], mr), r)
    Math { s1: u8, s2: u8, mr: u32, dst: u8, r: u32 },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub period: u64,
    pub steps: Vec<Step>,
    /// merge targets/selectors for the four DAG words of a loop (word 0 always merges into register 0)
    pub dag: [(u8, u32); DAG_LOADS],
}

impl Program {
    /// Derive the program for a period. The call order of the KISS99 generator mirrors algorithm_kawpow.go line by line.
    pub fn generate(period: u64) -> Program {
        let (mut st, dst_seq, src_seq) = init_sequences(period);
        let (mut sc, mut dc) = (0usize, 0usize);
        let mut steps = Vec::new();
        for i in 0..CNT_MATH {
            if i < CNT_CACHE {
                let src = src_seq[sc % REGS];
                sc += 1;
                let dst = dst_seq[dc % REGS];
                dc += 1;
                let r = st.next();
                steps.push(Step::Cache { src: src as u8, dst: dst as u8, r });
            }
            let sr = st.next() % (REGS as u32 * (REGS as u32 - 1));
            let s1 = sr % REGS as u32;
            let mut s2 = sr / REGS as u32;
            if s2 >= s1 {
                s2 += 1;
            }
            let mr = st.next();
            let dst = dst_seq[dc % REGS];
            dc += 1;
            let r = st.next();
            steps.push(Step::Math { s1: s1 as u8, s2: s2 as u8, mr, dst: dst as u8, r });
        }
        let mut dag = [(0u8, 0u32); DAG_LOADS];
        dag[0] = (0, st.next());
        for i in 1..DAG_LOADS {
            let dst = dst_seq[dc % REGS];
            dc += 1;
            dag[i] = (dst as u8, st.next());
        }
        Program { period, steps, dag }
    }
}

/// Source of 64-byte DAG items by item index.
pub trait DagSource {
    fn item(&self, index: u32) -> [u32; 16];
}
/// Light mode: items generated from the cache on demand.
pub struct LightDag<'a> {
    pub cache: &'a [u32],
}
impl<'a> DagSource for LightDag<'a> {
    fn item(&self, index: u32) -> [u32; 16] {
        crate::ethash::dataset_item(self.cache, index)
    }
}
/// Full DAG held in memory as little-endian words.
pub struct FullDag<'a> {
    pub words: &'a [u32],
}
impl<'a> DagSource for FullDag<'a> {
    fn item(&self, index: u32) -> [u32; 16] {
        let b = index as usize * 16;
        self.words[b..b + 16].try_into().unwrap()
    }
}

pub struct Hash {
    /// 32 bytes as the stratum carries them (little-endian words)
    pub mix: [u8; 32],
    /// 32 bytes; the PoW value is this read as a big-endian number
    pub digest: [u8; 32],
}

fn words_le(b: &[u8; 32]) -> [u32; 8] {
    core::array::from_fn(|i| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()))
}
fn bytes_le(w: &[u32]) -> [u8; 32] {
    let mut o = [0u8; 32];
    for i in 0..8 {
        o[i * 4..i * 4 + 4].copy_from_slice(&w[i].to_le_bytes());
    }
    o
}

/// Initial keccak-f800 state of a hash: header hash words, nonce, padding.
pub fn seed_state(header_hash: &[u8; 32], nonce: u64) -> [u32; 25] {
    let mut st = [0u32; 25];
    st[..8].copy_from_slice(&words_le(header_hash));
    st[8] = nonce as u32;
    st[9] = (nonce >> 32) as u32;
    for i in 10..25 {
        st[i] = RAVENCOIN_KAWPOW[i - 10];
    }
    keccak_f800(&mut st);
    st
}

pub fn finalize(seed_words: &[u32], mix_words: &[u32; 8]) -> [u8; 32] {
    let mut st = [0u32; 25];
    st[..8].copy_from_slice(&seed_words[..8]);
    st[8..16].copy_from_slice(mix_words);
    for i in 16..25 {
        st[i] = RAVENCOIN_KAWPOW[i - 16];
    }
    keccak_f800(&mut st);
    bytes_le(&st[..8])
}

fn reduce(mix: &[[u32; REGS]; LANES]) -> [u32; 8] {
    let mut lane_res = [0u32; LANES];
    for l in 0..LANES {
        lane_res[l] = 0x811c9dc5;
        for r in 0..REGS {
            fnv1a(&mut lane_res[l], mix[l][r]);
        }
    }
    let mut result = [0x811c9dc5u32; 8];
    for l in 0..LANES {
        fnv1a(&mut result[l % 8], lane_res[l]);
    }
    result
}

fn load_dag_item<D: DagSource>(dag: &D, g_offset: u32) -> [u32; 64] {
    let mut item = [0u32; 64];
    for k in 0..4u32 {
        let it = dag.item(g_offset * 4 + k);
        item[k as usize * 16..k as usize * 16 + 16].copy_from_slice(&it);
    }
    item
}

/// g_offset of a loop: exactly go-quai's `mix[loop%16][0] % (64 * datasetSize / (16*4))` with u32 arithmetic.
#[inline]
pub fn g_offset(mix0: u32, dataset_bytes: u64) -> u32 {
    let ds = (dataset_bytes / MIX_BYTES) as u32;
    mix0 % (64u32.wrapping_mul(ds) / (LANES as u32 * DAG_LOADS as u32))
}

/// Straight port: program derived inside every lane of every loop.
pub fn hash_literal<D: DagSource>(dag: &D, cdag: &[u32], dataset_bytes: u64, header_hash: &[u8; 32], nonce: u64, height: u64) -> Hash {
    let st = seed_state(header_hash, nonce);
    let seed_head = st[0] as u64 + ((st[1] as u64) << 32);
    let mut mix: [[u32; REGS]; LANES] = core::array::from_fn(|l| fill_mix(seed_head, l as u32));
    let period = height / PERIOD_LENGTH;
    for lp in 0..CNT_DAG {
        let go = g_offset(mix[(lp as usize) % LANES][0], dataset_bytes);
        let item = load_dag_item(dag, go);
        for l in 0..LANES {
            let (mut rs, dst_seq, src_seq) = init_sequences(period);
            let (mut sc, mut dc) = (0usize, 0usize);
            for i in 0..CNT_MATH {
                if i < CNT_CACHE {
                    let src = src_seq[sc % REGS] as usize;
                    sc += 1;
                    let off = mix[l][src] % CDAG_WORDS;
                    let d32 = cdag[off as usize];
                    let dst = dst_seq[dc % REGS] as usize;
                    dc += 1;
                    let r = rs.next();
                    merge(&mut mix[l][dst], d32, r);
                }
                let sr = rs.next() % (REGS as u32 * (REGS as u32 - 1));
                let s1 = (sr % REGS as u32) as usize;
                let mut s2 = (sr / REGS as u32) as usize;
                if s2 >= s1 {
                    s2 += 1;
                }
                let mr = rs.next();
                let d32 = math(mix[l][s1], mix[l][s2], mr);
                let dst = dst_seq[dc % REGS] as usize;
                dc += 1;
                let r = rs.next();
                merge(&mut mix[l][dst], d32, r);
            }
            let index = (((l as u32) ^ lp) % LANES as u32) as usize * DAG_LOADS;
            let r0 = rs.next();
            merge(&mut mix[l][0], item[index], r0);
            for i in 1..DAG_LOADS {
                let dst = dst_seq[dc % REGS] as usize;
                dc += 1;
                let r = rs.next();
                merge(&mut mix[l][dst], item[index + i], r);
            }
        }
    }
    let res = reduce(&mix);
    Hash { mix: bytes_le(&res), digest: finalize(&st, &res) }
}

/// Program-driven hash: the structure the GPU kernel mirrors (program fixed per period, lanes independent between DAG reads).
pub fn hash_program<D: DagSource>(prog: &Program, dag: &D, cdag: &[u32], dataset_bytes: u64, header_hash: &[u8; 32], nonce: u64) -> Hash {
    let st = seed_state(header_hash, nonce);
    let seed_head = st[0] as u64 + ((st[1] as u64) << 32);
    let mut mix: [[u32; REGS]; LANES] = core::array::from_fn(|l| fill_mix(seed_head, l as u32));
    for lp in 0..CNT_DAG {
        let go = g_offset(mix[(lp as usize) % LANES][0], dataset_bytes);
        let item = load_dag_item(dag, go);
        for l in 0..LANES {
            let m = &mut mix[l];
            for s in &prog.steps {
                match *s {
                    Step::Cache { src, dst, r } => {
                        let d = cdag[(m[src as usize] % CDAG_WORDS) as usize];
                        merge(&mut m[dst as usize], d, r);
                    }
                    Step::Math { s1, s2, mr, dst, r } => {
                        let d = math(m[s1 as usize], m[s2 as usize], mr);
                        merge(&mut m[dst as usize], d, r);
                    }
                }
            }
            let index = (((l as u32) ^ lp) % LANES as u32) as usize * DAG_LOADS;
            for i in 0..DAG_LOADS {
                merge(&mut m[prog.dag[i].0 as usize], item[index + i], prog.dag[i].1);
            }
        }
    }
    let res = reduce(&mix);
    Hash { mix: bytes_le(&res), digest: finalize(&st, &res) }
}

/// Digest as a big-endian 256-bit number compares like bytes lexicographically.
pub fn digest_leq(digest: &[u8; 32], target: &[u8; 32]) -> bool {
    digest <= target
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn hex_to_32(s: &str) -> Option<[u8; 32]> {
    let s = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    let b = s.as_bytes();
    if b.len() != 64 {
        return None;
    }
    let mut o = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(b[i * 2])?;
        let lo = hex_nibble(b[i * 2 + 1])?;
        o[i] = (hi << 4) | lo;
    }
    Some(o)
}
pub fn to_hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_to_32_rejects_non_ascii_and_signs_without_panicking() {
        assert_eq!(hex_to_32(&"+f".repeat(32)), None, "leading + signs must not parse as hex bytes");
        assert_eq!(hex_to_32(&format!("0x0x{}", "aa".repeat(30))), None, "duplicate 0x prefix must be rejected");
        let non_ascii_64_bytes = format!("\u{20ac}{}", "a".repeat(61));
        assert_eq!(non_ascii_64_bytes.len(), 64);
        assert_eq!(hex_to_32(&non_ascii_64_bytes), None, "64-byte UTF-8 non-ASCII string must return None, not panic");
        assert_eq!(hex_to_32(&"a".repeat(63)), None);
        assert_eq!(hex_to_32(&"a".repeat(65)), None);
        let valid = format!("0x{}{}", "01ab".repeat(8), "CDEF".repeat(8));
        let parsed = hex_to_32(&valid).expect("valid mixed-case 0x hex");
        assert_eq!(parsed[0], 0x01);
        assert_eq!(parsed[1], 0xab);
        assert_eq!(parsed[16], 0xcd);
        assert_eq!(parsed[17], 0xef);
    }
}
