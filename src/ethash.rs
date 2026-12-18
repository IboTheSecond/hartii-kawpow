//! Ethash cache and DAG item generation as used by KawPoW (go-quai consensus/kawpow/algorithm.go), epoch length 7500.
use crate::keccak::{keccak256, keccak512_64, keccak_f1600};

pub const EPOCH_LENGTH: u64 = 7500;
/// Hard ceiling on epoch index in size calculations so malformed notify heights never wrap u64 or spin in trial division.
pub const MAX_EPOCH: u64 = 4096;
const DATASET_INIT: u64 = 1 << 30;
const DATASET_GROWTH: u64 = 1 << 23;
const CACHE_INIT: u64 = 1 << 24;
const CACHE_GROWTH: u64 = 1 << 17;
const MIX_BYTES: u64 = 128;
const HASH_BYTES: u64 = 64;
pub const DATASET_PARENTS: u32 = 512;
const CACHE_ROUNDS: usize = 3;

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    let mut i = 3u64;
    while i <= n / i {
        if n % i == 0 {
            return false;
        }
        i += 2;
    }
    true
}
pub fn epoch_of(height: u64) -> u64 {
    height / EPOCH_LENGTH
}
/// Cache size in bytes (highest prime-row-count below the linear threshold).
pub fn cache_size(epoch: u64) -> u64 {
    if epoch > MAX_EPOCH {
        return u64::MAX / 4;
    }
    let mut size = CACHE_INIT + CACHE_GROWTH * epoch - HASH_BYTES;
    while !is_prime(size / HASH_BYTES) {
        size -= 2 * HASH_BYTES;
    }
    size
}
/// Full DAG size in bytes.
pub fn dataset_size(epoch: u64) -> u64 {
    if epoch > MAX_EPOCH {
        return u64::MAX / 4;
    }
    let mut size = DATASET_INIT + DATASET_GROWTH * epoch - MIX_BYTES;
    while !is_prime(size / MIX_BYTES) {
        size -= 2 * MIX_BYTES;
    }
    size
}
pub fn seed_hash(epoch: u64) -> [u8; 32] {
    let mut s = [0u8; 32];
    for _ in 0..epoch {
        s = keccak256(&s);
    }
    s
}

/// Keccak-512 of an arbitrary (< 72 byte) input, original padding.
pub fn keccak512_any(input: &[u8]) -> [u8; 64] {
    assert!(input.len() < 72);
    let mut block = [0u8; 72];
    block[..input.len()].copy_from_slice(input);
    block[input.len()] ^= 0x01;
    block[71] ^= 0x80;
    let mut st = [0u64; 25];
    for i in 0..9 {
        st[i] = u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
    }
    keccak_f1600(&mut st);
    let mut out = [0u8; 64];
    for i in 0..8 {
        out[i * 8..i * 8 + 8].copy_from_slice(&st[i].to_le_bytes());
    }
    out
}

/// Ethash cache as little-endian words.
pub fn generate_cache(size_bytes: u64, seed: &[u8; 32]) -> Vec<u32> {
    let rows = (size_bytes / HASH_BYTES) as usize;
    let mut bytes = vec![0u8; rows * 64];
    bytes[..64].copy_from_slice(&keccak512_any(seed));
    for r in 1..rows {
        let mut item: [u8; 64] = bytes[(r - 1) * 64..r * 64].try_into().unwrap();
        keccak512_64(&mut item);
        bytes[r * 64..(r + 1) * 64].copy_from_slice(&item);
    }
    for _ in 0..CACHE_ROUNDS {
        for j in 0..rows {
            let src = (j + rows - 1) % rows;
            let xor_off = (u32::from_le_bytes(bytes[j * 64..j * 64 + 4].try_into().unwrap()) as usize % rows) * 64;
            let mut temp = [0u8; 64];
            for k in 0..64 {
                temp[k] = bytes[src * 64 + k] ^ bytes[xor_off + k];
            }
            keccak512_64(&mut temp);
            bytes[j * 64..(j + 1) * 64].copy_from_slice(&temp);
        }
    }
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[inline]
fn fnv(a: u32, b: u32) -> u32 {
    a.wrapping_mul(0x01000193) ^ b
}

/// One 64-byte DAG item (16 words) from the cache.
pub fn dataset_item(cache: &[u32], index: u32) -> [u32; 16] {
    let rows = (cache.len() / 16) as u32;
    let mut mix = [0u8; 64];
    let base = ((index % rows) * 16) as usize;
    for i in 0..16 {
        let mut w = cache[base + i];
        if i == 0 {
            w ^= index;
        }
        mix[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    keccak512_64(&mut mix);
    let mut m = [0u32; 16];
    for i in 0..16 {
        m[i] = u32::from_le_bytes(mix[i * 4..i * 4 + 4].try_into().unwrap());
    }
    for i in 0..DATASET_PARENTS {
        let parent = (fnv(index ^ i, m[(i % 16) as usize]) % rows) as usize * 16;
        for k in 0..16 {
            m[k] = m[k].wrapping_mul(0x01000193) ^ cache[parent + k];
        }
    }
    for i in 0..16 {
        mix[i * 4..i * 4 + 4].copy_from_slice(&m[i].to_le_bytes());
    }
    keccak512_64(&mut mix);
    let mut out = [0u32; 16];
    for i in 0..16 {
        out[i] = u32::from_le_bytes(mix[i * 4..i * 4 + 4].try_into().unwrap());
    }
    out
}

/// First 4096 words of the DAG (items 0..255): the KawPoW "cDag" held in shared memory.
pub fn generate_cdag(cache: &[u32]) -> Vec<u32> {
    let mut c = Vec::with_capacity(4096);
    for i in 0..256u32 {
        c.extend_from_slice(&dataset_item(cache, i));
    }
    c
}

/// A light verification context for one epoch: cache + cDag + dataset size.
pub struct EpochCtx {
    pub epoch: u64,
    pub cache: Vec<u32>,
    pub cdag: Vec<u32>,
    pub dataset_bytes: u64,
}
impl EpochCtx {
    pub fn new(epoch: u64) -> EpochCtx {
        let cache = generate_cache(cache_size(epoch), &seed_hash(epoch));
        let cdag = generate_cdag(&cache);
        EpochCtx { epoch, cache, cdag, dataset_bytes: dataset_size(epoch) }
    }
    /// Test/bench context with an explicit (smaller) cache and dataset size, same algorithm.
    pub fn custom(epoch: u64, cache_bytes: u64, dataset_bytes: u64) -> EpochCtx {
        let cache = generate_cache(cache_bytes, &seed_hash(epoch));
        let cdag = generate_cdag(&cache);
        EpochCtx { epoch, cache, cdag, dataset_bytes }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sizes_match_go_tables() {
        // go-quai algorithm.go cacheSizes[0], cacheSizes[1] (published ethash values)
        assert_eq!(cache_size(0), 16776896);
        assert_eq!(cache_size(1), 16907456);
        assert_eq!(dataset_size(0), 1073739904);
        assert_eq!(dataset_size(1), 1082130304);
    }
    #[test]
    fn overflow_epoch_does_not_wrap_to_small_dag() {
        let huge_epoch = std::hint::black_box(1u64 << 47);
        assert!(dataset_size(huge_epoch) > dataset_size(1866), "huge epoch must not wrap around to epoch-0 1 GiB");
        assert!(cache_size(huge_epoch) > cache_size(1866), "huge epoch cache must not wrap around to 16 MiB");
    }
}
