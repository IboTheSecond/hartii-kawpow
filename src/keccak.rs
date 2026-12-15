//! Keccak permutations: f800 (KawPoW, 22 rounds, 32-bit lanes) and f1600 (ethash cache/DAG, 24 rounds).
//! Original Keccak padding (0x01), not SHA-3 (0x06): this is what ethash and go-quai use.

const RC32: [u32; 24] = [
    0x00000001, 0x00008082, 0x0000808a, 0x80008000, 0x0000808b, 0x80000001, 0x80008081, 0x00008009,
    0x0000008a, 0x00000088, 0x80008009, 0x8000000a, 0x8000808b, 0x0000008b, 0x00008089, 0x00008003,
    0x00008002, 0x00000080, 0x0000800a, 0x8000000a, 0x80008081, 0x00008080, 0x80000001, 0x80008008,
];
pub const RC64: [u64; 24] = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
    0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
    0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
];
pub const ROTC: [u32; 24] = [1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44];
pub const PILN: [usize; 24] = [10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1];

/// Keccak-f[800] with 22 rounds (round constants are the low 32 bits of the f1600 ones).
pub fn keccak_f800(st: &mut [u32; 25]) {
    for r in 0..22 {
        let mut bc = [0u32; 5];
        for i in 0..5 {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        for i in 0..5 {
            let t = bc[(i + 4) % 5] ^ bc[(i + 1) % 5].rotate_left(1);
            for j in (0..25).step_by(5) {
                st[j + i] ^= t;
            }
        }
        let mut t = st[1];
        for i in 0..24 {
            let j = PILN[i];
            let b0 = st[j];
            st[j] = t.rotate_left(ROTC[i] % 32);
            t = b0;
        }
        for j in (0..25).step_by(5) {
            let b = [st[j], st[j + 1], st[j + 2], st[j + 3], st[j + 4]];
            st[j] ^= !b[1] & b[2];
            st[j + 1] ^= !b[2] & b[3];
            st[j + 2] ^= !b[3] & b[4];
            st[j + 3] ^= !b[4] & b[0];
            st[j + 4] ^= !b[0] & b[1];
        }
        st[0] ^= RC32[r];
    }
}

pub fn keccak_f1600(st: &mut [u64; 25]) {
    for r in 0..24 {
        let mut bc = [0u64; 5];
        for i in 0..5 {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        for i in 0..5 {
            let t = bc[(i + 4) % 5] ^ bc[(i + 1) % 5].rotate_left(1);
            for j in (0..25).step_by(5) {
                st[j + i] ^= t;
            }
        }
        let mut t = st[1];
        for i in 0..24 {
            let j = PILN[i];
            let b0 = st[j];
            st[j] = t.rotate_left(ROTC[i]);
            t = b0;
        }
        for j in (0..25).step_by(5) {
            let b = [st[j], st[j + 1], st[j + 2], st[j + 3], st[j + 4]];
            st[j] ^= !b[1] & b[2];
            st[j + 1] ^= !b[2] & b[3];
            st[j + 2] ^= !b[3] & b[4];
            st[j + 3] ^= !b[4] & b[0];
            st[j + 4] ^= !b[0] & b[1];
        }
        st[0] ^= RC64[r];
    }
}

/// Keccak-512 of exactly 64 bytes (one block, rate 72), in place: the ethash primitive.
pub fn keccak512_64(data: &mut [u8; 64]) {
    let mut st = [0u64; 25];
    for i in 0..8 {
        st[i] = u64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
    }
    st[8] = 0x01;
    st[8] ^= 0x80u64 << 56; // byte 71 = 0x80 (rate 72 bytes = 9 words, last byte is the top byte of word 8)
    keccak_f1600(&mut st);
    for i in 0..8 {
        data[i * 8..i * 8 + 8].copy_from_slice(&st[i].to_le_bytes());
    }
}

/// Keccak-256 of up to 135 bytes (original padding). Used for the epoch seed chain.
pub fn keccak256(input: &[u8]) -> [u8; 32] {
    assert!(input.len() < 136);
    let mut block = [0u8; 136];
    block[..input.len()].copy_from_slice(input);
    block[input.len()] ^= 0x01;
    block[135] ^= 0x80;
    let mut st = [0u64; 25];
    for i in 0..17 {
        st[i] = u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
    }
    keccak_f1600(&mut st);
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&st[i].to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{:02x}", x)).collect() }
    #[test]
    fn keccak256_empty_and_abc() {
        // published Keccak-256 (original padding) known answers
        assert_eq!(hex(&keccak256(b"")), "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470");
        assert_eq!(hex(&keccak256(b"abc")), "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45");
    }
}
