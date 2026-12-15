//! Exact unsigned 32-bit constant-divisor reduction (Granlund-Montgomery / Warren, "Hacker's Delight" Ch. 10).
//! Replaces expensive 20-30 cycle GPU `% D` divisions inside the 64x KawPoW inner loop and 513x DAG builder
//! with a 2-3 instruction pre-baked `umulExtended` + shift + sub sequence, bit-identical for all `x: u32`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FastMod {
    One,
    Pow2 { mask: u32 },
    Mul { d: u32, magic: u32, shift: u32, add: bool },
}

impl FastMod {
    /// Compute exact unsigned 32-bit magic multiplier for divisor `d >= 1`.
    pub fn new(d: u32) -> FastMod {
        assert!(d >= 1, "divisor must be >= 1");
        if d == 1 {
            return FastMod::One;
        }
        if d.is_power_of_two() {
            return FastMod::Pow2 { mask: d - 1 };
        }
        // Warren's algorithm (Hacker's Delight, 2nd ed., Fig. 10-2 `magicgu` / `magicu`).
        let d64 = d as u64;
        let two32 = 1u64 << 32;
        let nc = two32 - 1 - ((two32 - 1) % d64) - 1;
        let mut p: u32 = 32;
        let mut q1 = two32 / nc;
        let mut r1 = two32 - q1 * nc;
        let mut q2 = (two32 - 1) / d64;
        let mut r2 = (two32 - 1) - q2 * d64;
        let mut add = false;
        loop {
            p += 1;
            if r1 >= nc - r1 {
                q1 = 2 * q1 + 1;
                r1 = 2 * r1 - nc;
            } else {
                q1 = 2 * q1;
                r1 = 2 * r1;
            }
            if r2 + 1 >= d64 - r2 {
                if q2 >= (1u64 << 31) - 1 {
                    add = true;
                }
                q2 = 2 * q2 + 1;
                r2 = 2 * r2 + 1 - d64;
            } else {
                if q2 >= (1u64 << 31) {
                    add = true;
                }
                q2 = 2 * q2;
                r2 = 2 * r2 + 1;
            }
            let delta = d64 - 1 - r2;
            if p >= 64 || (q1 >= delta && !(q1 == delta && r1 == 0)) {
                break;
            }
        }
        let magic = (q2 + 1) as u32;
        let shift = p - 32;
        FastMod::Mul { d, magic, shift, add }
    }

    /// Reference CPU evaluation of the exact same formula emitted to GLSL.
    #[inline]
    pub fn rem(&self, x: u32) -> u32 {
        match *self {
            FastMod::One => 0,
            FastMod::Pow2 { mask } => x & mask,
            FastMod::Mul { d, magic, shift, add } => {
                let hi = (((x as u64) * (magic as u64)) >> 32) as u32;
                let q = if add {
                    let t = hi.wrapping_add(x.wrapping_sub(hi) >> 1);
                    t >> (shift - 1)
                } else {
                    hi >> shift
                };
                x.wrapping_sub(q.wrapping_mul(d))
            }
        }
    }

    /// Emit a GLSL function `uint <name>(uint x)` implementing `x % d` with zero hardware division.
    pub fn emit_glsl(&self, name: &str) -> String {
        match *self {
            FastMod::One => format!("uint {}(uint x) {{ return 0u; }}\n", name),
            FastMod::Pow2 { mask } => format!("uint {}(uint x) {{ return x & {:#010x}u; }}\n", name, mask),
            FastMod::Mul { d, magic, shift, add } => {
                if add {
                    let s1 = shift - 1;
                    format!(
                        "uint {name}(uint x) {{\n  uint hi, lo; umulExtended(x, {magic:#010x}u, hi, lo);\n  uint q = (hi + ((x - hi) >> 1u)) >> {s1}u;\n  return x - q * {d}u;\n}}\n",
                        name = name, magic = magic, s1 = s1, d = d
                    )
                } else if shift == 0 {
                    format!(
                        "uint {name}(uint x) {{\n  uint hi, lo; umulExtended(x, {magic:#010x}u, hi, lo);\n  return x - hi * {d}u;\n}}\n",
                        name = name, magic = magic, d = d
                    )
                } else {
                    format!(
                        "uint {name}(uint x) {{\n  uint hi, lo; umulExtended(x, {magic:#010x}u, hi, lo);\n  uint q = hi >> {shift}u;\n  return x - q * {d}u;\n}}\n",
                        name = name, magic = magic, shift = shift, d = d
                    )
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ethash;

    #[test]
    fn bit_exact_across_edge_divisors_and_real_ethash_epochs() {
        let xs: Vec<u32> = vec![
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33,
            255, 256, 257, 65535, 65536, 65537,
            0x7fff_fffe, 0x7fff_ffff, 0x8000_0000, 0x8000_0001,
            0xffff_fff0, 0xffff_fffd, 0xffff_fffe, 0xffff_ffff,
        ];
        let mut divisors: Vec<u32> = vec![1, 2, 3, 5, 7, 9, 11, 13, 15, 16, 17, 33, 64, 127, 255, 1024, 65535, 65537, 0x8000_0000, 0xffff_ffff];
        // Real Ethash/KawPoW cache rows & dataset rows across epochs 0..650
        for epoch in [0u64, 1, 10, 100, 300, 622, 623, 650] {
            divisors.push((ethash::cache_size(epoch) / 64) as u32);
            divisors.push((ethash::dataset_size(epoch) / 256) as u32);
        }
        for d in divisors {
            let fm = FastMod::new(d);
            for &x in &xs {
                assert_eq!(fm.rem(x), x % d, "mismatch for x={} d={} ({:?})", x, d, fm);
            }
            // Sweep around multiples of d
            for k in 0u32..5 {
                let base = d.saturating_mul(k);
                for delta in [0u32, 1, 2] {
                    let x = base.saturating_sub(delta);
                    assert_eq!(fm.rem(x), x % d, "near-multiple mismatch x={} d={}", x, d);
                    let y = base.saturating_add(delta);
                    assert_eq!(fm.rem(y), y % d, "near-multiple mismatch y={} d={}", y, d);
                }
            }
        }
    }
}
