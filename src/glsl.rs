//! GLSL generators.
//!  * `search_shader`: the KawPoW search kernel for ONE period. The period's random program (register indices, merge kinds,
//!    rotation amounts, math op selectors) is baked into straight-line code, so the 32 mix registers are plain variables.
//!    This is the GPU-level equivalent of self-modifying code: every period (3 donor blocks) gets its own kernel.
//!  * `dag_shader`: ethash DAG item generation for one epoch (cache row count and chunk layout baked in).
use crate::fastdiv::FastMod;
use crate::kawpow::{Program, Step, CDAG_WORDS, RAVENCOIN_KAWPOW};
use crate::keccak::{PILN, RC64, ROTC};
use std::fmt::Write;

/// Default DAG chunk size 2^29 bytes (maxStorageBufferRange is only 1 GiB on Intel, and 4 GiB at best elsewhere).
pub const DEFAULT_CHUNK_SHIFT: u32 = 29;
pub const MAX_RESULTS: u32 = 32;
pub const RESULT_WORDS: u32 = 10;

/// How the DAG is split over storage buffers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Layout {
    pub dataset_bytes: u64,
    pub chunk_shift: u32,
}
impl Layout {
    pub fn new(dataset_bytes: u64) -> Layout {
        Layout { dataset_bytes, chunk_shift: DEFAULT_CHUNK_SHIFT }
    }
    /// Pick the largest power-of-two chunk size (up to 2 GiB) that fits inside both `maxStorageBufferRange`
    /// and `maxMemoryAllocationSize`, cutting a 6 GiB DAG from 12 descriptor chunks down to 3 on RTX/RDNA GPUs.
    pub fn for_device(dataset_bytes: u64, max_storage_buffer_range: u32, max_alloc_size: u64) -> Layout {
        let max_range = max_storage_buffer_range as u64;
        let max_alloc = if max_alloc_size == 0 { max_range } else { max_alloc_size };
        let cap = max_range.min(max_alloc);
        let chunk_shift = if cap >= (1u64 << 31) {
            31 // 2 GiB chunks -> 3 chunks for 6 GiB DAG
        } else if cap >= (1u64 << 30) {
            30 // 1 GiB chunks -> 6 chunks for 6 GiB DAG
        } else {
            DEFAULT_CHUNK_SHIFT // 512 MiB chunks -> 12 chunks
        };
        Layout { dataset_bytes, chunk_shift }
    }
    pub fn chunk_bytes(&self) -> u64 {
        1u64 << self.chunk_shift
    }
    pub fn chunks(&self) -> u32 {
        ((self.dataset_bytes + self.chunk_bytes() - 1) / self.chunk_bytes()) as u32
    }
    pub fn chunk_size(&self, i: u32) -> u64 {
        (self.dataset_bytes - i as u64 * self.chunk_bytes()).min(self.chunk_bytes())
    }
    pub fn rows_shift(&self) -> u32 {
        self.chunk_shift - 8
    }
    pub fn items_shift(&self) -> u32 {
        self.chunk_shift - 6
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SearchParams {
    pub local_size: u32,
    pub layout: Layout,
    /// When true, uses GL_KHR_shader_subgroup_shuffle to broadcast m0 in 1 register cycle with ZERO barriers inside the 64x hot loop.
    pub subgroup_shuffle: bool,
}
impl SearchParams {
    /// One invocation owns one nonce (initial & final keccak_f800 execute once per hash with all 16 lanes active;
    /// the 16-lane group cooperates across h = 0..15 in the inner ProgPoW loop).
    pub fn hashes_per_group(&self) -> u32 {
        self.local_size
    }
}

fn rot32(e: &str, n: u32) -> String {
    let n = n % 32;
    if n == 0 {
        e.to_string()
    } else {
        format!("(({e}<<{n}u)|({e}>>{m}u))", e = e, n = n, m = 32 - n)
    }
}
fn rot64(e: &str, n: u32) -> String {
    let (e, n) = if n >= 32 { (format!("{}.yx", e), n - 32) } else { (e.to_string(), n) };
    if n == 0 {
        e
    } else {
        format!("uvec2(({e}.x<<{n}u)|({e}.y>>{m}u),({e}.y<<{n}u)|({e}.x>>{m}u))", e = e, n = n, m = 32 - n)
    }
}

/// keccak-f800 (22 rounds), fully unrolled with immediate round constants (zero dynamic array indexing or local-memory spills).
fn keccak_f800_fn(out: &mut String) {
    out.push_str("void keccak_f800(inout uint a[25]) {\n");
    for r in 0..22 {
        out.push_str("  {\n");
        for i in 0..5 {
            let _ = writeln!(out, "    uint c{i} = a[{i}]^a[{}]^a[{}]^a[{}]^a[{}];", i + 5, i + 10, i + 15, i + 20);
        }
        for i in 0..5 {
            let _ = writeln!(out, "    uint d{i} = c{} ^ {};", (i + 4) % 5, rot32(&format!("c{}", (i + 1) % 5), 1));
        }
        for i in 0..25 {
            let _ = writeln!(out, "    a[{i}] ^= d{};", i % 5);
        }
        out.push_str("    uint t = a[1];\n");
        for i in 0..24 {
            let j = PILN[i];
            let _ = writeln!(out, "    {{ uint b = a[{j}]; a[{j}] = {}; t = b; }}", rot32("t", ROTC[i]));
        }
        for j in (0..25).step_by(5) {
            let _ = writeln!(out, "    {{ uint b0=a[{}],b1=a[{}],b2=a[{}],b3=a[{}],b4=a[{}];", j, j + 1, j + 2, j + 3, j + 4);
            let _ = writeln!(out, "      a[{}]^=~b1&b2; a[{}]^=~b2&b3; a[{}]^=~b3&b4; a[{}]^=~b4&b0; a[{}]^=~b0&b1; }}", j, j + 1, j + 2, j + 3, j + 4);
        }
        let _ = writeln!(out, "    a[0] ^= {:#010x}u;\n  }}", RC64[r] as u32);
    }
    out.push_str("}\n");
}

/// keccak-f1600 (24 rounds) on uvec2 lanes (x = low word, y = high word), fully unrolled with immediate round constants.
fn keccak_f1600_fn(out: &mut String) {
    out.push_str("void keccak_f1600(inout uvec2 a[25]) {\n");
    for r in 0..24 {
        out.push_str("  {\n");
        for i in 0..5 {
            let _ = writeln!(out, "    uvec2 c{i} = a[{i}]^a[{}]^a[{}]^a[{}]^a[{}];", i + 5, i + 10, i + 15, i + 20);
        }
        for i in 0..5 {
            let _ = writeln!(out, "    uvec2 d{i} = c{} ^ {};", (i + 4) % 5, rot64(&format!("c{}", (i + 1) % 5), 1));
        }
        for i in 0..25 {
            let _ = writeln!(out, "    a[{i}] ^= d{};", i % 5);
        }
        out.push_str("    uvec2 t = a[1];\n");
        for i in 0..24 {
            let j = PILN[i];
            let _ = writeln!(out, "    {{ uvec2 b = a[{j}]; a[{j}] = {}; t = b; }}", rot64("t", ROTC[i]));
        }
        for j in (0..25).step_by(5) {
            let _ = writeln!(out, "    {{ uvec2 b0=a[{}],b1=a[{}],b2=a[{}],b3=a[{}],b4=a[{}];", j, j + 1, j + 2, j + 3, j + 4);
            let _ = writeln!(out, "      a[{}]^=~b1&b2; a[{}]^=~b2&b3; a[{}]^=~b3&b4; a[{}]^=~b4&b0; a[{}]^=~b0&b1; }}", j, j + 1, j + 2, j + 3, j + 4);
        }
        let _ = writeln!(out, "    a[0] ^= uvec2({:#010x}u,{:#010x}u);\n  }}", RC64[r] as u32, (RC64[r] >> 32) as u32);
    }
    out.push_str("}\n");
}

fn merge_stmt(dst: u8, x: &str, r: u32) -> String {
    let a = format!("m{}", dst);
    match r % 4 {
        0 => format!("{a} = {a}*33u + {x};", a = a, x = x),
        1 => format!("{a} = ({a}^{x})*33u;", a = a, x = x),
        2 => format!("{a} = {} ^ {x};", rot32(&a, ((r >> 16) % 31) + 1), a = a, x = x),
        _ => format!("{a} = {} ^ {x};", rot32(&a, 32 - (((r >> 16) % 31) + 1)), a = a, x = x),
    }
}
fn math_expr(a: &str, b: &str, r: u32) -> String {
    match r % 11 {
        0 => format!("({a}+{b})"),
        1 => format!("({a}*{b})"),
        2 => format!("mulhi({a},{b})"),
        3 => format!("min({a},{b})"),
        4 => format!("rotl32({a},{b})"),
        5 => format!("rotr32({a},{b})"),
        6 => format!("({a}&{b})"),
        7 => format!("({a}|{b})"),
        8 => format!("({a}^{b})"),
        9 => format!("(uint(31-findMSB({a}))+uint(31-findMSB({b})))"),
        _ => format!("uint(bitCount({a})+bitCount({b}))"),
    }
}

/// The unrolled body of one DAG loop for one lane: 11 cache reads + 18 maths + 4 DAG merges.
pub fn program_body(p: &Program) -> String {
    let mut s = String::new();
    for st in &p.steps {
        match *st {
            Step::Cache { src, dst, r } => {
                let x = format!("sh_cdag[m{} & {}u]", src, CDAG_WORDS - 1);
                let _ = writeln!(s, "    {}", merge_stmt(dst, &x, r));
            }
            Step::Math { s1, s2, mr, dst, r } => {
                let e = math_expr(&format!("m{}", s1), &format!("m{}", s2), mr);
                let _ = writeln!(s, "    {}", merge_stmt(dst, &e, r));
            }
        }
    }
    let comp = ["x", "y", "z", "w"];
    for i in 0..4 {
        let _ = writeln!(s, "    {}", merge_stmt(p.dag[i].0, &format!("dg.{}", comp[i]), p.dag[i].1));
    }
    s
}

pub fn search_shader(p: &Program, sp: &SearchParams) -> String {
    let teams = sp.local_size / 16;
    let nch = sp.layout.chunks();
    let ds = (sp.layout.dataset_bytes / 256) as u32;
    let modulus = 64u32.wrapping_mul(ds) / 64; // go-quai: 64*datasetSize/(lanes*dagLoads) in uint32
    let mut s = String::with_capacity(64 * 1024);
    let _ = writeln!(s, "#version 450\n// KawPoW search kernel, period {} (generated, subgroup_shuffle={})", p.period, sp.subgroup_shuffle);
    if sp.subgroup_shuffle {
        s.push_str("#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_shuffle : require\n#extension GL_KHR_shader_subgroup_shuffle_relative : require\n");
    }
    let _ = writeln!(s, "layout(local_size_x = {}) in;", sp.local_size);
    s.push_str("layout(std430, set=0, binding=0) buffer Out { uint count; uint data[]; } outb;\n");
    for i in 0..nch {
        let _ = writeln!(s, "layout(std430, set=0, binding={}) readonly buffer D{i} {{ uvec4 d[]; }} dag{i};", i + 1, i = i);
    }
    s.push_str("layout(push_constant) uniform PC { uint hh[8]; uint nonce_lo; uint nonce_hi; uint t0; uint t1; } pc;\n");
    if sp.subgroup_shuffle {
        // Exact 16,384 bytes (16.000 KiB) shared memory per workgroup (sh_cdag only).
        let _ = writeln!(s, "shared uint sh_cdag[{}];", CDAG_WORDS);
    } else {
        let _ = writeln!(
            s,
            "shared uint sh_cdag[{}];\nshared uint sh_m0[2][{}];\nshared uint sh_lr[{}];\nshared uint sh_s0[{}];\nshared uint sh_s1[{}];",
            CDAG_WORDS, teams, sp.local_size, sp.local_size, sp.local_size
        );
    }
    let _ = writeln!(s, "const uint MAXR = {}u;", MAX_RESULTS);
    s.push_str(&FastMod::new(modulus).emit_glsl("fast_mod_rows"));
    s.push_str(
        "uint fnv1a(uint h, uint d) { return (h ^ d) * 0x01000193u; }\n\
uint mulhi(uint a, uint b) { uint hi, lo; umulExtended(a, b, hi, lo); return hi; }\n\
uint rotl32(uint a, uint b) { uint n = b & 31u; return (a << n) | (a >> ((32u - n) & 31u)); }\n\
uint rotr32(uint a, uint b) { uint n = b & 31u; return (a >> n) | (a << ((32u - n) & 31u)); }\n\
uint kiss99(inout uint z, inout uint w, inout uint jsr, inout uint jcong) {\n\
  z = 36969u * (z & 65535u) + (z >> 16);\n  w = 18000u * (w & 65535u) + (w >> 16);\n  uint mwc = (z << 16) + w;\n\
  jsr ^= jsr << 17; jsr ^= jsr >> 13; jsr ^= jsr << 5;\n  jcong = 69069u * jcong + 1234567u;\n  return (mwc ^ jcong) + jsr;\n}\n\
uint bswap(uint x) { return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8) | ((x >> 8) & 0xff00u) | (x >> 24); }\n",
    );
    keccak_f800_fn(&mut s);
    // DAG fetch across chunks
    s.push_str("uvec4 fetch(uint row, uint part) {\n");
    if nch == 1 {
        s.push_str("  return dag0.d[(row << 4) + part];\n}\n");
    } else {
        let _ = writeln!(s, "  uint c = row >> {}u; uint li = ((row & {}u) << 4) + part;", sp.layout.rows_shift(), (1u32 << sp.layout.rows_shift()) - 1);
        s.push_str("  switch (c) {\n");
        for i in 0..nch {
            let _ = writeln!(s, "    case {i}u: return dag{i}.d[li];", i = i);
        }
        s.push_str("  }\n  return uvec4(0u);\n}\n");
    }
    s.push_str("void main() {\n  uint lid = gl_LocalInvocationID.x;\n");
    let _ = writeln!(s, "  for (uint i = lid; i < {}u; i += {}u) {{ uvec4 v = dag0.d[i]; sh_cdag[4u*i] = v.x; sh_cdag[4u*i+1u] = v.y; sh_cdag[4u*i+2u] = v.z; sh_cdag[4u*i+3u] = v.w; }}", CDAG_WORDS / 4, sp.local_size);
    let _ = writeln!(
        s,
        "  uint st0, st1, st2, st3, st4, st5, st6, st7;\n  {{\n    uint gid = gl_WorkGroupID.x * {}u + lid;\n    uint nlo = pc.nonce_lo + gid; uint nhi = pc.nonce_hi + (nlo < gid ? 1u : 0u);\n    uint st[25];\n    for (int i = 0; i < 8; i++) st[i] = pc.hh[i];\n    st[8] = nlo; st[9] = nhi;",
        sp.local_size
    );
    for i in 10..25 {
        let _ = writeln!(s, "    st[{}] = {}u;", i, RAVENCOIN_KAWPOW[i - 10]);
    }
    s.push_str("    keccak_f800(st);\n    st0 = st[0]; st1 = st[1]; st2 = st[2]; st3 = st[3];\n    st4 = st[4]; st5 = st[5]; st6 = st[6]; st7 = st[7];\n  }\n  uint res[8];\n  for (int i = 0; i < 8; i++) res[i] = 0u;\n");
    if sp.subgroup_shuffle {
        s.push_str("  uint sgb = gl_SubgroupInvocationID & ~15u;\n  uint lane = gl_SubgroupInvocationID & 15u;\n  memoryBarrierShared(); barrier();\n  for (uint h = 0u; h < 16u; h++) {\n    uint hs0 = subgroupShuffle(st0, sgb | h);\n    uint hs1 = subgroupShuffle(st1, sgb | h);\n");
    } else {
        s.push_str("  uint hid = lid >> 4u;\n  uint lane = lid & 15u;\n  sh_s0[lid] = st0; sh_s1[lid] = st1;\n  memoryBarrierShared(); barrier();\n  for (uint h = 0u; h < 16u; h++) {\n    uint hs0 = sh_s0[(hid << 4u) + h];\n    uint hs1 = sh_s1[(hid << 4u) + h];\n");
    }
    s.push_str("    uint h0 = 0x811c9dc5u;\n    uint z = fnv1a(h0, hs0); h0 = z;\n    uint w = fnv1a(h0, hs1); h0 = w;\n    uint jsr = fnv1a(h0, lane); h0 = jsr;\n    uint jcong = fnv1a(h0, lane);\n");
    for i in 0..32 {
        let _ = writeln!(s, "    uint m{i} = kiss99(z, w, jsr, jcong);", i = i);
    }
    s.push_str("    for (uint loop = 0u; loop < 64u; loop++) {\n");
    if sp.subgroup_shuffle {
        s.push_str("      uint m0_b = subgroupShuffle(m0, sgb | (loop & 15u));\n      uint g = fast_mod_rows(m0_b);\n      uvec4 dg = fetch(g, (lane ^ loop) & 15u);\n");
    } else {
        s.push_str("      if (lane == (loop & 15u)) sh_m0[loop & 1u][hid] = m0;\n      memoryBarrierShared(); barrier();\n");
        s.push_str("      uint g = fast_mod_rows(sh_m0[loop & 1u][hid]);\n      uvec4 dg = fetch(g, (lane ^ loop) & 15u);\n");
    }
    s.push_str(&program_body(p));
    s.push_str("    }\n    uint lr = 0x811c9dc5u;\n");
    for i in 0..32 {
        let _ = writeln!(s, "    lr = fnv1a(lr, m{});", i);
    }
    if sp.subgroup_shuffle {
        // Subgroup-convergent reduction across the 16-lane team (zero extra shared memory, zero barriers inside loop).
        s.push_str("    uint lr_pair = fnv1a(fnv1a(0x811c9dc5u, lr), subgroupShuffleXor(lr, 8u));\n    for (uint i = 0u; i < 8u; i++) {\n      uint r_i = subgroupShuffle(lr_pair, sgb + i);\n      if (lane == h) res[i] = r_i;\n    }\n  }\n");
    } else {
        s.push_str("    sh_lr[lid] = lr;\n    memoryBarrierShared(); barrier();\n    if (lane == h) {\n      uint base = hid * 16u;\n      for (uint i = 0u; i < 8u; i++) res[i] = fnv1a(fnv1a(0x811c9dc5u, sh_lr[base + i]), sh_lr[base + i + 8u]);\n    }\n    memoryBarrierShared(); barrier();\n  }\n");
    }
    s.push_str("  {\n    uint fin[25];\n    fin[0] = st0; fin[1] = st1; fin[2] = st2; fin[3] = st3;\n    fin[4] = st4; fin[5] = st5; fin[6] = st6; fin[7] = st7;\n    for (uint i = 0u; i < 8u; i++) fin[8u + i] = res[i];\n");
    for i in 16..25 {
        let _ = writeln!(s, "    fin[{}] = {}u;", i, RAVENCOIN_KAWPOW[i - 16]);
    }
    let _ = writeln!(
        s,
        "    keccak_f800(fin);\n    uint d0 = bswap(fin[0]); uint d1 = bswap(fin[1]);\n    if (d0 < pc.t0 || (d0 == pc.t0 && d1 <= pc.t1)) {{\n      uint idx = atomicAdd(outb.count, 1u);\n      if (idx < MAXR) {{\n        uint gid = gl_WorkGroupID.x * {}u + lid;\n        uint nlo = pc.nonce_lo + gid; uint nhi = pc.nonce_hi + (nlo < gid ? 1u : 0u);\n        uint o = idx * 10u;\n        outb.data[o] = nlo; outb.data[o + 1u] = nhi;\n        for (uint i = 0u; i < 8u; i++) outb.data[o + 2u + i] = res[i];\n      }}\n    }}\n  }}\n}}",
        sp.local_size
    );
    s
}

/// DAG item generator. One invocation = one 64-byte item. Push constants: first item, item count.
pub fn dag_shader(cache_rows: u32, layout: &Layout, local_size: u32) -> String {
    let nch = layout.chunks();
    let mut s = String::with_capacity(32 * 1024);
    let _ = writeln!(s, "#version 450\nlayout(local_size_x = {}) in;", local_size);
    s.push_str("layout(std430, set=0, binding=0) readonly buffer C { uvec4 c[]; } cache;\n");
    for i in 0..nch {
        let _ = writeln!(s, "layout(std430, set=0, binding={}) writeonly buffer D{i} {{ uvec4 d[]; }} dag{i};", i + 1, i = i);
    }
    s.push_str("layout(push_constant) uniform PC { uint first; uint count; } pc;\n");
    let _ = writeln!(s, "const uint ROWS = {}u;", cache_rows);
    s.push_str(&FastMod::new(cache_rows).emit_glsl("fast_mod_cache"));
    keccak_f1600_fn(&mut s);
    s.push_str("uint fnv(uint a, uint b) { return a * 0x01000193u ^ b; }\n");
    s.push_str("void put(uint idx, uvec4 a, uvec4 b, uvec4 c, uvec4 d) {\n");
    let _ = writeln!(s, "  uint ch = idx >> {}u; uint li = (idx & {}u) << 2;", layout.items_shift(), (1u32 << layout.items_shift()) - 1);
    if nch == 1 {
        s.push_str("  dag0.d[li] = a; dag0.d[li+1u] = b; dag0.d[li+2u] = c; dag0.d[li+3u] = d;\n");
    } else {
        s.push_str("  switch (ch) {\n");
        for i in 0..nch {
            let _ = writeln!(s, "    case {i}u: dag{i}.d[li] = a; dag{i}.d[li+1u] = b; dag{i}.d[li+2u] = c; dag{i}.d[li+3u] = d; break;", i = i);
        }
        s.push_str("  }\n");
    }
    s.push_str("}\nvoid main() {\n  uint gid = gl_GlobalInvocationID.x;\n  if (gid >= pc.count) return;\n  uint idx = pc.first + gid;\n  uint base = fast_mod_cache(idx) * 4u;\n");
    s.push_str("  uvec4 q0 = cache.c[base], q1 = cache.c[base+1u], q2 = cache.c[base+2u], q3 = cache.c[base+3u];\n  q0.x ^= idx;\n");
    s.push_str("  uvec2 a[25];\n  a[0]=uvec2(q0.x,q0.y); a[1]=uvec2(q0.z,q0.w); a[2]=uvec2(q1.x,q1.y); a[3]=uvec2(q1.z,q1.w);\n  a[4]=uvec2(q2.x,q2.y); a[5]=uvec2(q2.z,q2.w); a[6]=uvec2(q3.x,q3.y); a[7]=uvec2(q3.z,q3.w);\n  a[8]=uvec2(1u,0x80000000u);\n  for (int i = 9; i < 25; i++) a[i] = uvec2(0u);\n  keccak_f1600(a);\n");
    for k in 0..8 {
        let _ = writeln!(s, "  uint x{} = a[{}].x; uint x{} = a[{}].y;", 2 * k, k, 2 * k + 1, k);
    }
    s.push_str("  for (uint i0 = 0u; i0 < 32u; i0++) {\n    uint ib = i0 * 16u;\n");
    for j in 0..16 {
        let _ = writeln!(s, "    {{ uint p = fast_mod_cache(fnv(idx ^ (ib + {j}u), x{j})) * 4u; uvec4 r0 = cache.c[p], r1 = cache.c[p+1u], r2 = cache.c[p+2u], r3 = cache.c[p+3u];", j = j);
        // each parent mixes all 16 words
        for (k, (r, comp)) in [(0, "x"), (0, "y"), (0, "z"), (0, "w"), (1, "x"), (1, "y"), (1, "z"), (1, "w"), (2, "x"), (2, "y"), (2, "z"), (2, "w"), (3, "x"), (3, "y"), (3, "z"), (3, "w")].iter().enumerate() {
            let _ = writeln!(s, "      x{k} = x{k} * 0x01000193u ^ r{r}.{c};", k = k, r = r, c = comp);
        }
        s.push_str("    }\n");
    }
    s.push_str("  }\n");
    s.push_str("  a[0]=uvec2(x0,x1); a[1]=uvec2(x2,x3); a[2]=uvec2(x4,x5); a[3]=uvec2(x6,x7);\n  a[4]=uvec2(x8,x9); a[5]=uvec2(x10,x11); a[6]=uvec2(x12,x13); a[7]=uvec2(x14,x15);\n  a[8]=uvec2(1u,0x80000000u);\n  for (int i = 9; i < 25; i++) a[i] = uvec2(0u);\n  keccak_f1600(a);\n");
    s.push_str("  put(idx, uvec4(a[0].x,a[0].y,a[1].x,a[1].y), uvec4(a[2].x,a[2].y,a[3].x,a[3].y), uvec4(a[4].x,a[4].y,a[5].x,a[5].y), uvec4(a[6].x,a[6].y,a[7].x,a[7].y));\n}\n");
    s
}

pub fn _unused(_: u32) {
    let _ = ROTC;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_shader_drops_rows_mod_and_recomputes_nlo_nhi() {
        let layout = Layout::new(64 << 20);
        let prog = Program::generate(4001);
        for shuffle in [false, true] {
            let src = search_shader(&prog, &SearchParams { local_size: 128, layout, subgroup_shuffle: shuffle });
            assert!(!src.contains("ROWS_MOD"), "unused ROWS_MOD must be removed (shuffle={})", shuffle);
            let hot_start = src.find("for (uint h = 0u; h < 16u; h++)").expect("hot loop start");
            let hit_branch = src.find("if (idx < MAXR)").expect("candidate hit branch");
            let hot = &src[hot_start..hit_branch];
            assert!(!hot.contains("nlo") && !hot.contains("nhi") && !hot.contains("gid"), "nlo/nhi/gid must not stay live across the 16x64 hot loop (shuffle={})", shuffle);
            let before = &src[..hot_start];
            let after = &src[hit_branch..];
            assert!(before.contains("uint nlo = pc.nonce_lo + gid;") && before.contains("uint nhi = pc.nonce_hi + (nlo < gid ? 1u : 0u);"));
            assert!(after.contains("uint gid = gl_WorkGroupID.x * 128u + lid;"));
            assert!(after.contains("uint nlo = pc.nonce_lo + gid;") && after.contains("uint nhi = pc.nonce_hi + (nlo < gid ? 1u : 0u);"));
        }
    }
}
