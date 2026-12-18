//! Runtime GLSL -> SPIR-V compilation by spawning glslc (absolute path), with an atomic, bounded on-disk SPIR-V cache.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

pub const SPIRV_MAGIC: [u8; 4] = [0x03, 0x02, 0x23, 0x07];
pub const DEFAULT_MAX_CACHE_FILES: usize = 128;
static NEXT_COMPILE_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn is_valid_spirv(b: &[u8]) -> bool {
    b.len() >= 20 && b.len() % 4 == 0 && b[0..4] == SPIRV_MAGIC
}

pub fn find_glslc(explicit: Option<&str>) -> Result<PathBuf, String> {
    if let Some(e) = explicit {
        let p = PathBuf::from(e);
        if p.exists() {
            return Ok(p);
        }
        return Err(format!("explicit --glslc path '{}' not found", e));
    }
    let mut cands: Vec<PathBuf> = vec![];
    if let Ok(e) = std::env::var("HARTII_GLSLC") {
        if !e.trim().is_empty() {
            let p = PathBuf::from(&e);
            if p.exists() {
                return Ok(p);
            }
            return Err(format!("HARTII_GLSLC path '{}' not found", e));
        }
    }
    if let Ok(sdk) = std::env::var("VULKAN_SDK") {
        cands.push(Path::new(&sdk).join("Bin").join("glslc.exe"));
        cands.push(Path::new(&sdk).join("bin").join("glslc"));
    }
    cands.push("C:/VulkanSDK/1.4.363.0/Bin/glslc.exe".into());
    if let Ok(rd) = std::fs::read_dir("C:/VulkanSDK") {
        for e in rd.flatten() {
            cands.push(e.path().join("Bin").join("glslc.exe"));
        }
    }
    cands.push("/usr/bin/glslc".into());
    cands.push("/usr/local/bin/glslc".into());
    if let Ok(rd) = std::fs::read_dir("/opt/vulkan-sdk") {
        for e in rd.flatten() {
            cands.push(e.path().join("x86_64").join("bin").join("glslc"));
        }
    }
    for c in &cands {
        if c.is_absolute() && c.exists() {
            return Ok(c.clone());
        }
    }
    // last resort: bare name through PATH
    if Command::new("glslc").arg("--version").output().is_ok() {
        return Ok("glslc".into());
    }
    Err("glslc not found: install the Vulkan SDK (glslc), pass --glslc <path>, or set HARTII_GLSLC".into())
}

/// Best-effort cache pruning: keeps at most `max_spv_files` newest `.spv` files and removes stale `.tmp.*`/`.comp` artifacts.
pub fn prune_cache(cache_dir: &Path, max_spv_files: usize) {
    let Ok(rd) = std::fs::read_dir(cache_dir) else { return };
    let now = SystemTime::now();
    let mut spvs: Vec<(SystemTime, PathBuf)> = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else { continue };
        let mtime = entry.metadata().and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
        if name.ends_with(".spv") {
            spvs.push((mtime, p));
        } else if (name.contains(".tmp") || name.ends_with(".comp"))
            && now.duration_since(mtime).unwrap_or(Duration::ZERO) > Duration::from_secs(600)
        {
            let _ = std::fs::remove_file(p);
        }
    }
    if spvs.len() > max_spv_files {
        spvs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let drop_n = spvs.len() - max_spv_files;
        for (_, p) in spvs.into_iter().take(drop_n) {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Compile `src` to SPIR-V bytes. `key` names the cache entry (same key + same source hash = cache hit).
/// Cache reads validate SPIR-V magic; cache writes use atomic process+counter-unique temp files -> rename,
/// prune old entries, and fall back non-fatally when `cache_dir` is unwritable.
pub fn compile(glslc: &Path, src: &str, key: &str, cache_dir: &Path, opt: bool) -> Result<(Vec<u8>, bool), String> {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in src.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    let opt_tag = if opt { "-O" } else { "" };
    let stem = format!("{}-{:016x}{}", key, h, opt_tag);
    let spv = cache_dir.join(format!("{}.spv", stem));
    if let Ok(b) = std::fs::read(&spv) {
        if is_valid_spirv(&b) {
            return Ok((b, true));
        }
        let _ = std::fs::remove_file(&spv);
    }

    let mut child = Command::new(glslc)
        .arg("-fshader-stage=compute")
        .arg("--target-env=vulkan1.1")
        .arg(if opt { "-O" } else { "-O0" })
        .arg("-o")
        .arg("-")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {}: {}", glslc.display(), e))?;

    let mut stdin = child.stdin.take().ok_or("glslc stdin unavailable")?;
    let src_bytes = src.as_bytes();
    let out = std::thread::scope(|s| {
        s.spawn(move || {
            let _ = stdin.write_all(src_bytes);
            drop(stdin);
        });
        child.wait_with_output()
    })
    .map_err(|e| format!("wait {}: {}", glslc.display(), e))?;

    if !out.status.success() {
        return Err(format!(
            "glslc failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).chars().take(2000).collect::<String>()
        ));
    }
    let bytes = out.stdout;
    if !is_valid_spirv(&bytes) {
        return Err(format!("glslc returned invalid SPIR-V ({} bytes)", bytes.len()));
    }

    // Best-effort atomic cache persistence + pruning (non-fatal if cache_dir is read-only or full).
    if std::fs::create_dir_all(cache_dir).is_ok() {
        let seq = NEXT_COMPILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = cache_dir.join(format!("{}.tmp.{}.{}", stem, std::process::id(), seq));
        if std::fs::write(&tmp, &bytes).is_ok() {
            if std::fs::rename(&tmp, &spv).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
            prune_cache(cache_dir, DEFAULT_MAX_CACHE_FILES);
        } else {
            let _ = std::fs::remove_file(&tmp);
        }
    }
    Ok((bytes, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        let d = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("test-spv-cache")
            .join(format!("{}-{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn rejects_corrupt_cached_spv_and_recompiles() {
        let Ok(g) = find_glslc(None) else { return };
        let dir = scratch_dir("corrupt");
        let src = "#version 450\nlayout(local_size_x = 1) in;\nvoid main() {}\n";
        let (spv1, cached1) = compile(&g, src, "tiny", &dir, true).expect("initial compile");
        assert!(!cached1);
        assert!(is_valid_spirv(&spv1));

        for e in std::fs::read_dir(&dir).unwrap().flatten() {
            if e.path().extension().and_then(|s| s.to_str()) == Some("spv") {
                std::fs::write(e.path(), vec![0x41u8; 64]).unwrap();
            }
        }
        let (spv2, cached2) = compile(&g, src, "tiny", &dir, true).expect("recompile over corrupt cache");
        assert!(!cached2, "corrupt SPIR-V must not be treated as a cache hit");
        assert_eq!(&spv2[0..4], &[0x03, 0x02, 0x23, 0x07]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unwritable_cache_dir_falls_back_non_fatally() {
        let Ok(g) = find_glslc(None) else { return };
        let dir = scratch_dir("unwritable");
        let blocker_file = dir.join("not_a_dir");
        std::fs::write(&blocker_file, b"file blocking subdir creation").unwrap();
        let bad_cache = blocker_file.join("nested_cache");
        let src = "#version 450\nlayout(local_size_x = 1) in;\nvoid main() {}\n";
        let (spv, cached) = compile(&g, src, "fallback", &bad_cache, true)
            .expect("unwritable cache dir must fall back cleanly instead of failing");
        assert!(!cached);
        assert_eq!(&spv[0..4], &[0x03, 0x02, 0x23, 0x07]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_cache_caps_spv_count_and_cleans_temps() {
        let dir = scratch_dir("prune");
        for i in 0..40u32 {
            let p = dir.join(format!("search-p{}-deadbeef.spv", 1000 + i));
            std::fs::write(&p, vec![0x03, 0x02, 0x23, 0x07, 0, 0, 0, 0]).unwrap();
        }
        prune_cache(&dir, 16);
        let kept = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("spv"))
            .count();
        assert!(kept <= 16, "expected <= 16 .spv files after pruning, found {}", kept);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_compiles_on_shared_cache_dir_do_not_race() {
        let Ok(g) = find_glslc(None) else { return };
        let dir = scratch_dir("concurrent");
        let src = "#version 450\nlayout(local_size_x = 16) in;\nlayout(std430, set=0, binding=0) buffer B { uint x[]; } b;\nvoid main() { b.x[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x * 33u; }\n";
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let g2 = g.clone();
                let d2 = dir.clone();
                handles.push(s.spawn(move || {
                    let (spv, _) = compile(&g2, src, "race-key", &d2, true).expect("concurrent compile");
                    assert!(is_valid_spirv(&spv));
                    spv
                }));
            }
            let first = handles.remove(0).join().unwrap();
            for h in handles {
                assert_eq!(h.join().unwrap(), first);
            }
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_missing_glslc_errors_instead_of_substituting() {
        assert!(find_glslc(Some("C:/nonexistent/dir/glslc.exe")).is_err());
    }
}
