//! Runtime GLSL -> SPIR-V compilation by spawning glslc (absolute path), with an on-disk SPIR-V cache.
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn find_glslc(explicit: Option<&str>) -> Result<PathBuf, String> {
    let mut cands: Vec<PathBuf> = vec![];
    if let Some(e) = explicit {
        cands.push(e.into());
    }
    if let Ok(e) = std::env::var("HARTII_GLSLC") {
        cands.push(e.into());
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
    cands.push("glslc".into());
    for c in &cands {
        if c.is_absolute() && c.exists() {
            return Ok(c.clone());
        }
    }
    // last resort: bare name through PATH
    if Command::new("glslc").arg("--version").output().is_ok() {
        return Ok("glslc".into());
    }
    Err("glslc not found: pass --glslc <absolute path> or set HARTII_GLSLC".into())
}

/// Compile `src` to SPIR-V bytes. `key` names the cache entry (same key + same source hash = cache hit).
pub fn compile(glslc: &Path, src: &str, key: &str, cache_dir: &Path, opt: bool) -> Result<(Vec<u8>, bool), String> {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in src.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    let _ = std::fs::create_dir_all(cache_dir);
    let spv = cache_dir.join(format!("{}-{:016x}{}.spv", key, h, if opt { "-O" } else { "" }));
    if let Ok(b) = std::fs::read(&spv) {
        if b.len() > 20 && b.len() % 4 == 0 {
            return Ok((b, true));
        }
    }
    let comp = cache_dir.join(format!("{}-{:016x}.comp", key, h));
    std::fs::write(&comp, src).map_err(|e| format!("write {}: {}", comp.display(), e))?;
    let tmp = cache_dir.join(format!("{}-{:016x}.tmp{}", key, h, std::process::id()));
    let mut cmd = Command::new(glslc);
    cmd.arg("-fshader-stage=compute").arg("--target-env=vulkan1.1");
    cmd.arg(if opt { "-O" } else { "-O0" });
    cmd.arg("-o").arg(&tmp).arg(&comp);
    let out = cmd.output().map_err(|e| format!("spawn {}: {}", glslc.display(), e))?;
    if !out.status.success() {
        return Err(format!("glslc failed ({}): {}", out.status, String::from_utf8_lossy(&out.stderr).chars().take(2000).collect::<String>()));
    }
    let bytes = std::fs::read(&tmp).map_err(|e| format!("read spv: {}", e))?;
    let _ = std::fs::rename(&tmp, &spv);
    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(&comp);
    Ok((bytes, false))
}
