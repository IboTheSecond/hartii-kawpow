# hartii-kawpow — Honest Benchmark Protocol (RTX / RDNA)

`hartii-kawpow` (`0.6.0`) is **beta** until measured on a real discrete GPU (>= 8 GiB `DEVICE_LOCAL` VRAM) at the live full-epoch DAG (~5.86 GiB+) and compared side-by-side against established KawPoW miners (`T-Rex`, `lolMiner`, `TeamRedMiner`).

> **Do not optimize kernels blind.** Collect real numbers on physical hardware first.

## 0. Build & Runtime Setup (Vulkan SDK `glslc`)

`hartii-kawpow` compiles per-period GLSL compute kernels at run time using `glslc`:
* **Install the LunarG Vulkan SDK** so `glslc` is available (`C:/VulkanSDK/<version>/Bin/glslc.exe` on Windows, or distro `shaderc`/`glslc` + `libvulkan1` on Linux). Override explicitly with `--glslc <path>` or `HARTII_GLSLC` if installed in a custom folder.
* **Windows build without Visual Studio C++ Build Tools (GNU toolchain)**:
  ```bash
  rustup toolchain install stable-x86_64-pc-windows-gnu
  cargo +stable-x86_64-pc-windows-gnu build --release --offline
  cargo +stable-x86_64-pc-windows-gnu test --release --offline
  ```
  *(On machines with MSVC C++ Build Tools or on Linux, plain `cargo build --release` works as well.)*

## 1. Pre-flight & Correctness Check

```powershell
target\release\hartii-kawpow.exe info
target\release\hartii-kawpow.exe selftest
target\release\hartii-kawpow.exe selftest --subgroup on
```

Confirm `info` selects the discrete GPU's `DEVICE_LOCAL` VRAM heap (>= 8192 MiB) and `selftest` passes with `0` CPU validation mismatches (`gpu_invalid = 0`).

## 2. Offline Full-Epoch Benchmark (Steady-State Timing)

Run a 60-second steady-state benchmark at the live Ravencoin/Quai donor height (e.g. `4669902` -> epoch `622`, ~`6000 MiB` DAG):

```powershell
target\release\hartii-kawpow.exe bench --height 4669902 --duration 60 --bits 24
```

In `0.5.0+`, `--duration 60` starts counting **only after** the CPU light cache build, GPU DAG build, initial period shader compilation, and 1-nonce GPU-vs-CPU KAT finish. The `bench summary:` line reports pure **steady-state MH/s** alongside the excluded setup seconds and total wall-clock average so cold-start DAG builds never distort the benchmark rate.

*(For < 8 GiB development machines only, synthetic `--dag-mb 256` is purely a pipeline check — never report synthetic DAG MH/s as real mining speed.)*

## 3. Same-Box Comparison vs T-Rex / lolMiner

Point both miners at a local `hartii-miner` KawPoW lane (`127.0.0.1:3335`) with identical GPU power limit & clocks for 5 minutes each:

```powershell
# T-Rex baseline (NVIDIA)
t-rex -a kawpow -o stratum+tcp://127.0.0.1:3335 -u <your-quai-address>.bench -p x

# lolMiner baseline (NVIDIA / AMD)
lolMiner --algo KAWPOW --pool 127.0.0.1:3335 --user <your-quai-address>.bench

# hartii-kawpow 0.6.0 (beta; sends eth_submitHashrate keepalives, never submits shares in --dry-run)
target\release\hartii-kawpow.exe mine --pool stratum+tcp://127.0.0.1:3335 --user <your-quai-address>.bench --dry-run
```

## 4. Required Report Format

Always publish every field below together — never a bare MH/s number:

| Field | Value |
|---|---|
| GPU model & `DEVICE_LOCAL` VRAM | *(e.g. NVIDIA RTX 4070 12 GiB)* |
| OS, Vulkan driver & `glslc` version | *(e.g. Windows 11, NVIDIA 566.xx, Vulkan SDK 1.4.363)* |
| Epoch & DAG size | *(e.g. epoch 622, 6000 MiB)* |
| `hartii-kawpow` steady MH/s, setup s & Watts | *(pending physical RTX/RDNA run)* |
| `T-Rex` / `lolMiner` steady MH/s & Watts | *(pending same-box run)* |
| Delta (`hartii-kawpow` vs baseline) | *(pending)* |
| Mainnet workshares accepted | **none yet (mainnet proof pending)** |
