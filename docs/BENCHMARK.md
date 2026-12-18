# hartii-kawpow — Honest Benchmark Protocol (RTX / RDNA)

`hartii-kawpow` is **beta** until measured on a real discrete GPU (>= 8 GiB VRAM) at the live full-epoch DAG (~5.86 GiB+) and compared side-by-side against established KawPoW miners (`T-Rex`, `lolMiner`, `TeamRedMiner`).

> **Do not optimize kernels blind.** Collect real numbers on physical hardware first.

## 1. Pre-flight & Correctness Check

```powershell
target\release\hartii-kawpow.exe info
target\release\hartii-kawpow.exe selftest
```

Confirm `selftest` passes with `0` CPU validation mismatches (`gpu_invalid = 0`).

## 2. Offline Full-Epoch Benchmark

Run a 60-second benchmark at the live Ravencoin/Quai donor height (e.g. `4669902` -> epoch `622`, ~`6000 MiB` DAG):

```powershell
target\release\hartii-kawpow.exe bench --height 4669902 --duration 60 --bits 24
```

*(For < 8 GiB test machines only, synthetic `--dag-mb 256` is purely a pipeline check — never report synthetic DAG MH/s as real mining speed.)*

## 3. Same-Box Comparison vs T-Rex / lolMiner

Point both miners at a local `hartii-miner` dry-run KawPoW lane (`127.0.0.1:3335`) with identical GPU power limit & clocks for 5 minutes each:

```powershell
# T-Rex baseline (NVIDIA)
t-rex -a kawpow -o stratum+tcp://127.0.0.1:3335 -u <your-quai-address>.bench -p x

# lolMiner baseline (NVIDIA / AMD)
lolMiner --algo KAWPOW --pool 127.0.0.1:3335 --user <your-quai-address>.bench

# hartii-kawpow (beta)
target\release\hartii-kawpow.exe mine --pool 127.0.0.1:3335 --user <your-quai-address>.bench --dry-run
```

## 4. Required Report Format

Always publish every field below together — never a bare MH/s number:

| Field | Value |
|---|---|
| GPU model & VRAM | *(e.g. NVIDIA RTX 4070 12 GiB)* |
| OS & Vulkan driver | *(e.g. Windows 11, NVIDIA 566.xx)* |
| Epoch & DAG size | *(e.g. epoch 622, 6000 MiB)* |
| `hartii-kawpow` steady MH/s & Watts | *(pending physical RTX/RDNA run)* |
| `T-Rex` / `lolMiner` steady MH/s & Watts | *(pending same-box run)* |
| Delta (`hartii-kawpow` vs baseline) | *(pending)* |
| Mainnet workshares accepted | **none yet (mainnet proof pending)** |
