# Basalt (`sm_120` Blackwell Fastpath) + Multi-Model Switcher + Context-Optimization Proxy

A self-contained, production-ready Docker deployment in `/opt/basalt` for running the Blackwell-optimized **`basalt`     ** inference engine (`feat/blackwell-sm120-fastpath`, commit `da7acd967`, rebased onto upstream `v0.8.0` + `47f89aec1`) alongside a hardened **FastAPI + `httpx` context-optimization proxy sidecar**, **automatic multi-model discovery**, and an automated **host setup script (`install.sh`)**.

- **Zero host `/opt/basalt` dependency:** Uses its own source checkout, `./models` bind mount, local Docker images (`basalt:latest`, `basalt-proxy:latest`, `pull_policy: never`), and compose network (`basalt_default`).
- **Dynamic multi-model switching:** Drop any supported `.basalt` pack (Qwen4, Gemma 4, Inkling 2 Mini, DeepSeek, Qwen3.5/3.8, GLM, etc.) into `./models/` and restart `basalt` — every model auto-appears in the Basalt Web UI switcher and `/v1/models` with zero config edits.
- **Dual endpoints out of the box:**
  - **`:8080`** — Direct Basalt OpenAI / Anthropic / llama.cpp-compatible API + Web UI (raw 131k context, untouched prompts, `/props`, `/v1/answer_now`).
  - **`:8081`** — Context-optimization proxy sidecar (idempotent prompt pruning + KV-cache-friendly watermark compaction forwarding to `basalt:8080`).

---

## Architecture Overview

```mermaid
flowchart LR
    DirectClient["Direct Client / Unsloth Studio / Web UI<br/>(raw 131k context)"] -->|"HTTP / SSE (0.0.0.0:8080)"| Basalt["basalt Container<br/>(sm_120 fastpath, BASALT_MODELS=all, --kv fp8)"]
    ProxyClient["Long-Session / Tool-Heavy Agent"] -->|"HTTP / SSE (0.0.0.0:8081)"| Proxy["basalt-proxy Sidecar<br/>(FastAPI + httpx, non-root)"]
    Proxy -->|"Pruning + Watermark Compaction<br/>Host: localhost:8080"| Basalt
    Basalt --- Models[("./models -> /models<br/>(auto-discovered *.basalt packs)")]
    Basalt --- GPU["NVIDIA RTX PRO 4000 Blackwell<br/>(sm_120 isolated via NVIDIA_VISIBLE_DEVICES)"]
```

---

## What's Different: Stock Basalt vs. `/opt/basalt` vs. `/opt/basalt`

| Area | Stock Upstream `jesdga95/basalt` | Original `/opt/basalt` Deployment | `/opt/basalt` (This Stack) |
|---|---|---|---|
| **Engine Commit & Upstream Fixes** | Upstream `v0.8.0` (`e55eb3f27`) / `main` | Older `requirements.txt`-era build | Rebased onto **`upstream/main` (`47f89aec1`)** (vectorized AVX-2 NVFP4 CPU-spilled experts, solo DFlash 2 PLE prefetch, `>32k` union-walk + split-D prefill, tool-call KV prefix-cache resume, elastic-KV/vision fixes, `--conversation-idle-seconds`) + 3 Blackwell fastpath commits (`da7acd967`) |
| **Blackwell Topology Specialization** | Generic multi-GPU / multi-slot paths | Default build | Compile-time **`-DBASALT_SINGLE_GPU_FASTPATH=1`** (strips multi-GPU/multi-slot checks when `n_act=1`, automatically falls through to continuous batching when `n_act>1`) and **`-DBASALT_BLACKWELL_EP2=1`** (2× `sm_120` direct CUDA P2P) + **5 granular NVTX ranges** |
| **KV Cache (`E4M3FN` FP8) & Prefix Reuse** | `qwen4exp` supports `fp16` / `int8` / `nvfp4` / `k8v4` / `k8v5` | Defaults to `BASALT_KV=int8` | Adds native unit-scale **`--kv fp8`** (`--kv-cache-type fp8`), default `BASALT_KV=fp8` (KLD `0.0066` vs `int8`, `0.0104` vs `fp16`) + **32-token block-aligned prefix KV reuse** (`8,192`-tok compaction anchor stride) |
| **Spilled MoE Expert Read-Ahead** | On-demand CPU/VRAM loading | Baseline | **`CpuWarm` top-4 `L+1` predictive missed-expert `advise_cpu` read-ahead** + top-1 L3-capped warming + 2 MiB HugePage validation |
| **Multi-Model Auto-Discovery** | Manual `basalt_config.json` editing | Single `BASALT_MODEL` only | **`BASALT_AUTO_DISCOVER=true`** scans `./models/*.basalt` automatically at startup, skips multi-part tails (`-02.basalt`+), places model-specific flags (`ple-io`, `resident-experts`) in top-level `"engine"` so Qwen4, Gemma 4, and Inkling 2 Mini coexist cleanly |
| **v0.8.0 Packaging & Compose Hygiene** | `pyproject.toml` + `uv.lock` checked by `basalt doctor` | Older `Dockerfile` (`requirements.txt`, `server.slots`) | Installs 9 pinned `pyproject.toml` deps into `/opt/basalt/.venv`, copies `uv.lock`, maps `BASALT_MAX_RUNNING` → `max-running`, sets `pull_policy: never` so local images never trigger Docker Hub `pull access denied` |
| **Context-Compaction Proxy** | Not included | Separate compose stack on external network | Built directly into `docker-compose.yaml` (`0.0.0.0:8081` → `basalt:8080`) with Basalt v0.8.0 DNS-rebinding `Host:` compatibility (`hostname: basalt` + `BASALT_UPSTREAM_HOST_HEADER`) |
| **Host Provisioning & LoRA Tooling** | Manual | `setup_env.sh` (HF venv only) | Full 7-stage **`install.sh`** (Docker, NVIDIA CTK, Blackwell GPU isolation, reversible `sysctl`/THP/`memlock`/HugePages tuning, `basalt doctor`) + **`build_pi_adapted.sh`** (~6 GB low-RAM Qwen4 attention-LoRA splice builder) |

### Verified Performance & Parity (RTX PRO 4000 Blackwell 24 GiB, `sm_120`)
- **Quality & Safety:** `163/163` CPU tests passed, `5/5` GPU QSA/KV tests passed, `compute-sanitizer --tool memcheck`: **`0 errors`**, exact greedy parity (`tools/gpu_identity.py`): **`237/237` (resident)** and **`242/242` (spilled `--expert-cache 6000`) `GPU IDENTICAL`**.
- **Phase 2 (`--kv fp8` vs. `--kv int8`):**
  - Prompt prefill (`pp`): **`+4.6%`** at `40k` (`14,042 tok/s`), **`+7.1%`** at `92k` (`13,448 tok/s`), **`+8.1%`** at `128k` (`13,019 tok/s`).
  - Decode (`tg`): **`-4.4%`** `ms/win` on `conv`, **`+2.7%`** on `struct` (`612.3 tok/s`), **`+4.2%`** on `prose` (`230.8 tok/s`).
- **Phase 3 (Spilled-Expert Decode, `--expert-cache 6000` + `hugetlb`):**
  - **`+7.2%`** (`conv`), **`+3.2%`** (`struct`), **`+6.2%`** (`prose`).

---

## Directory Layout

```text
/opt/basalt/
├── README.md              # This guide
├── install.sh             # Automated 7-stage host preparation & container installer
├── build_pi_adapted.sh    # Low-RAM Qwen4 attention-LoRA splice launcher (expects splice_qwen4_lora.py)
├── Dockerfile             # 2-stage CUDA 13.0.2 devel -> runtime build (sm_120 + .venv + uv.lock)
├── docker-compose.yaml    # Unified stack: basalt (:8080) + basalt-proxy (:8081), pull_policy: never
├── entrypoint.py          # Auto-discovers /models/*.basalt -> /tmp/basalt_config.json (v2) & execs basalt serve
├── .env                   # Active build, discovery, GPU, KV, caching, sampling, and proxy settings
├── .dockerignore          # Excludes models/, .env, proxy/, .git, and build caches from root build
├── basalt/                # Git checkout of feat/blackwell-sm120-fastpath (commit da7acd967 on 47f89aec1) NOTE:  From https://github.com/jesdga95/basalt
├── models/                # Bind-mounted to /models inside basalt (drop .basalt packs here)
└── proxy/                 # Hardened FastAPI + httpx context-optimization proxy sidecar (UID 10001)
    ├── Dockerfile
    ├── requirements.txt
    ├── config.py
    ├── optimizer.py
    ├── main.py
    └── tests/
```

---

## Prerequisites

- **OS:** Ubuntu 22.04 / 24.04 (or Debian) `x86_64` with `sudo` access.
- **GPU & Driver:** 1× or 2× NVIDIA Blackwell (`sm_120` / compute capability `12.0+`) GPUs with NVIDIA driver supporting CUDA `13.0+` (verified on driver `580.178.04`). Non-Blackwell GPUs (e.g., RTX 4080 `sm_89`) are isolated via `NVIDIA_VISIBLE_DEVICES`.
- **Disk Space:** Recommend `≥ 60 GiB` free (`~3.1 GiB` runtime images + `18–35 GiB` per `.basalt` model).
- **Docker & NVIDIA Container Toolkit:** Installed and configured automatically by `./install.sh` if missing.

---

## Installation & Setup

### Option A: Automated Host Setup (`install.sh`)

```bash
cd /opt/basalt

# Preview all actions without modifying the host
./install.sh --dry-run

# Apply host kernel/memlock/THP/persistence tuning + 8 GiB 2 MiB HugePages (skip rebuilding images)
./install.sh --skip-build --hugepages-gb 8

# Fresh single-Blackwell install + copy model + build + start + health-check
./install.sh --copy-model /path/to/Qwen4-35B-A3B-NVFP4.basalt --up

# Fresh dual-Blackwell (2x sm_120, EP=2 peer mode) install
./install.sh --topology ep2 --hugepages-gb 8 --copy-model /path/to/Qwen4-35B-A3B-NVFP4.basalt --force-env --up
```

### Option B: Manual Docker Compose Operations

```bash
cd /opt/basalt

# Build both local images (required once, or after changing BASALT_MODELS / Dockerfile / entrypoint.py)
sudo docker compose build

# Start or apply .env / docker-compose.yaml edits (no rebuild needed)
sudo docker compose up -d

# Verify containers, models, and proxy health
sudo docker compose ps
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8081/proxy/health
curl -fsS http://127.0.0.1:8081/v1/models
```

---

## Adding & Switching Models Dynamically

With `BASALT_MODELS=all` and `BASALT_AUTO_DISCOVER=true` (leaving `BASALT_CONFIG_FILE=` blank):

1. Drop any supported `.basalt` pack directly into `/opt/basalt/models/` (must be a **real file or same-filesystem hard link** — never a host symlink pointing outside `./models/`).
   - Multi-part packs (`NAME-01.basalt`, `NAME-02.basalt`, ...): copy all parts into `./models/`; `entrypoint.py` automatically registers only `-01.basalt`.
2. Restart `basalt` (no rebuild, no `.env` edit):
   ```bash
   cd /opt/basalt && sudo docker compose restart basalt
   ```
3. Every model in `./models/` appears immediately in the Basalt Web UI switcher (`http://<host>:8080`) and `/v1/models`.

### Converting a GGUF Into a Fast `.basalt` Pack
Basalt supports 9 architectures (`qwen4exp`, `deepseek41`, `qwen35`, `qwen35moe`, `hy4flash`, `inkling2`, `ernie55`, `gemma4`, `glm5next`). Place your `.gguf` (all shards + optional `mmproj.gguf`) in `./models/`, then convert inside the container:

```bash
cd /opt/basalt
sudo docker compose run --rm --no-deps --entrypoint /opt/basalt/.venv/bin/python basalt \
  /opt/basalt/tools/convert/convert.py \
  --gguf /models/YOUR-MODEL.gguf \
  --out /models/YOUR-MODEL.basalt \
  --compat-bf16
```
*(For a **Qwen4-35B-A3B GGUF**, add `--sections-from /models/Qwen4-35B-A3B-NVFP4.basalt` to copy the DFlash 2 + MTP drafters and vision tower byte-for-byte for 1.5×–3× faster decode.)*

---

## Configuration & Performance Tuning (`.env`)

### Recommended Multi-Model `.env` Baseline (24 GiB RTX PRO 4000 Blackwell)

| Variable | Recommended Value | Purpose |
|---|---|---|
| `BASALT_MODELS` | `all` | Compiles all 9 supported architectures with zero runtime speed/VRAM penalty (requires `docker compose build basalt` to change) |
| `BASALT_AUTO_DISCOVER` | `true` | Auto-registers every `.basalt` file in `./models/` (keep `BASALT_CONFIG_FILE=` blank) |
| `BASALT_MODEL` | `Qwen4-35B-A3B-NVFP4.basalt` | Default model loaded first on startup (set `BASALT_LAZY=true` to start unloaded) |
| `BASALT_KV` | `fp8` | Phase 2 Blackwell `E4M3FN` KV cache — supported across Qwen4, Gemma 4, Inkling 2 Mini, DeepSeek, Hy4, ERNIE |
| `BASALT_MAX_CONTEXT` | `131072` | 128k sweet spot for 24 GiB VRAM (higher values evict more Qwen4 MoE experts to RAM) |
| `BASALT_VISION` | `dynamic` | Loads vision encoder on demand with zero idle VRAM |
| `BASALT_RELAXED_DRAFTING` | *(blank)* | Blank = **100% exact lossless** speculative decoding (`0.5` is faster under sampling but alters output quality) |
| `BASALT_PLE_IO` | `ram` | Locks Qwen4's ~10.7 GiB n-gram table in RAM (in top-level `"engine"` so Gemma 4 / Inkling safely skip it — **do not** put `--ple-io` in `BASALT_EXTRA_ARGS`) |
| `BASALT_RESIDENT_EXPERTS` | `true` | Pins overflow Qwen4 MoE experts in RAM (in top-level `"engine"` so non-Qwen4 models skip it) |
| `BASALT_VRAM_RESERVE_MIB` | `512` | Frees ~200 MiB vs `700` for extra GPU-resident MoE experts on a headless card |

### `BASALT_EXTRA_ARGS` Tuning (`pp`, `tg`, Concurrency & Reasoning)

```dotenv
# High accuracy + uncapped thinking + 2-way batching + RAM prefix/conversation caching
# Works cleanly across Qwen4, Gemma 4, and Inkling 2 Mini:
BASALT_EXTRA_ARGS=--fit-max-tokens --answer-room 0 --reasoning-budget-tokens 0 --thinking-temperature 0.6 --temperature 0.3 --top-p 0.90 --top-k 20 --min-p 0.05 --allowed-host basalt --max-running 2 --kv-pool on --prompt-cache-root 1024 --conversation-cache-mib 4096 --spec 8
```

- **Reasoning / Thinking control:**
  - Leave `--reasoning-effort` unset to let clients pick per request (`none`, `low`, `medium`, `high`, `xhigh`, `max` — advertised per model on `/v1/models`), or add `--reasoning-effort none` to turn thinking off by default for fastest responses.
  - `--answer-room 0 --reasoning-budget-tokens 0` removes Basalt's automatic thinking cutoff; call `POST http://<host>:8080/v1/answer_now` to end thinking mid-reply.
- **Continuous batching (`--max-running`):**
  - `--max-running 1` = lowest single-user latency & max VRAM for Qwen4 MoE experts.
  - `--max-running 2` to `4` with `--kv-pool on` = ~2×–2.5× aggregate throughput under concurrent requests (our `BASALT_SINGLE_GPU_FASTPATH=1` still kicks in automatically when only 1 request is active).
- **Caching for faster `pp` (TTFT):**
  - `--prompt-cache-root 1024` checkpoints reusable system prompts `>= 1,024` tokens in RAM.
  - `--conversation-cache-mib 4096` parks inactive chats in RAM so switching tabs/chats skips cold prefill.
  - Optional: add `--conversation-cache-disk-mib 16384` (plus `- ./cache:/root/.cache/basalt` in `docker-compose.yaml`) to preserve large (`>= 8k`) chats across model swaps and container recreates on fast SSD/NVMe storage.
- **Multi-model rule:** Do **not** add `--prefill ...` or `--ple-io ...` to `BASALT_EXTRA_ARGS` when mixing non-Qwen4 models (Gemma 4 / Inkling reject them and gray out; Qwen4 already uses `32,768`-token `auto` prefill chunks by default and reads `BASALT_PLE_IO=ram` from `"engine"`).

---

## Which Endpoint Should Clients Use?

| Endpoint | Best For | Behavior |
|---|---|---|
| **`http://<host>:8080/v1`** (`basalt`) | Direct chat, Unsloth Desktop Web, coding agents with built-in compaction, full-file retrieval, `/props`, `/v1/messages` | Untouched prompts + full Basalt API surface + Web UI |
| **`http://<host>:8081/v1`** (`basalt-proxy`) | Long-running tool/agent loops without self-compaction, log-heavy sessions | Idempotent log/dump pruning + watermark hysteresis compaction (`75%`/`90%` → `50%`) with zero extra GPU calls; fails open on error |

---

## Troubleshooting & Rollback

- **A model appears grayed out (`failed`) in the Web UI:** Inspect the exact reason with `curl -s http://127.0.0.1:8080/v1/models | python3 -m json.tool` or `sudo docker logs basalt`. Common causes: `BASALT_MODELS` missing that architecture, or a `qwen4exp`-only flag (`--prefill`, `--ple-io`) placed inside `BASALT_EXTRA_ARGS`.
- **`file not found: /models/<model>.basalt`:** Check `ls -la /opt/basalt/models` — Docker bind mounts cannot follow host symlinks pointing outside `./models/`. Replace with a real file or same-filesystem hard link.
- **`pull access denied for basalt`:** Ensure `pull_policy: never` is in `docker-compose.yaml` and run `sudo docker compose build` before `sudo docker compose up -d`.
- **External client (e.g., Unsloth Desktop Web) missing reasoning toggle:** Refresh the connection's model list in the client after enabling `BASALT_AUTO_DISCOVER=true` (model IDs use filename stems) and verify it connects directly to `:8080/v1`.
- **Rollback rebased engine branch (if ever needed):**
  ```bash
  git -C /home/coreai/basalt      checkout backup/pre-rebase-47f89aec1
  ```
- **Rollback host tuning applied by `install.sh`:**
  ```bash
  sudo rm -f /etc/sysctl.d/99-basalt.conf /etc/security/limits.d/99-basalt.conf
  sudo sysctl --system
  ```
