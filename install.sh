#!/usr/bin/env bash
# =============================================================================
# Basalt (Blackwell sm_120) + Context-Compaction Proxy Installer
#
# Prepares an Ubuntu/Debian Linux host with NVIDIA Blackwell (sm_120) GPUs for
# the /opt/basalt production container stack:
#   1. Validates OS, disk space, NVIDIA driver, and detects sm_120 GPU indices
#      (automatically isolating non-Blackwell GPUs like RTX 4080 sm_89).
#   2. Installs/verifies Docker Engine, Docker Compose v2, and NVIDIA Container
#      Toolkit (nvidia-ctk) with GPU runtime integration.
#   3. Applies safe, reversible host tuning for MoE expert caching & CUDA IPC
#      (vm.max_map_count, THP madvise, memlock unlimited, optional static 2 MiB
#      HugePages, NVIDIA persistence mode).
#   4. Provisions /opt/basalt (models/, basalt/, proxy/, .env,
#      Dockerfile, entrypoint.py, docker-compose.yaml) without ever touching
#      /opt/basalt.
#   5. Builds basalt:latest and basalt-proxy:latest and runs
#      `basalt doctor` preflight verification.
#   6. Optionally launches the stack (--up) and verifies :8080 and :8081.
# =============================================================================

set -euo pipefail
IFS=$'\n\t'

# --- Defaults ---
INSTALL_DIR="/opt/basalt"
OWNER="${SUDO_USER:-$(id -un)}"
REPO_SRC=""
BRANCH="feat/blackwell-sm120-fastpath"
TOPOLOGY="single"          # single | ep2
KV_TYPE="fp8"              # fp8 | int8 | nvfp4 | fp16
BASALT_MODELS="qwen4exp"   # qwen4exp | all
MODEL_FILE="Qwen4-35B-A3B-NVFP4.basalt"
COPY_MODEL_SRC=""
HUGEPAGES_GB=0             # 0 = use madvise THP only (safe default for 32-64 GiB hosts)
BASALT_PORT=8080
PROXY_PORT=8081
PROXY_BIND_ADDR="0.0.0.0"

SKIP_DOCKER_INSTALL=0
SKIP_HOST_TUNING=0
SKIP_BUILD=0
START_STACK=0
FORCE_ENV=0
DRY_RUN=0

# --- Helpers ---
log()  { printf '[install] %s\n' "$*"; }
warn() { printf '[install] WARN: %s\n' "$*" >&2; }
die()  { printf '[install] ERROR: %s\n' "$*" >&2; exit 1; }

run_cmd() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
        return 0
    fi
    "$@"
}

as_root() {
    if [[ "${EUID:-$(id -u)}" -eq 0 ]]; then
        run_cmd "$@"
    else
        run_cmd sudo "$@"
    fi
}

usage() {
    cat <<'EOF'
Usage: ./install.sh [OPTIONS]

Prepares the host environment and installs the basalt (Blackwell sm_120)
+ context-compaction proxy Docker stack.

Options:
  --install-dir DIR        Target deployment directory (default: /opt/basalt)
                           NOTE: Refuses /opt/basalt to protect production.
  --owner USER             Host user to own INSTALL_DIR (default: invoking user)
  --repo PATH_OR_URL       Git repo for basalt (default: /home/<owner>/basalt
                           if present, else existing checkout, else upstream URL)
  --branch NAME            Git branch to checkout (default: feat/blackwell-sm120-fastpath)
  --topology single|ep2    single = 1x sm_120 (BASALT_SINGLE_GPU_FASTPATH=1)
                           ep2    = 2x sm_120 (BASALT_BLACKWELL_EP2=1, peer mode)
                           (default: single)
  --kv TYPE                KV cache format: fp8 | int8 | nvfp4 | fp16 (default: fp8)
  --models-list LIST       CMake BASALT_MODELS value: qwen4exp | all (default: qwen4exp)
  --model-name FILE        Default model filename inside models/
                           (default: Qwen4-35B-A3B-NVFP4.basalt)
  --copy-model PATH        Copy a .basalt/.gguf model file into INSTALL_DIR/models/
  --hugepages-gb N         Allocate N GiB of static 2 MiB HugePages via sysctl
                           (default: 0, uses THP madvise + memlock unlimited)
  --basalt-port PORT       Direct Basalt API port (default: 8080)
  --proxy-port PORT        Context-compaction proxy port (default: 8081)
  --proxy-bind ADDR        Proxy host bind address (default: 0.0.0.0)
  --skip-docker-install    Skip apt/Docker/NVIDIA Container Toolkit installation
  --skip-host-tuning       Skip sysctl/limits/THP/persistence-mode tuning
  --skip-build             Skip `docker compose build` and `basalt doctor`
  --force-env              Regenerate .env (backs up existing .env first)
  --up                     Start containers (`docker compose up -d`) & run health checks
  --dry-run                Print planned actions without changing the host
  -h, --help               Show this help and exit

Rollback of host tuning:
  sudo rm -f /etc/sysctl.d/99-basalt.conf /etc/security/limits.d/99-basalt.conf
  sudo sysctl --system
EOF
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --install-dir)         INSTALL_DIR="$2"; shift 2 ;;
            --owner)               OWNER="$2"; shift 2 ;;
            --repo)                REPO_SRC="$2"; shift 2 ;;
            --branch)              BRANCH="$2"; shift 2 ;;
            --topology)            TOPOLOGY="$2"; shift 2 ;;
            --kv)                  KV_TYPE="$2"; shift 2 ;;
            --models-list)         BASALT_MODELS="$2"; shift 2 ;;
            --model-name)          MODEL_FILE="$2"; shift 2 ;;
            --copy-model)          COPY_MODEL_SRC="$2"; shift 2 ;;
            --hugepages-gb)        HUGEPAGES_GB="$2"; shift 2 ;;
            --basalt-port)         BASALT_PORT="$2"; shift 2 ;;
            --proxy-port)          PROXY_PORT="$2"; shift 2 ;;
            --proxy-bind)          PROXY_BIND_ADDR="$2"; shift 2 ;;
            --skip-docker-install) SKIP_DOCKER_INSTALL=1; shift ;;
            --skip-host-tuning)    SKIP_HOST_TUNING=1; shift ;;
            --skip-build)          SKIP_BUILD=1; shift ;;
            --force-env)           FORCE_ENV=1; shift ;;
            --up)                  START_STACK=1; shift ;;
            --dry-run)             DRY_RUN=1; shift ;;
            -h|--help)             usage; exit 0 ;;
            *)                     die "Unknown argument: $1 (use --help)" ;;
        esac
    done

    # Normalize trailing slash and enforce /opt/basalt guardrail
    INSTALL_DIR="${INSTALL_DIR%/}"
    [[ -n "$INSTALL_DIR" ]] || die "--install-dir cannot be empty"
    if [[ "$INSTALL_DIR" == "/opt/basalt" || "$INSTALL_DIR" == /opt/basalt/* ]]; then
        die "Refusing to install into /opt/basalt (production deployment is protected)."
    fi

    case "$TOPOLOGY" in
        single|ep2) ;;
        *) die "--topology must be 'single' or 'ep2', got '$TOPOLOGY'" ;;
    esac

    case "$KV_TYPE" in
        fp8|int8|nvfp4|fp16) ;;
        *) die "--kv must be one of fp8|int8|nvfp4|fp16, got '$KV_TYPE'" ;;
    esac

    [[ "$HUGEPAGES_GB" =~ ^[0-9]+$ ]] || die "--hugepages-gb must be a non-negative integer"
    [[ "$BASALT_PORT" =~ ^[0-9]+$ ]]  || die "--basalt-port must be an integer"
    [[ "$PROXY_PORT" =~ ^[0-9]+$ ]]   || die "--proxy-port must be an integer"
}

# --- Stage 1: OS, Privilege & Disk Preflight ---
preflight_checks() {
    log "Stage 1/7: Running host preflight checks..."
    [[ "$(uname -s)" == "Linux" ]] || die "This installer requires Linux (detected $(uname -s))."
    [[ "$(uname -m)" == "x86_64" ]] || warn "Expected x86_64 host; detected $(uname -m)."

    if [[ ! -f /etc/os-release ]]; then
        die "Cannot detect Linux distribution (/etc/os-release missing)."
    fi
    # shellcheck disable=SC1091
    source /etc/os-release
    log "Detected OS: ${PRETTY_NAME:-unknown}"

    if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
        command -v sudo >/dev/null 2>&1 || die "sudo is required when not running as root."
        if [[ "$DRY_RUN" -eq 0 ]]; then
            sudo -v || die "Failed to acquire sudo credentials."
        fi
    fi

    if ! id "$OWNER" >/dev/null 2>&1; then
        die "Owner user '$OWNER' does not exist on this host."
    fi

    local parent_dir
    parent_dir="$(dirname "$INSTALL_DIR")"
    [[ -d "$parent_dir" ]] || parent_dir="/"
    local avail_gb
    avail_gb="$(df -BG --output=avail "$parent_dir" | tail -n 1 | tr -dc '0-9')"
    log "Available disk space on $parent_dir: ${avail_gb} GiB"
    if [[ -n "$avail_gb" && "$avail_gb" -lt 60 ]]; then
        warn "Less than 60 GiB free on $parent_dir; building CUDA images + storing a 35 GB model may run out of space."
    fi
}

# --- Stage 2: NVIDIA Driver & Blackwell (sm_120) GPU Discovery ---
BLACKWELL_GPUS=()
OTHER_GPUS=()
SELECTED_GPU_CSV="0"
BASALT_GPU_ARG="0"
BASALT_GPU_MODE_ARG=""
FASTPATH_FLAG=1
EP2_FLAG=0

detect_gpus() {
    log "Stage 2/7: Detecting NVIDIA GPUs and isolating Blackwell (sm_120)..."
    command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found. Install NVIDIA Linux driver >= 570 (CUDA 13.0+ capable) first."

    local driver_ver
    driver_ver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
    log "NVIDIA driver version: ${driver_ver}"

    while IFS=',' read -r idx name cc mem; do
        idx="$(echo "$idx" | xargs)"
        name="$(echo "$name" | xargs)"
        cc="$(echo "$cc" | xargs)"
        mem="$(echo "$mem" | xargs)"
        log "  GPU ${idx}: ${name} (compute_cap=${cc}, memory=${mem})"
        if [[ "$cc" == 12.* ]]; then
            BLACKWELL_GPUS+=("$idx")
        else
            OTHER_GPUS+=("${idx}:${name}(sm_${cc/./})")
        fi
    done < <(nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv,noheader)

    if [[ "${#BLACKWELL_GPUS[@]}" -eq 0 ]]; then
        die "No NVIDIA Blackwell (sm_120 / compute_cap 12.x) GPUs detected."
    fi
    if [[ "${#OTHER_GPUS[@]}" -gt 0 ]]; then
        log "Non-Blackwell GPUs will be isolated via NVIDIA_VISIBLE_DEVICES: ${OTHER_GPUS[*]}"
    fi

    if [[ "$TOPOLOGY" == "ep2" ]]; then
        if [[ "${#BLACKWELL_GPUS[@]}" -lt 2 ]]; then
            die "--topology ep2 requires at least 2 Blackwell (12.x) GPUs, found ${#BLACKWELL_GPUS[@]}."
        fi
        SELECTED_GPU_CSV="${BLACKWELL_GPUS[0]},${BLACKWELL_GPUS[1]}"
        BASALT_GPU_ARG="0,1"
        BASALT_GPU_MODE_ARG="peer"
        FASTPATH_FLAG=0
        EP2_FLAG=1
    else
        SELECTED_GPU_CSV="${BLACKWELL_GPUS[0]}"
        BASALT_GPU_ARG="0"
        BASALT_GPU_MODE_ARG=""
        FASTPATH_FLAG=1
        EP2_FLAG=0
    fi
    log "Selected topology=${TOPOLOGY}: NVIDIA_VISIBLE_DEVICES=${SELECTED_GPU_CSV} (container BASALT_GPU=${BASALT_GPU_ARG})"
}

# --- Stage 3: Base Packages, Docker Engine & NVIDIA Container Toolkit ---
install_docker_and_nvidia_ctk() {
    if [[ "$SKIP_DOCKER_INSTALL" -eq 1 ]]; then
        log "Stage 3/7: Skipping Docker/NVIDIA Container Toolkit install (--skip-docker-install)."
        command -v docker >/dev/null 2>&1 || die "docker not found and --skip-docker-install was set."
        return 0
    fi

    log "Stage 3/7: Ensuring base tools, Docker Engine, Compose v2, and NVIDIA Container Toolkit..."
    command -v apt-get >/dev/null 2>&1 || die "Automatic package installation requires apt-get (Ubuntu/Debian). Use --skip-docker-install on other distros."

    local need_pkgs=()
    for bin_pkg in git:git curl:curl python3:python3 gpg:gnupg; do
        local b="${bin_pkg%%:*}" p="${bin_pkg##*:}"
        command -v "$b" >/dev/null 2>&1 || need_pkgs+=("$p")
    done
    if [[ "${#need_pkgs[@]}" -gt 0 ]]; then
        log "Installing missing base packages: ${need_pkgs[*]}"
        as_root env DEBIAN_FRONTEND=noninteractive apt-get update -qq
        as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates "${need_pkgs[@]}"
    fi

    # Install Docker Engine + Compose v2 if missing
    if ! command -v docker >/dev/null 2>&1 || ! docker compose version >/dev/null 2>&1; then
        log "Installing Docker Engine + Docker Compose v2 plugin..."
        # shellcheck disable=SC1091
        source /etc/os-release
        local distro_id="${ID:-ubuntu}"
        local codename="${VERSION_CODENAME:-noble}"
        as_root install -m 0755 -d /etc/apt/keyrings
        if [[ "$DRY_RUN" -eq 1 ]]; then
            log "[dry-run] Would configure Docker apt repo (${distro_id}/${codename}) and install docker-ce docker-compose-plugin"
        else
            curl -fsSL "https://download.docker.com/linux/${distro_id}/gpg" | as_root gpg --dearmor --yes -o /etc/apt/keyrings/docker.gpg
            as_root chmod a+r /etc/apt/keyrings/docker.gpg
            printf 'deb [arch=%s signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/%s %s stable\n' \
                "$(dpkg --print-architecture)" "$distro_id" "$codename" \
                | as_root tee /etc/apt/sources.list.d/docker.list >/dev/null
            as_root env DEBIAN_FRONTEND=noninteractive apt-get update -qq
            as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
                docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
            as_root systemctl enable --now docker
        fi
    else
        log "Docker & Compose already installed: $(docker --version) | $(docker compose version)"
    fi

    # Ensure owner is in docker group
    if getent group docker >/dev/null 2>&1 && ! id -nG "$OWNER" | tr ' ' '\n' | grep -qx docker; then
        log "Adding user '$OWNER' to 'docker' group (takes effect on next login)..."
        as_root usermod -aG docker "$OWNER"
    fi

    # Install & configure NVIDIA Container Toolkit if missing
    local restart_docker=0
    if ! command -v nvidia-ctk >/dev/null 2>&1; then
        log "Installing NVIDIA Container Toolkit..."
        if [[ "$DRY_RUN" -eq 1 ]]; then
            log "[dry-run] Would configure NVIDIA libnvidia-container apt repo and install nvidia-container-toolkit"
        else
            as_root install -m 0755 -d /usr/share/keyrings
            curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
                | as_root gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
            curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
                | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
                | as_root tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
            as_root env DEBIAN_FRONTEND=noninteractive apt-get update -qq
            as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends nvidia-container-toolkit
            restart_docker=1
        fi
    else
        log "NVIDIA Container Toolkit already installed: $(nvidia-ctk --version | head -n 1)"
    fi

    # Ensure Docker daemon has the nvidia runtime registered
    if [[ ! -f /etc/docker/daemon.json ]] || ! grep -q '"nvidia"' /etc/docker/daemon.json; then
        log "Registering NVIDIA runtime with Docker daemon..."
        as_root nvidia-ctk runtime configure --runtime=docker
        restart_docker=1
    fi

    if [[ "$restart_docker" -eq 1 ]]; then
        log "Restarting Docker daemon to activate NVIDIA Container Toolkit..."
        as_root systemctl restart docker
    fi
}

# --- Stage 4: Host Kernel & GPU Tuning ---
configure_host_tuning() {
    if [[ "$SKIP_HOST_TUNING" -eq 1 ]]; then
        log "Stage 4/7: Skipping host tuning (--skip-host-tuning)."
        return 0
    fi

    log "Stage 4/7: Applying reversible host kernel, memlock, THP, and GPU persistence tuning..."

    local sysctl_file="/etc/sysctl.d/99-basalt.conf"
    local limits_file="/etc/security/limits.d/99-basalt.conf"
    local nr_hugepages=0
    if [[ "$HUGEPAGES_GB" -gt 0 ]]; then
        # 512 x 2 MiB pages per GiB
        nr_hugepages=$((HUGEPAGES_GB * 512))
    fi

    local sysctl_content
    sysctl_content="# Managed by basalt install.sh
# Undo: sudo rm -f ${sysctl_file} && sudo sysctl --system
vm.max_map_count = 1048576
"
    if [[ "$nr_hugepages" -gt 0 ]]; then
        sysctl_content="${sysctl_content}vm.nr_hugepages = ${nr_hugepages}
"
    fi

    local limits_content="# Managed by basalt install.sh
# Undo: sudo rm -f ${limits_file}
* soft memlock unlimited
* hard memlock unlimited
* soft nofile 1048576
* hard nofile 1048576
"

    if [[ "$DRY_RUN" -eq 1 ]]; then
        log "[dry-run] Would write ${sysctl_file} (vm.max_map_count=1048576, nr_hugepages=${nr_hugepages})"
        log "[dry-run] Would write ${limits_file} (memlock unlimited, nofile 1048576)"
        log "[dry-run] Would set Transparent HugePages to madvise and enable nvidia-smi -pm 1"
        return 0
    fi

    printf '%s' "$sysctl_content" | as_root tee "$sysctl_file" >/dev/null
    as_root sysctl -p "$sysctl_file" >/dev/null

    printf '%s' "$limits_content" | as_root tee "$limits_file" >/dev/null

    if [[ -w /sys/kernel/mm/transparent_hugepage/enabled ]] || [[ -f /sys/kernel/mm/transparent_hugepage/enabled ]]; then
        echo madvise | as_root tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null || warn "Could not set THP to madvise"
    fi

    # Enable NVIDIA persistence mode so driver context stays warm across container restarts
    as_root nvidia-smi -pm 1 >/dev/null 2>&1 || warn "Could not enable NVIDIA persistence mode (nvidia-smi -pm 1)"
    log "Host tuning applied (vm.max_map_count=1048576, THP=madvise, memlock=unlimited, nvidia-pm=1)."
}

# --- Stage 5: Provision /opt/basalt Layout & Configs ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

provision_workspace() {
    log "Stage 5/7: Provisioning ${INSTALL_DIR}..."
    as_root mkdir -p "${INSTALL_DIR}/models" "${INSTALL_DIR}/proxy/tests"
    as_root chown -R "$OWNER" "${INSTALL_DIR}"

    # Determine git repo source
    if [[ -z "$REPO_SRC" ]]; then
        if [[ -d "${INSTALL_DIR}/basalt/.git" ]]; then
            REPO_SRC="${INSTALL_DIR}/basalt"
        elif [[ -d "/home/${OWNER}/basalt/.git" ]]; then
            REPO_SRC="/home/${OWNER}/basalt"
        else
            REPO_SRC="https://github.com/jesdga95/basalt.git"
        fi
    fi

    if [[ ! -d "${INSTALL_DIR}/basalt/.git" ]]; then
        log "Cloning basalt (${BRANCH}) from ${REPO_SRC}..."
        run_cmd git clone --branch "$BRANCH" "$REPO_SRC" "${INSTALL_DIR}/basalt"
    elif [[ "$REPO_SRC" != "${INSTALL_DIR}/basalt" ]]; then
        log "Updating existing checkout at ${INSTALL_DIR}/basalt from origin (${BRANCH})..."
        run_cmd git -C "${INSTALL_DIR}/basalt" fetch origin
        run_cmd git -C "${INSTALL_DIR}/basalt" checkout "$BRANCH"
        run_cmd git -C "${INSTALL_DIR}/basalt" pull --ff-only origin "$BRANCH" || warn "Non-FF pull skipped; leaving existing checkout intact."
    else
        log "Using existing git checkout at ${INSTALL_DIR}/basalt ($(git -C "${INSTALL_DIR}/basalt" rev-parse --short HEAD 2>/dev/null || echo unknown))."
    fi

    # Copy deployment files if running install.sh from another directory into a fresh INSTALL_DIR
    if [[ "$SCRIPT_DIR" != "$INSTALL_DIR" ]]; then
        for f in Dockerfile entrypoint.py docker-compose.yaml .dockerignore; do
            if [[ -f "${SCRIPT_DIR}/${f}" && ! -f "${INSTALL_DIR}/${f}" ]]; then
                log "Copying ${f} -> ${INSTALL_DIR}/${f}"
                run_cmd cp "${SCRIPT_DIR}/${f}" "${INSTALL_DIR}/${f}"
            fi
        done
        if [[ -d "${SCRIPT_DIR}/proxy" && ! -f "${INSTALL_DIR}/proxy/main.py" ]]; then
            log "Copying proxy/ -> ${INSTALL_DIR}/proxy/"
            run_cmd cp -r "${SCRIPT_DIR}/proxy/." "${INSTALL_DIR}/proxy/"
        fi
    fi

    # Verify required deployment assets exist
    for req in Dockerfile entrypoint.py docker-compose.yaml proxy/Dockerfile proxy/main.py proxy/optimizer.py proxy/config.py proxy/requirements.txt; do
        if [[ ! -f "${INSTALL_DIR}/${req}" ]]; then
            die "Required deployment file missing: ${INSTALL_DIR}/${req}"
        fi
    done

    # Generate .env if absent or --force-env was requested
    local env_file="${INSTALL_DIR}/.env"
    if [[ -f "$env_file" && "$FORCE_ENV" -eq 0 ]]; then
        log "Preserving existing ${env_file} (pass --force-env to regenerate with backup)."
    else
        if [[ -f "$env_file" ]]; then
            local backup="${env_file}.bak.$(date +%Y%m%d_%H%M%S)"
            log "Backing up existing ${env_file} -> ${backup}"
            run_cmd cp -a "$env_file" "$backup"
        fi
        log "Writing ${env_file} (topology=${TOPOLOGY}, kv=${KV_TYPE}, GPUs=${SELECTED_GPU_CSV})..."
        if [[ "$DRY_RUN" -eq 0 ]]; then
            cat > "$env_file" <<EOF
# --- Build Specialization (Blackwell sm_120) ---
CUDA_VERSION=13.0.2
BASALT_MODELS=${BASALT_MODELS}
BASALT_CUDA_ARCH=120
BASALT_SINGLE_GPU_FASTPATH=${FASTPATH_FLAG}
BASALT_BLACKWELL_EP2=${EP2_FLAG}

# --- Model & Config ---
BASALT_MODEL=${MODEL_FILE}
BASALT_CONFIG_FILE=

# --- GPU Visibility & Topology (Blackwell sm_120 isolated) ---
NVIDIA_VISIBLE_DEVICES=${SELECTED_GPU_CSV}
BASALT_GPU=${BASALT_GPU_ARG}
BASALT_GPU_MODE=${BASALT_GPU_MODE_ARG}

# --- Inference & Context Tuning (Phase 2 Blackwell FP8 E4M3FN KV) ---
BASALT_KV=${KV_TYPE}
BASALT_MAX_CONTEXT=131072
BASALT_VISION=dynamic
BASALT_RELAXED_DRAFTING=0.5

# --- Memory & CPU Pool Tuning ---
BASALT_RESIDENT_EXPERTS=true
BASALT_VRAM_RESERVE_MIB=700
BASALT_RAM_RESERVE_MIB=
BASALT_RESIDENT_BUDGET_GIB=
BASALT_POOL_WORKERS=
BASALT_POOL_AFFINITY=

# --- Server & Auth ---
BASALT_HOST=0.0.0.0
BASALT_PORT=${BASALT_PORT}
BASALT_API_KEY=

# Pass engine flags
BASALT_EXTRA_ARGS=--ple-io ram --fit-max-tokens --temperature 0.7 --top-p 0.80 --top-k 20

# --- Context-Optimization Proxy Sidecar (port ${PROXY_PORT} -> basalt:${BASALT_PORT}) ---
PROXY_BIND_ADDR=${PROXY_BIND_ADDR}
PROXY_HOST=0.0.0.0
PROXY_PORT=${PROXY_PORT}
PROXY_LOG_LEVEL=INFO
PROXY_AUTO_DETECT_CONTEXT=true
PROXY_TOKENIZER_PATH=
PROXY_ENABLE_PRUNING=true
PROXY_KEEP_RECENT_TURNS=4
PROXY_SOFT_TRIGGER_RATIO=0.75
PROXY_HARD_TRIGGER_RATIO=0.90
PROXY_TARGET_RATIO=0.50
PROXY_COMPACTION_MODE=hybrid
PROXY_REQUEST_TIMEOUT=300
EOF
        fi
    fi

    # Optional model copy into INSTALL_DIR/models/
    if [[ -n "$COPY_MODEL_SRC" ]]; then
        [[ -f "$COPY_MODEL_SRC" ]] || die "--copy-model file not found: $COPY_MODEL_SRC"
        local dest_model="${INSTALL_DIR}/models/$(basename "$COPY_MODEL_SRC")"
        log "Copying model ${COPY_MODEL_SRC} -> ${dest_model}..."
        run_cmd cp --reflink=auto "$COPY_MODEL_SRC" "$dest_model"
    fi

    # Guard against broken host symlinks inside models/ (Docker bind mounts cannot follow external symlinks)
    local configured_model
    configured_model="$(grep -E '^BASALT_MODEL=' "$env_file" 2>/dev/null | head -n 1 | cut -d= -f2- || echo "$MODEL_FILE")"
    local model_host_path="${INSTALL_DIR}/models/${configured_model}"
    if [[ -L "$model_host_path" ]]; then
        warn "${model_host_path} is a symlink; Docker bind mounts cannot follow symlinks outside ${INSTALL_DIR}/models/. Replace it with a real file or same-filesystem hard link."
    elif [[ ! -f "$model_host_path" ]]; then
        warn "Model file not found at ${model_host_path}. Copy your .basalt or .gguf file into ${INSTALL_DIR}/models/ before starting."
    else
        log "Verified model present: ${model_host_path}"
    fi

    # Validate Python syntax & Compose config
    run_cmd python3 -m py_compile "${INSTALL_DIR}/entrypoint.py" "${INSTALL_DIR}/proxy/main.py" "${INSTALL_DIR}/proxy/optimizer.py" "${INSTALL_DIR}/proxy/config.py"
    as_root docker compose -f "${INSTALL_DIR}/docker-compose.yaml" config >/dev/null
    as_root chown -R "$OWNER" "${INSTALL_DIR}"
}

# --- Stage 6: Build Images & Run Preflight Doctor ---
build_and_preflight() {
    if [[ "$SKIP_BUILD" -eq 1 ]]; then
        log "Stage 6/7: Skipping Docker build and preflight (--skip-build)."
        return 0
    fi

    log "Stage 6/7: Building basalt:latest and basalt-proxy:latest..."
    as_root docker compose -f "${INSTALL_DIR}/docker-compose.yaml" build

    if [[ "$DRY_RUN" -eq 1 ]]; then
        log "[dry-run] Would run 'basalt doctor' preflight inside basalt:latest"
        return 0
    fi

    local env_file="${INSTALL_DIR}/.env"
    local configured_model
    configured_model="$(grep -E '^BASALT_MODEL=' "$env_file" | head -n 1 | cut -d= -f2-)"
    if [[ -f "${INSTALL_DIR}/models/${configured_model}" && ! -L "${INSTALL_DIR}/models/${configured_model}" ]]; then
        log "Running basalt doctor inside basalt:latest..."
        as_root docker compose -f "${INSTALL_DIR}/docker-compose.yaml" run --rm --no-deps -T --entrypoint bash basalt -s <<'INNER'
set -e
python3 -c 'import importlib.util; s=importlib.util.spec_from_file_location("ep","/usr/local/bin/entrypoint.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); m.build_config()'
/opt/basalt/bin/basalt doctor --config /tmp/basalt_config.json --host "${BASALT_HOST:-0.0.0.0}" --port "${BASALT_PORT:-8080}"
INNER
    else
        warn "Skipping basalt doctor model check because ${INSTALL_DIR}/models/${configured_model} is not yet a regular file."
    fi
}

# --- Stage 7: Optional Launch & Live Verification ---
start_and_verify() {
    if [[ "$START_STACK" -eq 0 ]]; then
        log "Stage 7/7: Installation complete (containers not started; pass --up or run 'docker compose up -d')."
        return 0
    fi

    log "Stage 7/7: Starting basalt + basalt-proxy..."
    as_root docker compose -f "${INSTALL_DIR}/docker-compose.yaml" up -d

    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi

    log "Waiting for proxy health at http://127.0.0.1:${PROXY_PORT}/proxy/health..."
    local ok=0
    for _ in $(seq 1 30); do
        if curl -fsS "http://127.0.0.1:${PROXY_PORT}/proxy/health" >/dev/null 2>&1; then
            ok=1
            break
        fi
        sleep 2
    done
    [[ "$ok" -eq 1 ]] || die "Proxy health check did not pass within 60s. Inspect: sudo docker compose -f ${INSTALL_DIR}/docker-compose.yaml logs"

    log "Proxy healthy. Checking /v1/models via proxy..."
    for _ in $(seq 1 30); do
        if curl -fsS "http://127.0.0.1:${PROXY_PORT}/v1/models" >/dev/null 2>&1; then
            log "End-to-end /v1/models check via :${PROXY_PORT} PASSED."
            return 0
        fi
        sleep 2
    done
    warn "basalt is still loading weights; monitor with: sudo docker compose -f ${INSTALL_DIR}/docker-compose.yaml logs -f"
}

print_summary() {
    cat <<EOF

===============================================================================
Basalt environment is ready at: ${INSTALL_DIR}
===============================================================================
  Direct Basalt API : http://0.0.0.0:${BASALT_PORT}   (no compaction, raw 131k)
  Proxy Sidecar API : http://${PROXY_BIND_ADDR}:${PROXY_PORT}   (pruning + watermark compaction)
  Models Directory  : ${INSTALL_DIR}/models  -> mounted at /models

Common commands:
  cd ${INSTALL_DIR}
  sudo docker compose up -d
  sudo docker compose ps
  sudo docker compose logs -f basalt basalt-proxy
  curl -s http://127.0.0.1:${PROXY_PORT}/proxy/health
  curl -s http://127.0.0.1:${PROXY_PORT}/v1/models
===============================================================================
EOF
}

main() {
    parse_args "$@"
    preflight_checks
    detect_gpus
    install_docker_and_nvidia_ctk
    configure_host_tuning
    provision_workspace
    build_and_preflight
    start_and_verify
    print_summary
}

main "$@"
