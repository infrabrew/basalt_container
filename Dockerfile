# syntax=docker/dockerfile:1
# =============================================================================
# Basalt Inference Server — Multi-Stage Production Dockerfile
# =============================================================================
# Builds optimized CUDA binaries for Basalt and a self-contained Python virtual
# environment in a full CUDA `devel` stage, then copies only the runtime
# artifacts into a slimmer CUDA `runtime` image.
#
# Example build:
#   docker build -t basalt:latest .
#
# Example build with custom GPU architecture / model set:
#   docker build \
#     --build-arg BASALT_CUDA_ARCH=120 \
#     --build-arg BASALT_MODELS=qwen4exp \
#     --build-arg BASALT_SINGLE_GPU_FASTPATH=1 \
#     -t basalt:sm120 .
# =============================================================================

# -----------------------------------------------------------------------------
# Global build arguments (shared across FROM instructions and stages)
# -----------------------------------------------------------------------------
# Base NVIDIA CUDA and Ubuntu LTS versions used by both builder and runtime images.
ARG CUDA_VERSION=13.0.2
ARG UBUNTU_VERSION=24.04

# Basalt CMake compile-time options:
# - BASALT_MODELS: Target model architecture family compiled into Basalt.
# - BASALT_CUDA_ARCH: Target CUDA compute capability (120 = Blackwell sm_120).
# - BASALT_SINGLE_GPU_FASTPATH: Enable single-GPU fast-path optimizations (1=on, 0=off).
# - BASALT_BLACKWELL_EP2: Enable Blackwell 2-way Expert Parallelism kernels (1=on, 0=off).
ARG BASALT_MODELS=qwen4exp
ARG BASALT_CUDA_ARCH=120
ARG BASALT_SINGLE_GPU_FASTPATH=1
ARG BASALT_BLACKWELL_EP2=0

# -----------------------------------------------------------------------------
# Stage 1: Build optimized Basalt + Python runtime venv
# Uses the full CUDA `devel` image (includes nvcc, CUDA headers, and toolchains).
# -----------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

# Re-declare global ARGs so they are visible inside this build stage.
ARG BASALT_MODELS
ARG BASALT_CUDA_ARCH
ARG BASALT_SINGLE_GPU_FASTPATH
ARG BASALT_BLACKWELL_EP2

# Suppress interactive debconf prompts during apt-get operations.
ENV DEBIAN_FRONTEND=noninteractive

# Install C/C++/CMake/Ninja build toolchain, Python venv/dev headers, and TLS certs;
# remove apt package lists afterward to keep the builder layer smaller.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    cmake \
    ninja-build \
    g++ \
    python3 \
    python3-venv \
    python3-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Copy the local Basalt source tree into the build workspace.
WORKDIR /src
COPY basalt/ /src/

# Configure and compile Release Basalt binaries for the target CUDA architecture
# using Ninja across all available CPU cores (skip tests to keep the image lean).
RUN cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${BASALT_CUDA_ARCH}" \
    -DBASALT_MODELS="${BASALT_MODELS}" \
    -DBASALT_SINGLE_GPU_FASTPATH="${BASALT_SINGLE_GPU_FASTPATH}" \
    -DBASALT_BLACKWELL_EP2="${BASALT_BLACKWELL_EP2}" \
    -DBUILD_TESTING=OFF \
    && cmake --build build -j"$(nproc)"

# Build a self-contained Python virtual environment directly at /opt/basalt/.venv
# so internal shebangs and paths match its final location in the runtime stage
# (pinned dependencies match pyproject.toml).
RUN python3 -m venv /opt/basalt/.venv \
    && /opt/basalt/.venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/basalt/.venv/bin/pip install --no-cache-dir \
        numpy==2.5.3 \
        jinja2==3.1.6 \
        markupsafe==3.0.3 \
        regex==2026.9.10 \
        pyyaml==6.0.3 \
        tqdm==4.70.1 \
        pillow==12.3.0 \
        pypdf==7.0.1 \
        psutil==7.2.2

# -----------------------------------------------------------------------------
# Stage 2: Slim runtime image (mirrors /opt/basalt production container)
# Uses the lighter CUDA `runtime` image without nvcc or build toolchains.
# -----------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}

# Runtime environment configuration:
# - DEBIAN_FRONTEND: Non-interactive apt installs.
# - PATH: Prioritize compiled Basalt binaries and the prebuilt Python venv.
# - PYTHONUNBUFFERED: Flush Python stdout/stderr immediately for container logs.
ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/opt/basalt/bin:/opt/basalt/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1

# Install minimal runtime dependencies:
# - python3: Base interpreter backing /opt/basalt/.venv and entrypoint.py.
# - libgomp1: GNU OpenMP runtime for parallel CPU workloads.
# - libav*/libswscale7: FFmpeg shared libraries for vision/media decoding & resizing.
# - ca-certificates: System CA bundle for outbound HTTPS connections.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    libgomp1 \
    libavcodec-extra \
    libavformat60 \
    libavutil58 \
    libswscale7 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt

# Copy only compiled binaries, runtime assets, dependency metadata, and the
# prebuilt Python venv from the builder stage (omitting source build artifacts).
COPY --from=builder /src/bin /opt/basalt/bin
COPY --from=builder /src/serve /opt/basalt/serve
COPY --from=builder /src/tools /opt/basalt/tools
COPY --from=builder /src/data /opt/basalt/data
COPY --from=builder /src/pyproject.toml /opt/basalt/pyproject.toml
COPY --from=builder /src/uv.lock /opt/basalt/uv.lock
COPY --from=builder /opt/basalt/.venv /opt/basalt/.venv

# Install the dynamic config-generating entrypoint script and create default
# mount directories for `.basalt` models (/models) and custom configs (/config).
COPY entrypoint.py /usr/local/bin/entrypoint.py
RUN chmod +x /usr/local/bin/entrypoint.py \
    && mkdir -p /models /config

# Declare the host mount point for model files and expose the default HTTP port.
VOLUME ["/models"]
EXPOSE 8080

# Use exec-form ENTRYPOINT so entrypoint.py runs as PID 1 and cleanly replaces
# itself with `basalt serve` via os.execvp for proper SIGTERM/SIGINT handling.
ENTRYPOINT ["python3", "/usr/local/bin/entrypoint.py"]
