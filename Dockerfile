# syntax=docker/dockerfile:1

ARG CUDA_VERSION=13.0.2
ARG UBUNTU_VERSION=24.04
ARG BASALT_MODELS=qwen4exp
ARG BASALT_CUDA_ARCH=120
ARG BASALT_SINGLE_GPU_FASTPATH=1
ARG BASALT_BLACKWELL_EP2=0

# -----------------------------------------------------------------------------
# Stage 1: Build optimized Basalt + Python runtime venv
# -----------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG BASALT_MODELS
ARG BASALT_CUDA_ARCH
ARG BASALT_SINGLE_GPU_FASTPATH
ARG BASALT_BLACKWELL_EP2

ENV DEBIAN_FRONTEND=noninteractive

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

WORKDIR /src
COPY basalt/ /src/

# Build optimized Blackwell sm_120 Basalt binaries (skip test executables for lean prod image)
RUN cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${BASALT_CUDA_ARCH}" \
    -DBASALT_MODELS="${BASALT_MODELS}" \
    -DBASALT_SINGLE_GPU_FASTPATH="${BASALT_SINGLE_GPU_FASTPATH}" \
    -DBASALT_BLACKWELL_EP2="${BASALT_BLACKWELL_EP2}" \
    -DBUILD_TESTING=OFF \
    && cmake --build build -j"$(nproc)"

# Build self-contained Python virtual environment at /opt/basalt/.venv
# (matches Basalt serve install root and pinned dependencies from pyproject.toml)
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
# -----------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/opt/basalt/bin:/opt/basalt/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1

# FFmpeg & OpenMP runtime libs required by Basalt engine + vision input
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

COPY --from=builder /src/bin /opt/basalt/bin
COPY --from=builder /src/serve /opt/basalt/serve
COPY --from=builder /src/tools /opt/basalt/tools
COPY --from=builder /src/data /opt/basalt/data
COPY --from=builder /src/pyproject.toml /opt/basalt/pyproject.toml
COPY --from=builder /src/uv.lock /opt/basalt/uv.lock
COPY --from=builder /opt/basalt/.venv /opt/basalt/.venv

COPY entrypoint.py /usr/local/bin/entrypoint.py
RUN chmod +x /usr/local/bin/entrypoint.py \
    && mkdir -p /models /config

VOLUME ["/models"]
EXPOSE 8080

ENTRYPOINT ["python3", "/usr/local/bin/entrypoint.py"]
