# HF Space Docker image — JoyAI fork is cloned at runtime (GPU) into /data.
# Do not run CUDA build steps here; build stage has no GPU.
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    tmux \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV WS=/data
RUN mkdir -p /data && chmod 1777 /data

# HF Spaces run the container as UID 1000.
RUN useradd -m -u 1000 user
ENV HOME=/home/user

WORKDIR /app
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod 755 /app/entrypoint.sh
USER user

EXPOSE 7860
CMD ["/app/entrypoint.sh"]
