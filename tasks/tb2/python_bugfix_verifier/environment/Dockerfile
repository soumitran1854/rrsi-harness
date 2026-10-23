FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash coreutils findutils grep sed gawk tmux python3 python3-pip \
    sqlite3 jq curl git ca-certificates procps psmisc \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY workspace_seed/ /workspace/
