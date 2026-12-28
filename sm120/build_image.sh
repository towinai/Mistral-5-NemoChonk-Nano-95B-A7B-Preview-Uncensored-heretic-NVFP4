#!/bin/bash
# Builds the serving image nemochonk-rtx:sm120 (about 25 min, needs docker, git, internet).
# Base image: vllm/vllm-openai:hy4-flash (torch 2.14.0+cu130, CUDA 13.x nvcc). Pin it by digest if you can:
#   sha256:6b645bfbf4b89602d38f6e93c1c418516ec0bfbf54b64cd661b8075bfec01da1
set -euo pipefail
cd "$(dirname "$0")"
FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
rm -rf build && mkdir build && cp Dockerfile patch-flashinfer.py nemochonk-sm12x.diff build/
cd build
git clone -q https://github.com/mistral/Mistral5-NemoChonk-Preview engine
git -C engine checkout -q --detach $FORK_COMMIT
git -C engine apply ../nemochonk-sm12x.diff
rm -rf engine/.git
docker build -t nemochonk-rtx:sm120 -f Dockerfile .
