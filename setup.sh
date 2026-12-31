#!/bin/bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
export LD_LIBRARY_PATH=""

eval "$(conda shell.bash hook)"
conda create -n llava python=3.10 -y

conda activate llava

python -m pip install --upgrade pip "setuptools<81" wheel packaging
python -m pip install \
  torch==2.0.1+cu118 \
  torchvision==0.15.2+cu118 \
  --extra-index-url https://download.pytorch.org/whl/cu118

python -m pip install -e .
python -m pip install --no-build-isolation flash-attn==1.0.4
python -m pip check
