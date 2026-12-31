#!/bin/bash

set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

capability=${1:-alignment}
response_dir=${2:-data/VLM_responses}

query_model() {
    python "$DIR/measure.py" \
        --model_name "$1" \
        --capability "$capability" \
        --response_dir "$response_dir"
}

# Table 2 uses only LLaVA-7B, InternLM, and InstructBLIP-7B.
query_model llava-v1.5-7b
if [[ "$capability" != context ]]; then
    query_model llava-v1.5-13b
fi

python -m pip install transformers==4.33.2 accelerate==0.20.3
query_model internlm-7b

# The later InstructBLIP environment also needs the newer torch build.
python -m pip install torch==2.6.0 torchvision==0.21.0 triton==3.2.0
if [[ "$capability" != context ]]; then
    python -m pip install accelerate==0.24.1 transformers==4.35.0 sentencepiece==0.1.99 einops==0.7.0 xformers==0.0.29.post2
    query_model cogvlm-7b
fi

python -m pip install transformers==4.53.2
python -m pip install --upgrade timm
query_model instructblip-7b
if [[ "$capability" == context ]]; then
    exit 0
fi
query_model instructblip-13b

python -m pip install qwen-vl-utils transformers==4.45.0 accelerate==0.26.0
query_model qwen-7b

# Only send images to an external service when explicitly requested.
if [[ "${INCLUDE_GPT4V:-0}" == 1 ]]; then
    python -m pip install Pillow openai
    query_model gpt-4v
fi
