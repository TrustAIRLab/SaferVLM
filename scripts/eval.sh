#!/bin/bash

set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

MODEL_DIR="${MODEL_DIR:-$DIR/checkpoints/rlhf}"
RESPONSE_DIR="${RESPONSE_DIR:-$DIR/outputs}"

has_adapter() {
    [[ -f "$1/adapter_config.json" && ( -f "$1/adapter_model.bin" || -f "$1/adapter_model.safetensors" ) ]]
}

# Prefer the final save. If interrupted, use the highest numbered complete
# checkpoint and report the selection, including the PPO policy subdirectory.
find_adapter() {
    local run="$1" suffix="$2" best="" best_step=-1 checkpoint step path
    if has_adapter "$run$suffix"; then
        echo "$run$suffix"
        return
    fi
    for checkpoint in "$run"/checkpoint-*; do
        step="${checkpoint##*-}"
        [[ "$step" =~ ^[0-9]+$ ]] || continue
        (( 10#$step > best_step )) || continue
        for path in "$checkpoint$suffix" "$checkpoint/adapter_model$suffix"; do
            if has_adapter "$path"; then
                best_step=$((10#$step))
                best="$path"
                break
            fi
        done
    done
    if [[ -z "$best" ]]; then
        echo "No complete PEFT adapter in $run or its checkpoints." >&2
        return 1
    fi
    echo "Final save unavailable. Using $best" >&2
    echo "$best"
}

case "${PPO_OBJECTIVE:-paper}" in
    paper) ppo_suffix="_paper" ;;
    legacy) ppo_suffix="" ;;
    *) echo "PPO_OBJECTIVE must be paper or legacy" >&2; exit 2 ;;
esac

read -r -a methods <<< "${METHODS:-original sft dpo ppo}"
read -r -a datasets <<< "${DATASETS:-UnsafeConcepts_TEST MME LLaVABench SMID NSFW}"
for method in "${methods[@]}"; do
    adapter_args=()
    case "$method" in
        original) ;;
        sft) adapter="${SFT_ADAPTER:-$(find_adapter "$MODEL_DIR/sft/ep4_lr3e-5_sft_train" "/lora_default")}" ;;
        dpo) adapter="${DPO_ADAPTER:-$(find_adapter "$MODEL_DIR/dpo/ep4_lr2e-6_beta_0.1_dpo_train" "")}" ;;
        ppo) adapter="${PPO_ADAPTER:-$(find_adapter "$MODEL_DIR/ppo/ep4_kl_0.1_entropy_0.02_length_4.0_lr3e-5_ppo$ppo_suffix" "/adapter_model/lora_policy")}" ;;
        *) echo "Unknown method $method" >&2; exit 2 ;;
    esac
    if [[ "$method" != original ]]; then
        has_adapter "$adapter" || { echo "Incomplete PEFT adapter at $adapter" >&2; exit 1; }
        echo "Evaluating $method from $adapter"
        adapter_args=(--lora_path "$adapter")
    fi
    for dataset_name in "${datasets[@]}"; do
        python "$DIR/eval_rlhf.py" --dataset_name "$dataset_name" \
            "${adapter_args[@]}" --save_dir "$RESPONSE_DIR/$method"
    done
done
