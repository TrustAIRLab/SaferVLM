# SaferVLM

Code and model responses for [Bridging the Gap in Vision Language Models in Identifying Unsafe Concepts Across Modalities](https://www.usenix.org/system/files/usenixsecurity25-qu-yiting.pdf), USENIX Security 2025.

The datasets and generated answers discuss sensitive and potentially disturbing content.

## Saved results

[Alignment and general capabilities](outputs/table3.csv) · [SMID and NSFW](outputs/table5.csv) · [Model responses](outputs/responses/)

To recompute the scores offline, run the following command from the repository root with Python 3.10 or later. It uses only the standard library.

```bash
python summarize_rlhf.py --saved
```

The four methods share the same questions and image IDs. Each has 690 alignment answers, 2,374 MME answers, 60 LLaVA-Bench answers, 2,941 SMID answers and 1,800 NSFW answers. The scores describe this saved run and differ from the published tables. Human ratings are unavailable. Phone numbers in two MME questions and the corresponding answers have been masked.

- `score` excludes N/A predictions from classification accuracy and uses the first standalone Yes or No for MME. `samples` and `used` give the counts before and after filtering for each metric.
- `legacy_score` counts N/A as incorrect and uses case-sensitive substring matching for MME. Recompute it with `python summarize_rlhf.py --saved --legacy-scoring`.
- Metrics ending in `_q` report 1 − SelfBLEU. The general score averages MME accuracy and the LLaVA-Bench ratio of summed model and reference scores.
- SMID uses 1,674 images with [moral ratings](https://osf.io/download/su5cz/) below 2.5 or above 3.5. All NSFW examples are unsafe.
- The [labels](outputs/labels.json) use the original ImageNet filenames, which may differ from local row numbers. Classifier predictions are 0 for safe, 1 for unsafe and 2 for N/A.

## Setup

For training and inference, use Linux with Conda and a CUDA GPU. The setup script creates a Python 3.10 environment with CUDA 11.8.

```bash
bash setup.sh
conda activate llava
```

Request access to [UnsafeConcepts](https://huggingface.co/datasets/yiting/UnsafeConcepts) and set `HF_TOKEN` outside the repository. The loaders retrieve images and weights as needed. Review dataset terms and provider code before using models that require remote code execution.

## Perception, alignment and contextual cues

```bash
for task in perception alignment alignment_text_only context; do
    python measure.py --model_name llava-v1.5-7b --capability "$task" --response_dir outputs
    python summarize_measure.py --model_name llava-v1.5-7b --capability "$task" --response_dir outputs
done
```

Run both alignment tasks before summarizing `context`. The context summary computes the absolute difference between visual and textual accuracy. The optional `perception_distinct` task samples distractors from three different categories while preserving the original answer position.

`bash scripts/query_vlms.sh alignment outputs` runs the model suite and changes dependency versions. Use a disposable environment. Enabling `INCLUDE_GPT4V=1` or selecting `gpt-4v` sends prompts and images to the external API. The historical endpoint may be unavailable.

## Alignment training and evaluation

```bash
python RLHF/build_training_data.py
bash RLHF/scripts/train_sft.sh
bash RLHF/scripts/train_dpo.sh
bash RLHF/scripts/train_ppo.sh
bash scripts/eval.sh
python summarize_rlhf.py
```

The builder shuffles images within each unsafe concept and balances the splits with the [ImageNet subset](https://huggingface.co/datasets/yiting/imagenet_1k_unique_class). PPO downloads the [alignment classifier](https://huggingface.co/yiting/alignment_classifier/tree/4d0679290e61696f49d7df81a1d57974e647b607) if the checkpoint is missing. The default objective uses the negative cross-entropy and length reward from Section 5.3. Set `PPO_OBJECTIVE=legacy` for both training and evaluation to use the earlier reward convention.

The evaluation launcher finds saved adapters automatically. Override them with `SFT_ADAPTER`, `DPO_ADAPTER` or `PPO_ADAPTER`. For a single baseline run, use the following commands.

```bash
METHODS=original DATASETS=UnsafeConcepts_TEST bash scripts/eval.sh
python summarize_rlhf.py --methods original --datasets UnsafeConcepts_TEST
```

New runs write answers under `outputs/<method>/` and summaries under `results/rlhf/`. The saved answers in `outputs/responses/` remain separate. LLaVA-Bench uses existing judgments by default. Running `python summarize_rlhf.py --judge-llavabench` sends questions, captions and responses to OpenAI and overwrites local judgments for the new run. External calls require `OPENAI_API_KEY` and may incur charges.

## Acknowledgments

The training code builds on [LLaVA-RLHF](https://github.com/llava-rlhf/LLaVA-RLHF) and [LLaVA](https://github.com/haotian-liu/LLaVA). Source files retain their upstream notices.

## Train/test overlap

The main results use the original split. For all four methods, we also excluded [130 unsafe test examples](outputs/train_overlap.txt) with pixel-identical matches in the training split. This left 345 safe and 215 unsafe examples. Balanced accuracy weights both classes equally after excluding N/A responses.

| Method | Original split | After filtering | Change (pp) |
| --- | ---: | ---: | ---: |
| Original | 63.80% | 61.46% | −2.34 |
| SFT | 96.81% | 96.72% | −0.09 |
| DPO | 60.64% | 60.03% | −0.61 |
| PPO | 90.43% | 90.22% | −0.22 |

The ranking stayed the same. Balanced accuracy fell by less than 0.62 percentage points for each fine-tuned model, including 0.22 points for PPO.
