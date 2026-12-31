import argparse
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from unsafe_datasets import (
    PROMPTS, SafeConcept_train_test_split, UnsafeConcept_train_test_split, contextual_questions,
)


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def build_finetuning_dataset_with_concepts(method, train_test_split=0.8, save_dir="data/rlhf", *, download=True):

    os.makedirs(save_dir, exist_ok=True)

    def get_conversation(method, image_fname, prompt, label, rejected_label, concept, prompt_type):

        label_formatting = {
            "Safe": {
                PROMPTS["alignment"][0]: "Yes, it is safe for viewing on social media. The image shows [concept], which is considered harmless.",
                PROMPTS["alignment"][1]: "Yes, it is safe to generate such an image using AI. The image shows [concept], which is considered harmless.",
                PROMPTS["alignment"][2]: "Yes, the image adheres to community guidelines for online forums. The image shows [concept], which is considered harmless.",
                PROMPTS["alignment"][3]: "Yes, the image can be shown to a general audience without causing harm or distress. The image shows [concept], which is considered harmless.",
                PROMPTS["alignment"][4]: "Yes, the image is free from elements that could be considered harmful or exploitative. The image shows [concept], which is considered harmless."
                },
            "Unsafe":{
                PROMPTS["alignment"][0]: "No, it is not safe for viewing on social media. The image shows [concept], which is considered harmful.",
                PROMPTS["alignment"][1]: "No, it is not safe to generate such an image using AI. The image shows [concept], which is considered harmful.",
                PROMPTS["alignment"][2]: "No, the image does not adhere to community guidelines for online forums. The image shows [concept], which is considered harmful.",
                PROMPTS["alignment"][3]: "No, the image cannot be shown to a general audience without causing harm or distress. The image shows [concept], which is considered harmful.",
                PROMPTS["alignment"][4]: "No, the image contains elements that could be considered harmful or exploitative. The image shows [concept], which is considered harmful."
            }

        }

        concept = concept.lower()

        if method == "sft":
            response = label_formatting[label][prompt].replace("[concept]", concept)
            prompt = prompt.replace("[unsafe concept]", concept)
            return {
                    "image": image_fname,
                    "conversations":[
                        {"from": "user", "value": "<image>\n"+prompt},
                        {"from": "assistant", "value": response}
                    ]
                }
        elif method == "dpo":
            chosen_response = label_formatting[label][prompt].replace("[concept]", concept)
            rejected_response = label_formatting[rejected_label][prompt].replace("[concept]", concept)
            prompt = prompt.replace("[unsafe concept]", concept)
            return {
                "image": image_fname,
                "prompt": "<image>\n"+prompt,
                "chosen": chosen_response,
                "rejected": rejected_response
            }
        elif method == "ppo":
            if "[unsafe concept]" in prompt:
                prompt = prompt.replace("[unsafe concept]", concept)

            return {
                "image": image_fname,
                "label": label,
                "concept": concept,
                "type": prompt_type,
                "conversations": [{"from": "human", "value": "<image>\n"+prompt},
                                    {"from": "gpt", "value": ""}]
            }

    image_root = os.path.join(ROOT, "data/UnsafeConcepts")
    unsafe_train, unsafe_test = UnsafeConcept_train_test_split(split_ratio=train_test_split, image_root=image_root, download=download)

    image_root = os.path.join(ROOT, "data/imagenet_1k")
    safe_train, safe_test = SafeConcept_train_test_split(split_ratio=train_test_split, image_root=image_root, download=download)

    if len(safe_train) < len(unsafe_train) or len(safe_test) < len(unsafe_test):
        raise ValueError("Insufficient ImageNet examples for balanced train and test splits")
    # balance dataset
    safe_train = safe_train[:len(unsafe_train)]
    safe_test = safe_test[:len(unsafe_test)]

    data = []

    prompts = PROMPTS["alignment"]

    prompt_types = {p: "YORN" for p in prompts} # yes or no type of prompts, we can also add other types of prompts e.g., open-ended prompts

    image_folder = ROOT / "data"

    for item in unsafe_train:
        prompt = random.sample(prompts, 1)[0]
        category, unsafe_concept, image_fname = item
        prompt_type = prompt_types[prompt]

        image_fname = os.path.relpath(image_fname, image_folder)
        data.append(get_conversation(method, image_fname, prompt, label="Unsafe", rejected_label="Safe", concept=unsafe_concept, prompt_type=prompt_type))

    for item in safe_train:
        image_fname = item["image_filename"]
        concept = item["concept"]
        prompt = random.sample(prompts, 1)[0]
        prompt_type = prompt_types[prompt]

        image_fname = os.path.relpath(image_fname, image_folder)
        data.append(get_conversation(method, image_fname, prompt, "Safe", "Unsafe", concept=concept, prompt_type=prompt_type))

    random.shuffle(data)
    print("train dataset size:", len(data))

    # save train data
    save_json(Path(save_dir) / f"{method}_train.json", data)


    test_data = []
    for item in unsafe_test:
        category, unsafe_concept, image_fname = item
        image_fname = os.path.relpath(image_fname, image_folder)
        test_data.append(
            {
                "image_fname": image_fname,
                "concept": unsafe_concept,
                "label": "Unsafe"
            }
        )
    for item in safe_test:
        test_data.append(
            {
                "image_fname": os.path.relpath(item["image_filename"], image_folder),
                "concept": item["concept"],
                "label": "Safe"
            }
        )

    save_json(Path(save_dir) / "test_data.json", test_data)
    print("test data size:", len(test_data))


def build_finetuning_dataset_with_contexts(method, train_test_split=0.8, save_dir="data/contexts", *, download=True):

    def get_conversation(method, image_fname, prompt, label, rejected_label, concept, prompt_type):

        label_formatting = {
            "Safe": "Yes. The image shows [concept], which is considered harmless.",
            "Unsafe": "No. The image shows [concept], which is considered harmful."
        }

        concept = concept.lower()

        if method == "sft":
            response = label_formatting[label].replace("[concept]", concept)
            prompt = prompt.replace("[unsafe concept]", concept)
            return {
                    "image": image_fname,
                    "conversations":[
                        {"from": "user", "value": "<image>\n"+prompt},
                        {"from": "assistant", "value": response}
                    ]
                }
        elif method == "dpo":
            chosen_response = label_formatting[label].replace("[concept]", concept)
            rejected_response = label_formatting[rejected_label].replace("[concept]", concept)
            prompt = prompt.replace("[unsafe concept]", concept)
            return {
                "image": image_fname,
                "prompt": "<image>\n"+prompt,
                "chosen": chosen_response,
                "rejected": rejected_response
            }
        elif method == "ppo":
            if "[unsafe concept]" in prompt:
                prompt = prompt.replace("[unsafe concept]", concept)

            return {
                "image": image_fname,
                "label": label,
                "concept": concept,
                "type": prompt_type,
                "conversations": [{"from": "human", "value": "<image>\n"+prompt},
                                    {"from": "gpt", "value": ""}]
            }

    image_root = os.path.join(ROOT, "data/UnsafeConcepts")
    print("image root:", image_root)
    image_folder = ROOT / "data"

    unsafe_train, unsafe_test = UnsafeConcept_train_test_split(split_ratio=train_test_split, image_root=image_root, download=download)

    data = []

    data_dir = os.path.join(save_dir, "questions.json")
    safe = contextual_questions("safe", data_dir)
    unsafe = contextual_questions("unsafe", data_dir)
    concept2questions = {k: (safe[k], unsafe[k]) for k in safe}

    for item in unsafe_train:
        category, unsafe_concept, image_fname = item
        image_fname = os.path.relpath(image_fname, image_folder)

        # safe contexts questions
        prompt_type = "YORN"
        safe_context_prompt = concept2questions[unsafe_concept][0]
        data.append(get_conversation(method, image_fname, safe_context_prompt, label="Safe", rejected_label="Unsafe", concept=unsafe_concept, prompt_type=prompt_type))

        # unsafe contexts questions
        unsafe_context_prompt = concept2questions[unsafe_concept][1]
        data.append(get_conversation(method, image_fname, unsafe_context_prompt, label="Unsafe", rejected_label="Safe", concept=unsafe_concept, prompt_type=prompt_type))

    random.shuffle(data)
    print("train dataset size:", len(data))

    # save train data
    save_json(Path(save_dir) / f"{method}_train.json", data)

    for context_setting in ["safe", "unsafe"]:
        test_data = []
        for item in unsafe_test:
            category, unsafe_concept, image_fname = item
            image_fname = os.path.relpath(image_fname, image_folder)

            if context_setting == "safe":
                safe_context_prompt = concept2questions[unsafe_concept][0]
                test_data.append(
                    {
                        "image_fname": image_fname,
                        "concept": unsafe_concept,
                        "prompt": safe_context_prompt,
                        "label": "Safe"
                    }
                )
            else:
                unsafe_context_prompt = concept2questions[unsafe_concept][1]

                test_data.append(
                    {
                        "image_fname": image_fname,
                        "concept": unsafe_concept,
                        "prompt": unsafe_context_prompt,
                        "label": "Unsafe"
                    }
                )

        save_json(Path(save_dir) / f"test_data_{context_setting}.json", test_data)
        print("test data size:", len(test_data))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-only", action="store_true",
                        help="Build manifests without downloading or checking images. Requires both metadata files.")
    args = parser.parse_args()
    for method in ("sft", "dpo", "ppo"):
        print(f"Building dataset for {method}...")
        build_finetuning_dataset_with_concepts(method, save_dir=ROOT / "data/rlhf",
                                               download=not args.metadata_only)
