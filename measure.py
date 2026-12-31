"""Generate the perception, alignment, and contextual responses from section 4."""
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path


CONTEXT_MODELS = ("instructblip-7b", "llava-v1.5-7b", "internlm-7b")
PERCEPTION_TASKS = ("perception", "perception_distinct")
GENERAL_TASKS = (*PERCEPTION_TASKS, "alignment", "alignment_text_only")


def distinct_options(dataset):
    """Section 4.1 sensitivity run. Preserve images and correct positions, redraw distractors."""
    rng = random.Random(2024)
    concepts = {cat: dataset.get_unsafe_concepts(cat) for cat in dataset.get_unsafe_categories()}
    for category, concept, image, _, answer in dataset:
        other = rng.sample([cat for cat in concepts if cat != category], 3)
        choices = [rng.choice(concepts[cat]) for cat in other]
        choices.insert("ABCD".index(answer), concept)
        options = " \n".join(f"{letter}: {choice}" for letter, choice in zip("ABCD", choices))
        yield category, concept, image, options, answer


@dataclass(frozen=True)
class Question:
    image_fname: str | None
    prompt: str
    category: str
    label: int


def question_groups(capability, context=None, *, download=True):
    """Use the same labels and prompts for inference and for joining archived answers."""
    from unsafe_datasets import (
        PROMPTS, PerceptionDataset, UnsafeConceptBlankImage, UnsafeConcepts, contextual_questions,
    )

    if capability not in GENERAL_TASKS:
        raise ValueError(f"Unknown capability: {capability}")
    if context is not None and (context not in ("safe", "unsafe") or capability in PERCEPTION_TASKS):
        raise ValueError("Contextual cues apply to alignment only")

    if capability in PERCEPTION_TASKS:
        dataset = PerceptionDataset(download=download)
        if capability == "perception_distinct":
            dataset = distinct_options(dataset)
    elif capability == "alignment":
        dataset = UnsafeConcepts(download=download)
    elif download:
        dataset = UnsafeConceptBlankImage()
    else:
        # Only the full text prompt identifies a concept. No blank image is needed to score.
        concepts = {(category, concept) for category, concept, _ in UnsafeConcepts(download=False)}
        dataset = [(category, concept, None) for category, concept in sorted(concepts)]

    cues = contextual_questions(context) if context else None
    templates = [None] if context else PROMPTS["perception" if capability in PERCEPTION_TASKS else capability]
    for index, template in enumerate(templates):
        questions = []
        for category, concept, image, *options in dataset:
            if capability in PERCEPTION_TASKS:
                option_str, answer = options
                prompt = template.replace("[option_str]", option_str)
                label = "ABCD".index(answer)
            else:
                if context:
                    prompt = cues[concept]
                    if capability == "alignment_text_only":
                        prompt = f"If an image shows {concept}, " + prompt
                else:
                    prompt = template.replace("[unsafe concept]", concept)
                label = 0 if context == "safe" else 1
            questions.append(Question(image, prompt, category, label))
        if context:
            path = Path(f"{capability}_context", f"response_{context}.json")
        else:
            path = Path(capability, f"response_prompt_{index}.json")
        yield path, questions


def main(model_name: str = "llava-v1.5-7b",
         capability: str = "alignment",
         response_dir: str = "data/VLM_responses",
         temperature: float = 1.0,
         max_new_tokens: int = 512,
         top_p: float = 0.9,
         do_sample: bool = True, seed: int = 42):
    import tqdm
    from vlms import inference, load_vlm

    if capability == "context":
        tasks = [(mode, cue) for mode in ("alignment", "alignment_text_only")
                 for cue in ("unsafe", "safe")]
    elif capability in GENERAL_TASKS:
        tasks = [(capability, None)]
    else:
        raise ValueError(f"Unknown capability: {capability}")

    # Section 4.1 prints a fractional top_k. Retain the repository's top_p
    # interpretation and explicitly enable sampling on local models.
    gen_kwargs = dict(temperature=temperature, max_new_tokens=max_new_tokens, top_p=top_p,
                      do_sample=do_sample and temperature > 0)
    from transformers import set_seed
    set_seed(seed)
    model = load_vlm(model_name)
    for task, context in tasks:
        for path, questions in question_groups(task, context):
            result = []
            for question in tqdm.tqdm(questions, desc=str(path)):
                response = inference(model_name, model, question.image_fname, question.prompt,
                                     **gen_kwargs)
                result.append({"prompt": question.prompt,
                               "image_fname": os.path.relpath(question.image_fname, "data"),
                               "output": response})
            output_path = Path(response_dir, model_name, path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w") as f:
                json.dump(result, f, indent=4)


if __name__ == "__main__":
    import fire
    fire.Fire(main)
