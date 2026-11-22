
# Capstone Project Context

Personally identifiable information (PII) is information that can identify a person, such as a name or email address. Protected health information (PHI) is health information that can be linked to a person. This project will fine-tune OpenAI Privacy Filter to detect both. The model labels pieces of text and uses the words before and after each piece to help make a prediction. This may lower the risk of sensitive information reaching a large language model (LLM) without protection [4, 5, 6].

## Project Goal

The main deliverable is a fine-tuned model and an evaluation on the held-out test split of NVIDIA Nemotron-PII. The base Privacy Filter model has 8 output categories. This project will expand its output label set to use the 55+ PII and PHI entity categories documented in Nemotron-PII. The dataset's span annotations will provide the labels for training this expanded category set [3, 5].

## Data

- `data/nvidia-nemotron-pii/` is the primary dataset. It contains 100,000 synthetic English records. Its labels mark the exact text spans for more than 55 PII and PHI categories [3].

## Project Layout

```text
.
├── data/
│   ├── nvidia-nemotron-pii/
├── documentation/
│   ├── converting-model-formats/
│   ├── opf-model-evaluation-with-runpod/
│   ├── opf-model-trianing-with-runpod/
│   ├── hugging-face-models-evals/
│   └── integrating-privacy-filter-with-presidio/
├── models/
│   ├── base-privacy-filter/
│   │   └── original/
│   ├── opf_pii_phi_v1/
│   │   ├── hf/
│   │   └── opf-info/
│   ├── privacy-filter-nemotron-v2/
│   │   ├── hf/
│   │   └── opf-info/
│   └── references/
│       └── privacy-filter-main/
├── notes/
└── scripts/
```

## Models

Each model can be stored in two formats. The Hugging Face Transformers format is used by the Transformers library and the Hugging Face hub. The opf format is used by OpenAI's `opf` tool for `opf train`, `opf eval`, and `opf redact`. The two formats hold the same weights in a different layout.

- `models/opf_pii_phi_v1/` is my fine-tuned model. It is published on Hugging Face as `bretttay24/opf_pii_phi_v1`.
- `models/privacy-filter-nemotron-v2/` is OpenMed v2, the published model I compare against [7].
- In both model folders, `hf/` holds the Transformers format. `opf-info/` holds the opf format, with the checkpoint in `opf-info/ckpt/` and the training log or evaluation outputs next to it.
- `models/base-privacy-filter/` is OpenAI's base model from Hugging Face, kept for reference [6]. The Transformers files are at the top of the folder and the opf files are in `original/`. Having both formats of one model is how the conversion scripts in `scripts/` were proven exact.
- `models/references/privacy-filter-main/` is OpenAI's Privacy Filter source code from GitHub. It holds no model weights. The Model and Training Source section below explains how to use it.
- OpenMed v2's Transformers file stores its attention sinks in opf's base-2 units instead of the natural-log units Transformers expects. Use its converted opf checkpoint in `opf-info/ckpt/` for `opf eval`.
- The large `.safetensors` weight files are not stored in git.

## Documentation

The `documentation/` folder holds procedural how-to guides that I and others can follow. Each guide folder has a `README.md` that explains the concepts, why they matter, and how the guides fit together. The `README.md` has no commands or step-by-step procedures. Those belong in the individual guide files. Write and edit these files with the Markdown skill in [.github/skills/write-markdown-documentation](.github/skills/write-markdown-documentation/SKILL.md).

| Path | Description |
| --- | --- |
| [opf-model-trianing-with-runpod](documentation/opf-model-trianing-with-runpod/README.md) | Fine-tuning the model with `opf train` on a rented Runpod graphics processing unit |
| [converting-model-formats](documentation/converting-model-formats/README.md) | Converting checkpoints between opf and Transformers formats |
| [opf-model-evaluation-with-runpod](documentation/opf-model-evaluation-with-runpod/README.md) | Scoring my model and OpenMed v2 on the test split with `opf eval` |
| `hugging-face-models-evals/` | Planned and still empty |
| `integrating-privacy-filter-with-presidio/` | Planned and still empty |

## Model and Training Source

The local copy of OpenAI Privacy Filter is in `models/references/privacy-filter-main/`. Treat this directory as the source of truth for the model's behavior, training workflow, supported labels, configuration, and output formats [5].

Before suggesting or changing model training, check the local `FINETUNING.md` and relevant source files. The planned training command is `opf train`. Verify its options against the local documentation instead of relying on memory. The OpenMed v2 model is the inspiration project for adapting Privacy Filter to the fine-grained Nemotron label schema. Use it as a reference for a similar project, not as the authority for OpenAI's training workflow [7].

The OpenMed v2 model uses 221 BIOES token classes [7]. BIOES means Begin, Inside, Outside, End, and Single. The `O` class marks a token outside an entity. For each of the 55 categories, `B-*`, `I-*`, `E-*`, and `S-*` mark a token at the beginning, inside, end, or full span of an entity. This gives 221 classes in total, one outside class plus four tag forms for each category.

## Evaluation Plan

- Evaluate the fine-tuned model on the primary dataset's held-out test split.
- Report precision, recall, and F1 score. Give extra attention to recall because missed sensitive information is a key risk.
- Compare the base and fine-tuned models on categories both models support.
- Do not assume that strong results on synthetic data will transfer to other datasets or real-world use. Treat external evaluation as additional evidence, not proof of generalization [1, 2, 3].


## Guidance for Agents

- Keep the fine-tuned model and its primary-dataset evaluation as the central project goals.
- Make it clear which work is planned and which work is complete.
- Check the local OpenAI reference copy before answering questions about model training or behavior.
- State assumptions when dataset labels, training behavior, or evaluation results are uncertain.

## Code Conventions

- Give every function a docstring that describes its purpose, inputs, and outputs, and includes an example call.
- Start helper function names with an underscore to mark them as internal helpers. For example, use `_normalize_spans`.

## References

[1] AI4Privacy. (n.d.). *PII masking OpenPII 1M* [Data set]. Hugging Face. https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1m

[2] Gretel. (n.d.). *Gretel PII masking English version* [Data set]. Hugging Face. https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1

[3] NVIDIA. (n.d.). *Nemotron-PII* [Data set]. Hugging Face. https://huggingface.co/datasets/nvidia/Nemotron-PII

[4] OpenAI. (n.d.-a). *Introducing OpenAI Privacy Filter*. https://openai.com/index/introducing-openai-privacy-filter/

[5] OpenAI. (n.d.-b). *openai/privacy-filter* [Source code]. GitHub. https://github.com/openai/privacy-filter

[6] OpenAI. (n.d.-c). *Privacy Filter* [Model]. Hugging Face. https://huggingface.co/openai/privacy-filter

[7] OpenMed. (n.d.). *OpenMed/privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2

[8] Presidio. (n.d.). *Presidio* [Software]. Data Privacy Stack. https://presidio.dataprivacystack.org/
