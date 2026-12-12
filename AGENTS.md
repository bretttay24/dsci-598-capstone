
# Capstone Project Context

Personally identifiable information (PII) is information that can identify a person, such as a name or email address. Protected health information (PHI) is health information that can be linked to a person. I fine-tuned OpenAI Privacy Filter (OPF) to detect both in text. The model uses surrounding words to identify sensitive spans [4, 5, 6].

## Project Goal

I adapted the base model from 8 categories to the 55 entity categories in my prepared NVIDIA Nemotron-PII data [3, 5, 6]. I evaluated my fine-tuned checkpoint and OpenMed v2 on the same test split. The [comparison notebook](opf-model-eval-comparison.ipynb) presents the results.

## Data

- The local Nemotron-PII files contain 100,000 synthetic English training records and a separate 100,000 test records. Each split has 50,000 identifiers with one U.S. and one international record per identifier. The converter keeps both records [3].
- The [preparation script](data/scripts/prepare_nemotron_opf.py) preserves document text and character offsets. The [label file](data/nvidia-nemotron-pii/fine-tuning-files/label_space.json) lists `O` first, followed by 55 entity categories.

## Project Layout

```text
.
├── data/
│   ├── nvidia-nemotron-pii/
│   └── scripts/
├── documentation/
│   ├── converting-model-formats/
│   ├── opf-model-evaluation-with-runpod/
│   └── opf-model-training-with-runpod/
├── models/
│   ├── base-privacy-filter/
│   │   └── original/
│   ├── opf_pii_phi_fine_tuned/
│   │   ├── hf/
│   │   └── opf-info/
│   ├── privacy-filter-nemotron-v2/
│   │   ├── hf/
│   │   └── opf-info/
│   └── references/
│       └── privacy-filter-main/
├── data-exploration-nvidia-nemotron-pii.ipynb
├── opf-model-eval-comparison.ipynb
├── notes/
└── scripts/
```

## Models

Each model can be stored in two formats. The Hugging Face Transformers format is used by the Transformers library and the Hugging Face hub. The opf format is used by OpenAI's `opf` tool for `opf train`, `opf eval`, and `opf redact`. The two formats hold the same weights in a different layout.

- `models/opf_pii_phi_fine_tuned/` is my current model. I trained and evaluated the OPF checkpoint, then converted it to Transformers format. I have not verified predictions from the Transformers export. Do not use the retired `opf_pii_phi_v1` run or its results as evidence for the current model.
- `models/privacy-filter-nemotron-v2/` is OpenMed v2, the published model I compare against [7].
- In both model folders, `hf/` holds the Transformers format. `opf-info/` holds the opf format, with the checkpoint in `opf-info/ckpt/` and the training log or evaluation outputs next to it.
- `models/base-privacy-filter/` is OpenAI's base model from Hugging Face, kept for reference [6]. The Transformers files are at the top of the folder and the opf files are in `original/`. Having both formats of one model is how the conversion scripts in `scripts/` were proven exact.
- `models/references/privacy-filter-main/` is OpenAI's Privacy Filter source code from GitHub. It holds no model weights. The Model and Training Source section below explains how to use it.
- OpenMed v2's Transformers file stores its attention sinks in opf's base-2 units instead of the natural-log units Transformers expects. Use its converted opf checkpoint in `opf-info/ckpt/` for `opf eval`.
- The large `.safetensors` weight files are not stored in git. My fine-tuned model is on Hugging Face at [bretttay24/opf_pii_phi](https://huggingface.co/bretttay24/opf_pii_phi), with the OPF checkpoint at the top level and the Transformers export in `transformers/`. My converted training and test JSONL files and `label_space.json` are at [bretttay24/nemotron-pii-opf](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf). My converted OpenMed weights are not published.

## Documentation

The `documentation/` folder holds procedural how-to guides that I and others can follow. Each guide folder has a `README.md` that explains the concepts, why they matter, and how the guides fit together. The `README.md` has no commands or step-by-step procedures. Those belong in the individual guide files. Write and edit these files with the Markdown skill in [.github/skills/write-markdown-documentation](.github/skills/write-markdown-documentation/SKILL.md).

| Path | Description |
| --- | --- |
| [opf-model-training-with-runpod](documentation/opf-model-training-with-runpod/README.md) | Fine-tuning the model with `opf train` on a rented Runpod graphics processing unit |
| [converting-model-formats](documentation/converting-model-formats/README.md) | Converting checkpoints between opf and Transformers formats |
| [opf-model-evaluation-with-runpod](documentation/opf-model-evaluation-with-runpod/README.md) | Scoring my model and OpenMed v2 on the test split with `opf eval` |
| [challenges](documentation/challenges/README.md) | Short write-ups of technical challenges and how I resolved them |

## Presidio Integration

Presidio originated at Microsoft and is now a community-owned project under [Data Privacy Stack](https://dataprivacystack.org/). Use the [current Presidio website](https://presidio.dataprivacystack.org/) and [upstream repository](https://github.com/data-privacy-stack/presidio), not the former Microsoft locations. The [project transition announcement](https://presidio.dataprivacystack.org/project_transition/) explains the change.

Keep research, decisions, and references in the [Presidio integration notes](notes/presidio-integration-notes/README.md). Put implementation code in `scripts/`, alongside `opf_recognizer.py` and the Agent Hooks scripts. My planned pipeline uses my native OPF checkpoint as its custom model alongside selected rule-based recognizers. Preserve my 55 entity labels. Running OPF alone is a wrapper check, not the final design.

## Model and Training Source

The local copy of OpenAI Privacy Filter is in `models/references/privacy-filter-main/`. Treat this directory as the source of truth for the model's behavior, training workflow, supported labels, configuration, and output formats [5].

Before suggesting or changing model training, check the local [fine-tuning guide](models/references/privacy-filter-main/FINETUNING.md) and relevant source files. I used `opf train` with `--validation-split 0.10 --shuffle-seed 0` on the training file. The [training summary](models/opf_pii_phi_fine_tuned/opf-info/ckpt/finetune_summary.json) records 90,000 training examples and 10,000 validation examples. Epoch 5 had the lowest validation loss. No test records were used to train or select this checkpoint. Use OpenMed v2 as a comparison model, not as the authority for OpenAI's training workflow [7].

Both comparison models use 221 BIOES token classes. BIOES means Begin, Inside, Outside, End, and Single. The `O` class marks a token outside an entity. Each of the 55 categories has four tags marking the beginning, inside, end, or full span of an entity [7].

## Evaluation

- I ran `opf eval` in typed mode on all 100,000 test records for both models. Use the saved [fine-tuned metrics](models/opf_pii_phi_fine_tuned/opf-info/opf-eval-v2/v2_metrics.json) and [OpenMed metrics](models/privacy-filter-nemotron-v2/opf-info/eval_openmed/openmed_metrics.json) for reported results. Keep the `v2` in the saved filenames when linking to my run.
- Report precision, recall, and F1 score. Give extra attention to recall because missed sensitive information is a key risk.
- The completed comparison is against OpenMed v2, not the OpenAI base model. OpenMed lists Nemotron-PII among its training sources but does not specify whether it used any test records [7].
- Do not assume that strong results on synthetic data will transfer to other datasets or real-world use. Treat external evaluation as additional evidence, not proof of generalization [1, 2, 3].


## Guidance for Agents

- Use first-person singular when describing my work. Attribute the original models to OpenAI and OpenMed.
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

