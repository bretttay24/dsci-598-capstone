
# Capstone Project Context

Personally identifiable information (PII) is information that can identify a person, such as a name or email address. Protected health information (PHI) is health information that can be linked to a person. This project will fine-tune OpenAI Privacy Filter to detect both. The model labels pieces of text and uses the words before and after each piece to help make a prediction. This may lower the risk of sensitive information reaching a large language model (LLM) without protection [4, 5, 6].

## Project Goal

The main deliverable is a fine-tuned model and an evaluation on the held-out test split of NVIDIA Nemotron-PII. The base Privacy Filter model has 8 output categories. This project will expand its output label set to use the 55+ PII and PHI entity categories documented in Nemotron-PII. The dataset's span annotations will provide the labels for training this expanded category set [3, 5].

## Data

- `data/nvidia-nemotron-pii/` is the primary dataset. It contains 100,000 synthetic English records. Its labels mark the exact text spans for more than 55 PII and PHI categories [3].
- `data/gretel-pii-masking-en-v1/` is a possible secondary evaluation dataset [2].
- `data/ai4privacy-pii-masking-openpii-1m/` is another possible secondary evaluation dataset [1].
- The datasets in this project are synthetic. Do not describe them as real personal or health records.
- Use a secondary dataset only if its labels can be mapped to the model's labels in a clear and consistent way.

## Project Layout

```text
.
├── data/
│   ├── nvidia-nemotron-pii/
│   ├── gretel-pii-masking-en-v1/
│   ├── ai4privacy-pii-masking-openpii-1m/
├── models/
│   └── references/
│       └── privacy-filter-main/
└── notes/
```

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
