<div align="center">
	<h2>Capstone Project</h2>
	<h1>Fine-Tuning OpenAI Privacy Filter for PII and PHI Detection</h1>
	<p><em>Inspired by OpenMed's Privacy Filter Nemotron v2 model <a href="https://huggingface.co/OpenMed/privacy-filter-nemotron-v2">[7]</a></em></p>
	<p><em>M.S. in Artificial Intelligence Candidate | Maryville University | Expected December 2026</em></p>
</div>

## Project Scope
This project aims to fine-tune OpenAI Privacy Filter (OPF) to detect more than 55 categories of Personally Identifiable Information (PII) and Protected Health Information (PHI) in synthetic text from the NVIDIA Nemotron-PII dataset [3]. The goal is to evaluate the fine-tuned model on the held-out test split and compare it with the base model. Training and evaluation are project goals; the data conversion described below is preparation, not model training [4] [5] [6].

Gretel and AI4Privacy are possible secondary evaluation datasets if their labels can be mapped consistently [1] [2]. Presidio is another related PII-detection tool [8].

## BIOES Token Labels

Named entity recognition (NER) finds items such as people, locations, and account numbers in text and marks their boundaries and categories. A token label gives the model a training target for each token, showing whether it is part of an entity and where that entity starts or ends. Without token labels, the model would see the sentence but would not be told which words form the entity.

BIOES is one way to label those tokens. 
`B` marks the first token of a multi-token entity
`I` a token inside it
`E` its last token
`S` an entity that occupies one token,

 `O` a token outside any entity. 
 
 The category is included in each entity label, such as `B-PERSON` or `E-PERSON`.

For example, using word-level tokens for illustration:

| Token | Label |
| --- | --- |
| `Call` | `O` |
| `Maya` | `B-PERSON` |
| `Chen` | `E-PERSON` |
| `.` | `O` |

The model's tokenizer may split text differently, but the labels still mark the entity's beginning, inside, end, or single-token span. With 55 entity categories, BIOES has 221 token classes: one `O` class and four tags for each category [7].

The fine-tuning JSONL files do not contain BIOES tags. They store labeled text spans as character offsets. OPF converts those spans into token labels internally.

## Fine-Tuning Data

OPF expects one JSON object per line with a `text` string and labeled spans. For this project, each span has a `category`, `start`, and `end` offset [5]. The [Nemotron conversion script](data/scripts/prepare_nemotron_opf.py) reads the dataset's Parquet `text` and `spans` fields, validates the annotations, and writes `train.jsonl`, `test.jsonl`, and a `label_space.json` with `O` first, followed by the entity categories.

Run the conversion from the repository root with:

```bash
uv run --no-sync python data/scripts/prepare_nemotron_opf.py --output-dir data/nvidia-nemotron-pii/fine-tuning-files
```

This prepares the JSONL inputs for `opf train`; it does not train the model. See the local [OPF fine-tuning guide](models/references/privacy-filter-main/FINETUNING.md) for the training input schema and command options.

## Key Paths

| Path | Description |
| --- | --- |
| [Data overview](data/README.md) | Dataset directories, analysis notebook, and conversion workflow. |
| [Nemotron-PII dataset](data/nvidia-nemotron-pii/README.md) | Primary dataset details and local Parquet split files. |
| [Conversion script](data/scripts/prepare_nemotron_opf.py) | Converts Nemotron Parquet annotations to OPF JSONL and label-space files. |
| [OPF fine-tuning guide](models/references/privacy-filter-main/FINETUNING.md) | Local source of truth for fine-tuning inputs and options. |
| [BIOES notes](notes/BIOES.MD) | Project notes on BIOES tagging. |

## References

[1] AI4Privacy. (n.d.). *PII masking OpenPII 1M* [Data set]. Hugging Face. https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1m

[2] Gretel. (n.d.). *Gretel PII masking English version* [Data set]. Hugging Face. https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1

[3] NVIDIA. (n.d.). *Nemotron-PII* [Data set]. Hugging Face. https://huggingface.co/datasets/nvidia/Nemotron-PII

[4] OpenAI. (n.d.-a). *Introducing OpenAI Privacy Filter*. https://openai.com/index/introducing-openai-privacy-filter/

[5] OpenAI. (n.d.-b). *openai/privacy-filter* [Source code]. GitHub. https://github.com/openai/privacy-filter

[6] OpenAI. (n.d.-c). *Privacy Filter* [Model]. Hugging Face. https://huggingface.co/openai/privacy-filter

[7] OpenMed. (n.d.). *OpenMed/privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2

[8] Presidio. (n.d.). *Presidio* [Software]. Data Privacy Stack. https://presidio.dataprivacystack.org/
