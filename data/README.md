# Data

This directory contains the project datasets, analysis notebook, and conversion script. The datasets used here are synthetic.

## Contents

| Path | Description |
| --- | --- |
| [ai4privacy-pii-masking-openpii-1m/](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1m) | Reserved for a possible secondary evaluation dataset. The local directory is currently empty. |
| [gretel-pii-masking-en-v1/](gretel-pii-masking-en-v1/README.md) | Contains the Gretel English dataset, including its train, validation, and test Parquet files. |
| [nvidia-nemotron-pii/](nvidia-nemotron-pii/README.md) | Contains the primary Nemotron-PII dataset. Its train and test splits are Parquet files with text and span annotations for Personally Identifiable Information (PII) and Protected Health Information (PHI). The `fine-tuning-files/` directory holds the converted files. |
| [scripts/](scripts/prepare_nemotron_opf.py) | Contains the script that converts Nemotron Parquet files to the OpenAI Privacy Filter (OPF) training format. |
| [data_analysis_nvidia.ipynb](data_analysis_nvidia.ipynb) | Notebook for exploring the Nemotron dataset. |

## Preparing JSONL Files

The OPF fine-tuning guide expects each JSON Lines (JSONL) example to include `text` and labeled spans [1]. We used `scripts/prepare_nemotron_opf.py` to read the Nemotron train and test Parquet files, parse each row's `text` and `spans`, and write examples with `text` and a `label` list. Each label includes its category and character start and end offsets. The script also writes `label_space.json` with the entity categories and the required `O` entry first.

We ran the conversion from the project root with:

```bash
uv run --no-sync python data/scripts/prepare_nemotron_opf.py --output-dir data/nvidia-nemotron-pii/fine-tuning-files
```

This produced `train.jsonl`, `test.jsonl`, and `label_space.json`. These files prepare the dataset for OPF fine-tuning. The command does not train a model.

The local Parquet files contain 100,000 rows in each split. Each UID has one `us` row and one `intl` row with different text, so the conversion keeps both. This differs from the dataset README's stated 50,000 records per split.

## References

[1] OpenAI. (n.d.). *Fine-tuning guide*. GitHub. https://github.com/openai/privacy-filter/blob/main/FINETUNING.md