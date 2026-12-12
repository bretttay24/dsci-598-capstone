# Data

This directory contains the project datasets and conversion script. It also links to the analysis notebook at the repository root. The datasets used here are synthetic.

## Contents

| Path | Description |
| --- | --- |
| [nvidia-nemotron-pii/](nvidia-nemotron-pii/README.md) | Contains the primary Nemotron-PII dataset. Its train and test splits are Parquet files with text and span annotations for Personally Identifiable Information (PII) and Protected Health Information (PHI). The Parquet files are not stored in git. You can download them from NVIDIA's [data folder](https://huggingface.co/datasets/nvidia/Nemotron-PII/tree/main/data). The `fine-tuning-files/` directory holds the converted files. |
| [scripts/](scripts/prepare_nemotron_opf.py) | Contains the script that converts Nemotron Parquet files to the OpenAI Privacy Filter (OPF) training format. |
| [data-exploration-nvidia-nemotron-pii.ipynb](../data-exploration-nvidia-nemotron-pii.ipynb) | Notebook for exploring the Nemotron dataset. |

## Preparing JSONL Files

The OPF fine-tuning guide expects each JSON Lines (JSONL) example to include `text` and labeled spans [1]. I used `scripts/prepare_nemotron_opf.py` to read the Nemotron train and test Parquet files, parse each row's `text` and `spans`, and write examples with `text` and a `label` list. Each label includes its category and character start and end offsets. The script also writes `label_space.json` with the entity categories and the required `O` entry first.

I ran the conversion from the project root with:

```bash
uv run --no-sync python data/scripts/prepare_nemotron_opf.py --output-dir data/nvidia-nemotron-pii/fine-tuning-files
```

This produced `train.jsonl`, `test.jsonl`, and `label_space.json`. These files prepare the dataset for OPF fine-tuning. The command does not train a model. The converted JSONL files and `label_space.json` are on my [Hugging Face dataset page](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf).

The local Parquet files contain 100,000 rows in each split. Each UID has one `us` row and one `intl` row with different text, so the conversion keeps both. This differs from the dataset README's stated 50,000 records per split.

## Before and After

**Before conversion: Original Nemotron format**

This simplified training record from the [conversion walkthrough](scripts/explanation-of-prepare-nemotron-to-opf-script.md#before-and-after) shows the parsed `spans` list. Each span uses `label` to name the category.

```json
{
	"text": "Saba's blood type is B positive.",
	"spans": [
		{"label": "first_name", "start": 0, "end": 4},
		{"label": "blood_type", "start": 21, "end": 31}
	]
}
```

**After conversion: OPF format produced by the script**

The list is now called `label`, and each span uses `category`. The text and character offsets stay the same.

```json
{
	"text": "Saba's blood type is B positive.",
	"label": [
		{"category": "first_name", "start": 0, "end": 4},
		{"category": "blood_type", "start": 21, "end": 31}
	]
}
```

The end offset is not included. In both records, `text[0:4]` selects `Saba` and `text[21:31]` selects `B positive` without the period.

## References

[1] OpenAI. (n.d.). *Fine-tuning guide*. GitHub. https://github.com/openai/privacy-filter/blob/main/FINETUNING.md