# Data

This directory holds the conversion script, its documentation, and the label list for the project's synthetic data. The data files themselves are too large for git. They are on Hugging Face instead.

## Files in This Repository

| Path | Description |
| --- | --- |
| [nvidia-nemotron-pii/README.md](nvidia-nemotron-pii/README.md) | NVIDIA's dataset card for Nemotron-PII, which has text and span annotations for personally identifiable information (PII) and protected health information (PHI) |
| [nvidia-nemotron-pii/cc-by-4.0.md](nvidia-nemotron-pii/cc-by-4.0.md) | The CC BY 4.0 license for NVIDIA's dataset |
| [nvidia-nemotron-pii/fine-tuning-files/label_space.json](nvidia-nemotron-pii/fine-tuning-files/label_space.json) | The 55 entity categories, with `O` first |
| [scripts/prepare_nemotron_opf.py](scripts/prepare_nemotron_opf.py) | The script that converts the Nemotron Parquet files to the OpenAI Privacy Filter (OPF) training format |
| [scripts/explanation-of-prepare-nemotron-to-opf-script.md](scripts/explanation-of-prepare-nemotron-to-opf-script.md) | A walkthrough of how the conversion script works |
| [data-exploration-nvidia-nemotron-pii.ipynb](../data-exploration-nvidia-nemotron-pii.ipynb) | A notebook at the repository root for exploring the Nemotron dataset |

## Data Files on Hugging Face

These files are not stored in git. The local path column shows where the conversion script reads and writes them on my computer.

| File | Local path | Description |
| --- | --- | --- |
| [train-00000-of-00001.parquet](https://huggingface.co/datasets/nvidia/Nemotron-PII/blob/main/data/train-00000-of-00001.parquet) | `data/nvidia-nemotron-pii/` | NVIDIA's original training split |
| [test-00000-of-00001.parquet](https://huggingface.co/datasets/nvidia/Nemotron-PII/blob/main/data/test-00000-of-00001.parquet) | `data/nvidia-nemotron-pii/` | NVIDIA's original test split |
| [train.jsonl](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/train.jsonl) | `data/nvidia-nemotron-pii/fine-tuning-files/` | My converted training split |
| [test.jsonl](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/test.jsonl) | `data/nvidia-nemotron-pii/fine-tuning-files/` | My converted test split |

## Preparing JSONL Files

The OPF fine-tuning guide expects each JSON Lines (JSONL) example to include `text` and labeled spans [1]. I used `scripts/prepare_nemotron_opf.py` to read the Nemotron train and test Parquet files, parse each row's `text` and `spans`, and write examples with `text` and a `label` list. Each label includes its category and character start and end offsets. The script also writes `label_space.json` with the entity categories and the required `O` entry first.

I ran the conversion from the project root with:

```bash
uv run --no-sync python data/scripts/prepare_nemotron_opf.py --output-dir data/nvidia-nemotron-pii/fine-tuning-files
```

This produced `train.jsonl`, `test.jsonl`, and `label_space.json`. These files prepare the dataset for OPF fine-tuning. The command does not train a model. I published all three on my [Hugging Face dataset page](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf).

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