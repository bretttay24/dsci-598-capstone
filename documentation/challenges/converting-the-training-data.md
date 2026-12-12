# Technical Challenge: Converting the Training Data

**Challenge.** NVIDIA publishes Nemotron-PII as Parquet files, but OpenAI Privacy Filter (OPF) trains and evaluates on JSON Lines (JSONL) files, which store one record per line [1, 2]. The two formats also name their fields differently. Nemotron-PII calls the list of entities `spans` and names each entity's type `label`. OPF expects that list to be called `label` and each type to be called `category`.

**Resolution.** I used AI to help me write a conversion script that reads each Parquet record and writes it as one line of JSONL. It keeps the document text and the `start` and `end` position of every entity. It renames the fields and leaves out the columns OPF does not use, such as `uid` and `locale`. It also checks every span and stops if a position falls outside the text. All 200,000 records passed. I published the converted files on Hugging Face.

Here is a short example record before and after conversion.

**Before, in Nemotron-PII**

```json
{
  "text": "Contact George Henry at george.henry@example.com.",
  "spans": [
    {"label": "first_name", "start": 8, "end": 14},
    {"label": "last_name", "start": 15, "end": 20},
    {"label": "email", "start": 24, "end": 48}
  ]
}
```

**After, in OPF format**

```json
{
  "text": "Contact George Henry at george.henry@example.com.",
  "label": [
    {"category": "first_name", "start": 8, "end": 14},
    {"category": "last_name", "start": 15, "end": 20},
    {"category": "email", "start": 24, "end": 48}
  ]
}
```

The positions do not change. Characters 8 to 14 are still `George`, and characters 24 to 48 are still the email address.

| Path | Description |
| --- | --- |
| [prepare_nemotron_opf.py](../../data/scripts/prepare_nemotron_opf.py) | The converter script |
| [Converter walkthrough](../../data/scripts/explanation-of-prepare-nemotron-to-opf-script.md) | How the converter works, step by step |
| [Data overview](../../data/README.md) | The command I ran and the files it produced |
| [train.jsonl](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/train.jsonl) | My converted training file on Hugging Face |
| [test.jsonl](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/test.jsonl) | My converted test file on Hugging Face |
| [label_space.json](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/label_space.json) | The 55 categories, plus `O`, in the order OPF expects |
| [NVIDIA's Parquet files](https://huggingface.co/datasets/nvidia/Nemotron-PII/tree/main/data) | The original train and test files |

## References

[1] NVIDIA. (n.d.). *Nemotron-PII* [Data set]. Hugging Face. https://huggingface.co/datasets/nvidia/Nemotron-PII

[2] OpenAI. (n.d.). *Fine-tuning guide*. GitHub. https://github.com/openai/privacy-filter/blob/main/FINETUNING.md
