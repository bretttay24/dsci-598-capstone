# How the Nemotron-to-OPF Converter Works

The [prepare_nemotron_opf.py script](prepare_nemotron_opf.py) changes how the dataset is stored, not what its text says. It reads text and annotated spans from Parquet files and writes them in the format OpenAI Privacy Filter (OPF) expects for training. It also creates a file listing the entity categories. It does not train the model. [3]

Nemotron-PII contains synthetic text labeled for personally identifiable information (PII) and protected health information (PHI). These are not real personal or health records. [1]

## Files Involved

| Path | Description |
| --- | --- |
| [prepare_nemotron_opf.py](prepare_nemotron_opf.py) | Converts the source records and builds the category list. |
| [../nvidia-nemotron-pii/README.md](../nvidia-nemotron-pii/README.md) | Describes the source dataset and its fields. |
| [train.jsonl](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/train.jsonl) | Converted records from the source train split, published on my Hugging Face dataset page. |
| [test.jsonl](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/test.jsonl) | Converted records from the source test split, published on my Hugging Face dataset page. |
| [../nvidia-nemotron-pii/fine-tuning-files/label_space.json](../nvidia-nemotron-pii/fine-tuning-files/label_space.json) | The ordered list of categories found in both splits combined. |

The local source files are listed below. The script can also read multiple matching files for each split.

```text
data/nvidia-nemotron-pii/train-00000-of-00001.parquet
data/nvidia-nemotron-pii/test-00000-of-00001.parquet
```

## Functions in the Script

The script separates reading, conversion, and writing into small functions. [3]

| Function | What it does |
| --- | --- |
| `_build_parser` | Defines the input and output directory options and their defaults. |
| `_parquet_records` | Reads the `text` and `spans` columns and yields records in batches. |
| `_parse_spans` | Turns a string span list into a Python list, or accepts an existing list. |
| `_convert_record` | Checks one record, renames its annotation fields, and returns its category set. |
| `_convert_split` | Converts all matching files for one split and writes that split's JSONL file. |
| `main` | Resolves the directories, converts train and test, writes the combined label space, and prints counts and any test-only category warning. |

## What Is a Span?

A span marks a piece of text by its character positions. Here is the full sentence from line 74,950 of [train.jsonl](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/train.jsonl).

> Saba's blood type is B positive.

This sentence has two annotated spans. Positions count from zero. `start` is the first character to include. `end` is where to stop.

```python
text = "Saba's blood type is B positive."
text[0:4]    # "Saba" (first_name)
text[21:31]  # "B positive" (blood_type)
```

The name stops before the apostrophe at position `4`. The blood type starts at `B` and includes the space between the two words. It stops before the period at position `31`. The converter keeps these positions and category names. Within each span, it changes the field name from `label` to `category`. [3]

## What the Script Extracts

Parquet stores records in columns. `_parquet_records` requires the `text` and `spans` columns and reads only those two columns, in batches of 1,000 records. Other source columns, such as `uid`, `domain`, `locale`, and `text_tagged`, are not copied into the output. [3]

The source `spans` value can be a list or a string containing a Python list literal. `_parse_spans` uses `ast.literal_eval` for the string form. A missing span value represented by `None` becomes an empty list.

The converter keeps the original document text. It does not mask names, lowercase the document, change category names, or calculate new span offsets.

## Before and After

Nemotron uses `spans` for the list of annotations and `label` for each annotation's entity name. This simplified example shows those fields after reading and parsing a Parquet record.

```json
{
  "text": "Saba's blood type is B positive.",
  "spans": [
    {"label": "first_name", "start": 0, "end": 4},
    {"label": "blood_type", "start": 21, "end": 31}
  ]
}
```

The OPF JSONL format used here expects `label` for the annotation list and `category` for each entity name. `_convert_record` renames the fields to match that format. [3]

```json
{
  "text": "Saba's blood type is B positive.",
  "label": [
    {"category": "first_name", "start": 0, "end": 4},
    {"category": "blood_type", "start": 21, "end": 31}
  ]
}
```

The two field-name changes are shown below.

| Nemotron field | OPF JSONL field | Meaning |
| --- | --- | --- |
| Record-level `spans` | Record-level `label` | The list of entity annotations. |
| Each span's `label` | Each span's `category` | The unchanged entity name, such as `first_name` or `blood_type`. |

Both formats mark `Saba` as `first_name` at `[0, 4)` and `B positive` as `blood_type` at `[21, 31)`. Neither the document text nor the positions change.

Some source annotations also include their own `text` field, such as `"B positive"`. The script checks that value against the document slice, ignoring capitalization differences, but leaves it out of the output. OPF can find the annotated text using the document and offsets.

## How JSONL Stores the Records

JavaScript Object Notation Lines (JSONL) stores one complete JSON object on each physical line. The formatted example above is easier to read, but the actual output record occupies one line.

```jsonl
{"text": "Saba's blood type is B positive.", "label": [{"category": "first_name", "start": 0, "end": 4}, {"category": "blood_type", "start": 21, "end": 31}]}
{"text": "No identifiers here.", "label": []}
```

There is no enclosing list around the file and no comma between records. Each record can contain many spans. An empty annotation list means that the record has no labeled entities.

The script writes UTF-8 text with `json.dumps(..., ensure_ascii=False)`. Newlines within a document are escaped as `\n` in the JSON string, so they do not split that record across physical lines. [3]

For each split, `_convert_split` finds matching Parquet files, sorts their paths, and preserves the record order within those files. It does not shuffle, deduplicate, or move records between train and test. It first writes a temporary file, then replaces that split's output after conversion succeeds. The train, test, and label-space files are not updated as one all-or-nothing operation.

## Checks the Converter Performs

The converter rejects a record when a required value is invalid. [3]

- The document must be a string.
- The parsed spans must be a list, and each span must be an object.
- Each category must be a nonempty string.
- Start and end must be integers, not Boolean values.
- Each span must satisfy `0 <= start < end <= len(text)`.
- When a span has a string `text` field, that value must match the document slice after case folding.

Case folding allows differences in capitalization. For example, an annotated substring of `"JOHN"` can match `"John"` in the document. The script still preserves the document's original capitalization and offsets.

These checks do not prove that a category is semantically correct. They also do not detect overlapping spans, missing annotations, or duplicate records.

## How the Category List Is Created

The script collects every distinct category found in train and test, combines the two sets, sorts the names alphabetically, and puts `O` first. `O` means a token is outside an entity. It is not an extra source annotation around the unlabeled parts of each document. [3]

For a small imaginary dataset containing only names and email addresses, the label-space file would look like this.

```json
{
  "category_version": "nemotron_v1",
  "span_class_names": ["O", "email", "first_name"]
}
```

The actual local label file has 55 entity categories plus `O`, for 56 span-class entries. The review found all 55 categories in both train and test. The script warns if a category occurs only in test, but it still includes that category in the file.

The saved label file was manually renamed to use `category_version = "opf_pii_phi_v1"`. OPF accepts this custom version name. It does not change the category list or offsets. The current script still writes `"nemotron_v1"`, so regenerating the label file would undo that metadata rename. [2, 3]

## Overlapping Spans Stay in the Output

Two annotations overlap when they cover some of the same characters. This actual example occurs on line 20,283 of the reviewed local training JSONL file.

```text
Text:  New York City
       [------]       state = "New York"
       [-----------]  city  = "New York City"
```

The positions below refer to the full document, not to the shortened diagram.

| Category | Start | End | Document slice | Converter action |
| --- | --- | --- | --- | --- |
| `state` | 1309 | 1317 | `New York` | Keep this annotation. |
| `city` | 1309 | 1322 | `New York City` | Keep this annotation. |

The converter preserves both annotations in JSONL. It does not choose between `state` and `city`, remove the shorter span, or change either span's offsets. [3]

OPF later handles overlaps when it creates token labels. That is separate from this script's conversion work. [2]

## What the Script Does Not Do

- It does not mask or rewrite the document text.
- It does not correct category names, fill in missing annotations, or resolve overlaps.
- It does not shuffle, deduplicate, or create new dataset splits.
- It does not tokenize documents or create Begin, Inside, Outside, End, and Single (BIOES) tags. OPF creates those tags later. [2]
- It does not load model weights, train a model, or calculate evaluation scores.

## Running the Converter

Run the command from the repository root with the project's Python environment active. The converter requires PyArrow.

The conversion command below writes to the directory used for the reviewed outputs. It would replace those generated files and reset the category-version string to `nemotron_v1`. It is shown for reference and was not run while writing this guide.

```bash
python data/scripts/prepare_nemotron_opf.py \
  --input-dir data/nvidia-nemotron-pii \
  --output-dir data/nvidia-nemotron-pii/fine-tuning-files
```

Without `--output-dir`, the current script writes to `data/nvidia-nemotron-pii/opf-jsonl`, not the reviewed `fine-tuning-files` directory. [3]

When conversion succeeds, the script prints the number of records written for each split and the number of entity categories written to the label-space file. It also prints a warning if any categories appear only in test. [3]

## References

[1] NVIDIA. (n.d.). *Nemotron-PII* [Data set]. Hugging Face. https://huggingface.co/datasets/nvidia/Nemotron-PII

[2] OpenAI. (n.d.). *privacy-filter* [Source code]. GitHub. https://github.com/openai/privacy-filter

[3] *prepare_nemotron_opf.py* [Source code]. (n.d.). [Local conversion script](prepare_nemotron_opf.py).