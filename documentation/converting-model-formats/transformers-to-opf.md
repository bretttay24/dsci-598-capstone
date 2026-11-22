# How to Convert a Transformers Checkpoint to opf Format

This guide converts a model published in Hugging Face Transformers format into opf format, so `opf eval` can score it. I used it for OpenMed v2, which is only published in Transformers format [3]. The script is [convert_hf_to_opf.py](../../scripts/convert_hf_to_opf.py).

Run every command from the root of the repository with the project environment active.

[Back to the overview](README.md)

## 1. Download the Transformers Files

Download the model from Hugging Face into the model's `hf/` folder.

```bash
hf download OpenMed/privacy-filter-nemotron-v2 \
  --local-dir models/privacy-filter-nemotron-v2/hf
```

The weights file is about 2.8 gigabytes (GB). The script needs `model.safetensors` and `config.json` from this folder.

## 2. Find the Attention Sink Units

Each attention head in the model has one learned number called an attention sink. The two formats store this number in different units.

- **opf format uses base-2 logarithms.** The opf code converts the value while the model runs [1].
- **Transformers format uses natural logarithms.** The Transformers library uses the value directly.

OpenAI's Hugging Face repository shows both [2]. Its opf copy in the `original/` folder stores base-2 values. Its Transformers copy at the top of the repository stores the same sinks converted to natural logarithms.

Some Transformers files skip that conversion and copy the base-2 values straight from opf. OpenMed v2 is one of them. The script cannot detect this by itself, so the option `--sinks-units` tells it which units the Transformers file uses.

| Value | Units in the Transformers file | Example |
| --- | --- | --- |
| `ln` | Natural logarithms, converted the way OpenAI does it. This is the default. | OpenAI's base model and my fine-tuned model |
| `log2` | Base-2 logarithms, copied from opf without converting | OpenMed v2 |

Start with the default. If the units are wrong, the script stops before writing anything and suggests the other option. This is what it printed for OpenMed v2.

```text
FAILED: No opf value reproduces ['model.layers.0.self_attn.sinks'] exactly, so block.0.attn.sinks cannot be rebuilt
The sinks may be stored in opf's base-2 units instead of natural-log units. Compare them with OpenAI's base sinks, and if they match the base-2 values, rerun with --sinks-units log2.
```

I compared OpenMed's sinks with both copies of OpenAI's base model. They were within about 0.04 of the base-2 values in the opf copy and about 1.3 away from the natural log values in the Transformers copy, so `log2` was the right choice.

> [!NOTE]
> This also means OpenMed v2 runs with attention sinks that are about 1.44 times too large when it is loaded with the Transformers library. The opf copy made here uses the values OpenMed trained with.

## 3. Convert the Checkpoint

```bash
python scripts/convert_hf_to_opf.py \
  --hf-dir models/privacy-filter-nemotron-v2/hf \
  --out-dir models/privacy-filter-nemotron-v2/opf-info/ckpt \
  --sinks-units log2
```

| Option | What it does |
| --- | --- |
| `--hf-dir` | The folder with the Transformers `model.safetensors` and `config.json` |
| `--out-dir` | Where to write the opf checkpoint |
| `--sinks-units` | The units of the attention sinks, as explained in section 2 |
| `--expect-opf-dir` | Optional. Compares the result with a known opf copy of the same model. The [round trip check](opf-to-transformers.md#3-check-the-result) uses it. |

This is my output.

```text
Transformers checkpoint: 140 tensors, {'BF16': 140}
Tensors with no opf counterpart are all zeros and are dropped: ['score.bias']
Rebuilding 107 opf tensors and checking each against the forward mapping...
Every opf tensor converts forward to the input Transformers tensors bit for bit. dtypes: {'BF16': 107}
Writing 107 tensors to models/privacy-filter-nemotron-v2/opf-info/ckpt/model.safetensors...
Wrote models/privacy-filter-nemotron-v2/opf-info/ckpt/config.json (category_version=nemotron_fine_v1, 221 BIOES classes)

CONVERTED: all checks passed.
```

### How to Read the Output

- **`score.bias` dropped.** Transformers has a bias for the output layer, which is a constant added to each output. opf has no such bias. The script only drops it when every value is zero. Otherwise it stops, because dropping it would change the model's predictions.
- **Converts forward bit for bit.** After rebuilding the 107 opf tensors, the script ran them back through the proven conversion rules. The result matched every tensor in OpenMed's file exactly.
- **BF16.** This is a 16-bit number format. `opf train` also saves its checkpoints in BF16.
- **`config.json`.** The script builds the opf config from OpenAI's base opf config and takes the label list from the Transformers config. OpenMed v2 has 221 output classes. Each of its 55 categories gets a Begin, Inside, End, and Single tag, and one more tag marks text outside any category. This tag scheme is called BIOES.

## 4. Smoke Test with `opf redact`

A smoke test is a quick run that checks the model works before a long job. This uses the example sentence from the OpenMed model card [3].

```bash
opf redact --checkpoint models/privacy-filter-nemotron-v2/opf-info/ckpt --device cpu \
  "Patient Sarah Johnson (DOB 03/15/1985), MRN 4872910, phone 415-555-0123, email sarah.johnson@example.com."
```

```text
Patient <FIRST_NAME> <LAST_NAME> (DOB <DATE>), MRN <MEDICAL_RECORD_NUMBER>, phone <PHONE_NUMBER>, email <EMAIL>.
```

Every piece of personal information was found and replaced with its label.

## 5. Run a Small Evaluation

Before paying for a full evaluation on a rented cloud graphics processing unit (GPU), score the model on a small slice of the test file. The option `--max-examples` limits how many records are read.

```bash
opf eval data/nvidia-nemotron-pii/fine-tuning-files/test.jsonl \
  --checkpoint models/privacy-filter-nemotron-v2/opf-info/ckpt \
  --device cuda \
  --max-examples 500 \
  --metrics-out /tmp/openmed_eval_500.json
```

This is part of my output. It took about 40 seconds on my laptop GPU.

```text
detection.span.precision  0.9746
detection.span.recall     0.9317
detection.span.f1         0.9527
```

### How to Read the Output

- **Span scores.** A span is one stretch of text that holds a piece of personal information. Precision is the share of predicted spans that were correct. Recall is the share of true spans that the model found. F1 combines the two into one number.
- **This is only a sanity check.** Scores around 0.95 show the converted model works. A broken conversion would score far lower. These 500 records are not a fair comparison with a model scored on the full 100,000-record test file.

## References

[1] OpenAI. (n.d.-a). *OpenAI Privacy Filter* [Computer software]. GitHub. https://github.com/openai/privacy-filter

[2] OpenAI. (n.d.-b). *Privacy Filter* [Model]. Hugging Face. https://huggingface.co/openai/privacy-filter

[3] OpenMed. (n.d.). *privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2
