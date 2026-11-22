# How to Convert an opf Checkpoint to Transformers Format

This guide converts a model trained with `opf train` into Hugging Face Transformers format. I used it for my fine-tuned model in `models/opf_pii_phi_v1/`. The script is [convert_opf_to_hf.py](../../scripts/convert_opf_to_hf.py).

Run every command from the root of the repository with the project environment active.

[Back to the overview](README.md)

## What You Start With

- **The opf checkpoint.** This is the folder that `opf train` writes. It holds `model.safetensors` and `config.json`. Mine is `models/opf_pii_phi_v1/opf-info/ckpt/`.
- **A Transformers `config.json` for the model.** It describes the architecture and lists every output label. Mine is `models/opf_pii_phi_v1/hf/config.json`, with the 221 labels of my label space.
- **The tokenizer files.** These are `tokenizer.json` and `tokenizer_config.json`. A tokenizer splits text into the small pieces the model reads. Every Privacy Filter model uses the same tokenizer files.

## 1. Prove the Mapping

The `verify` step works out the conversion rules from OpenAI's base model and saves them to [opf_to_hf_mapping.json](../../scripts/opf_to_hf_mapping.json). The rules are the same for every Privacy Filter model, so this only needs to run once. The mapping file is already in the repository, so you can skip this section unless you want to check it.

If the base model is already in `models/base-privacy-filter/`, point the script at it.

```bash
python scripts/convert_opf_to_hf.py verify \
  --base-hf-dir models/base-privacy-filter \
  --base-opf-dir models/base-privacy-filter/original
```

Without those two options, the script downloads the base model in both formats, which is about 5.6 gigabytes (GB). This is a shortened copy of my output.

```text
Base model: 107 opf tensors, 140 Transformers tensors
Matching every Transformers tensor to its opf source, bit for bit...
Exact matches: 139 of 140
Attention sinks converted from base-2 to natural-log units with rule: ['mul_ln2_f32']
All-zero tensors with no opf source (will be written as zeros): ['score.bias']
VERIFIED: the mapping reproduces OpenAI's Transformers weights exactly. Saved to scripts/opf_to_hf_mapping.json
```

### How to Read the Output

- **107 and 140 tensors.** A tensor is one named block of weights. The Transformers format splits some opf tensors into several pieces, so it has more of them.
- **139 of 140 exact matches.** Every Transformers tensor that has an opf source was reproduced bit for bit.
- **Attention sinks.** Each attention head has one learned number called an attention sink. opf stores it as a base-2 logarithm and Transformers stores it as a natural logarithm. The rule multiplies by the natural log of 2.
- **`score.bias`.** Transformers expects a bias for the output layer, which is a constant added to each output. opf has no such bias, so it is written as zeros.
- **VERIFIED.** The convert step refuses to run unless the mapping file says it was verified.

## 2. Convert the opf Model Checkpoint to HF Transformers

```bash
python scripts/convert_opf_to_hf.py convert \
  --opf-dir models/opf_pii_phi_v1/opf-info/ckpt \
  --hf-config models/opf_pii_phi_v1/hf/config.json \
  --tokenizer-dir models/opf_pii_phi_v1/hf \
  --out-dir models/opf_pii_phi_v1/hf \
  --check-transformers
```

| Option | What it does |
| --- | --- |
| `--opf-dir` | The opf checkpoint to convert |
| `--hf-config` | The Transformers `config.json` to copy into the output |
| `--tokenizer-dir` | The folder that holds the tokenizer files to copy |
| `--out-dir` | Where to write the Transformers model |
| `--check-transformers` | Loads the result with Transformers and labels a sample sentence. This is optional and needs PyTorch and Transformers. |

The conversion took about 24 seconds on my laptop. This is a shortened copy of my output.

```text
Matches OpenMed/privacy-filter-nemotron-v2: same 140 tensor names and shapes.
NOTE: 8 tensors are stored at a different precision than in OpenMed/privacy-filter-nemotron-v2:
  yours F32, reference BF16: ['model.layers.0.self_attn.sinks', 'model.layers.1.self_attn.sinks', 'model.layers.2.self_attn.sinks'] ...
  Your file follows OpenAI's published Transformers format (openai/privacy-filter).
Transformers loaded the model with no missing or unexpected weights.
Sample: Patient Sarah Johnson (DOB 03/15/1985), MRN 4872910, phone 415-555-0123.
  ' Sarah'                 S-first_name
  ' Johnson'               S-last_name
  '03'                     B-date
  ...
  '415'                    B-phone_number
  ...
  '3'                      E-phone_number

CONVERTED: all checks passed.
```

### How to Read the Output

- **Matches OpenMed v2.** The script compares tensor names and shapes with OpenMed v2, which has the same architecture and the same 221 labels. A match means the file has the layout Transformers expects.
- **Different precision note.** F32 means 32-bit floating point numbers and BF16 means a 16-bit format. My file keeps the attention sinks in F32, exactly like OpenAI's published file. OpenMed stores them in BF16. This note is expected and is not a problem.
- **Sample sentence.** Each line shows one piece of text and the label the model gave it. The labels use Begin (B), Inside (I), End (E), and Single (S) tags. This check picks the single most likely label for each piece, so a few labels can look messy. Full decoding cleans those up.

## 3. Check the Result

The strongest check is a round trip. Convert the new Transformers files back to opf format and compare them with the original checkpoint.

```bash
python scripts/convert_hf_to_opf.py \
  --hf-dir models/opf_pii_phi_v1/hf \
  --out-dir /tmp/opf_roundtrip \
  --expect-opf-dir models/opf_pii_phi_v1/opf-info/ckpt
```

My output ended with these lines.

```text
Bit-for-bit equal to models/opf_pii_phi_v1/opf-info/ckpt: 107 of 107 tensors
config.json matches the expected config exactly.

CONVERTED: all checks passed.
```

Every weight survived the trip in both directions without a single bit changing. Delete `/tmp/opf_roundtrip` afterward, since it is a 2.8 GB copy.
