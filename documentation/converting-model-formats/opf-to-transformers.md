# How to Convert an opf Checkpoint to Transformers Format

I used [convert_opf_to_hf.py](../../scripts/convert_opf_to_hf.py) to convert my fine-tuned OpenAI Privacy Filter (OPF) checkpoint to Hugging Face Transformers format. I have not verified predictions from this export in Transformers. I evaluated the OPF checkpoint.

Run every command from the root of the repository with the project environment active.

[Back to the overview](README.md)

## What You Start With

- **The OPF checkpoint.** This is the folder that `opf train` writes. It holds `model.safetensors` and the [checkpoint configuration](../../models/opf_pii_phi_fine_tuned/opf-info/ckpt/config.json).
- **The Transformers configuration.** My [configuration file](../../models/opf_pii_phi_fine_tuned/hf/config.json) describes the architecture and lists all 221 output labels.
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
  --opf-dir models/opf_pii_phi_fine_tuned/opf-info/ckpt \
  --hf-config models/opf_pii_phi_fine_tuned/hf/config.json \
  --tokenizer-dir models/opf_pii_phi_fine_tuned/hf \
  --out-dir models/opf_pii_phi_fine_tuned/hf
```

| Option | What it does |
| --- | --- |
| `--opf-dir` | The opf checkpoint to convert |
| `--hf-config` | The Transformers `config.json` to copy into the output |
| `--tokenizer-dir` | The folder that holds the tokenizer files to copy |
| `--out-dir` | Where to write the Transformers model |
| `--check-transformers` | Loads the result with Transformers and labels a sample sentence. This is optional and needs PyTorch and Transformers. |

To try a sample prediction, add `--check-transformers` to the conversion command. This checks that the export loads and labels one sentence. It does not show whether Transformers reproduces the OPF evaluation scores.

## 3. Check the Result

To check whether conversion preserves the weights, convert the Transformers files back to OPF format and compare them with the original checkpoint.

```bash
python scripts/convert_hf_to_opf.py \
  --hf-dir models/opf_pii_phi_fine_tuned/hf \
  --out-dir /tmp/opf_roundtrip \
  --expect-opf-dir models/opf_pii_phi_fine_tuned/opf-info/ckpt
```

A successful check reports that all 107 tensors and the configuration match the original OPF checkpoint. This tests the saved weights, not the predictions made by Transformers. The temporary checkpoint uses about 2.8 GB.
