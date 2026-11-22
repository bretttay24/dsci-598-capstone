# Privacy Filter Model Checkpoint Conversion Scripts

The scripts in this folder convert OpenAI Privacy Filter checkpoints between two file formats. A checkpoint is the saved set of numbers, called weights, that makes up a trained model.

## Why Two Formats Exist

The same model can be saved in two layouts.

- **opf format.** This is the format used by OpenAI's `opf` command line tool [1]. The commands `opf train`, `opf eval`, and `opf redact` all read and write this format.
- **Hugging Face Transformers format.** This is the format used by the Transformers library and the Hugging Face model hub [2]. Most other tools, including Presidio, expect this format.

Both layouts hold the same model. They only differ in how the weights are named, grouped, and stored. This project needs to move in both directions.

- Our fine-tuned model was trained with `opf train`, so it starts in opf format. Converting it to Transformers format lets us share it on Hugging Face and use it with other tools.
- The OpenMed v2 model that we compare against is published only in Transformers format [3]. Converting it to opf format lets us evaluate it with `opf eval`, the same tool we used for our own model.

## Files

| Path | Description |
| --- | --- |
| [convert_opf_to_hf.py](convert_opf_to_hf.py) | Converts an opf checkpoint to Transformers format. |
| [convert_hf_to_opf.py](convert_hf_to_opf.py) | Converts a Transformers checkpoint back to opf format. |
| [opf_to_hf_mapping.json](opf_to_hf_mapping.json) | The proven rules that describe how each opf weight becomes a Transformers weight. Both scripts use it. |

## Converting opf to Transformers

The script `convert_opf_to_hf.py` works in two steps.

The `verify` step learns the conversion rules. OpenAI publishes its base model in both formats in the same Hugging Face repository [2]. The script downloads both copies, which is about 5.6 GB. It then searches for the rule that turns each opf weight into the matching Transformers weight. A rule is only accepted if it reproduces the published weight exactly, bit for bit. The proven rules are saved to `opf_to_hf_mapping.json`.

```bash
python scripts/convert_opf_to_hf.py verify
```

The `convert` step applies those rules to a fine-tuned opf checkpoint. It writes a new `model.safetensors` file in Transformers format. It also copies in the Transformers `config.json` and the tokenizer files. As a check, it compares the tensor names and shapes against OpenMed v2, which has the same architecture and the same 221 labels.

```bash
python scripts/convert_opf_to_hf.py convert \
  --opf-dir models/opf_pii_phi_v1/opf-info/ckpt \
  --hf-config models/opf_pii_phi_v1/hf/config.json \
  --tokenizer-dir models/opf_pii_phi_v1/hf \
  --out-dir models/opf_pii_phi_v1/hf
```

The conversion never changes a weight's value except where the two formats use different units. The main changes are listed below.

- Weights are renamed to the names Transformers expects.
- One combined attention weight in opf is split into three separate weights in Transformers.
- The attention sinks are rescaled. This is explained in the next section.
- Transformers expects a bias for the output layer. A bias is a constant added to each output. opf has no such bias, so the script writes it as all zeros.

## Converting Transformers to opf

The script `convert_hf_to_opf.py` runs the conversion in reverse. It does not learn new rules. Instead it undoes the proven rules in `opf_to_hf_mapping.json`.

Before it writes anything, the script runs every rebuilt weight forward through the original rules again. Each one must reproduce the input Transformers weight exactly. If any weight fails this check, the script stops. It also stops if the output layer bias holds any value other than zero, because opf has no place to store it.

```bash
python scripts/convert_hf_to_opf.py \
  --hf-dir models/privacy-filter-nemotron-v2/hf \
  --out-dir models/privacy-filter-nemotron-v2/opf-info/ckpt \
  --sinks-units log2
```

The option `--expect-opf-dir` compares the output with a known opf copy of the same model. This is useful for testing the script on a model that already exists in both formats.

### Attention Sinks and the `--sinks-units` Option

Each attention head in the model has one learned number called an attention sink. It acts like an extra slot that can absorb attention when no word in the text is a good match.

The two formats store this number in different units.

- opf stores it as a base-2 logarithm and converts it while the model runs [1].
- Transformers stores it as a natural logarithm and uses it directly.

To move from opf units to Transformers units, you multiply by the natural log of 2, which is about 0.693. OpenAI's published base model follows this rule, and so does our converted model.

OpenMed v2 does not follow this rule. Its Transformers file still holds the opf base-2 values. Its sinks are within about 0.04 of OpenAI's base-2 values but about 1.3 away from OpenAI's natural log values. This means OpenMed v2 runs with attention sinks that are about 1.44 times too large when it is loaded with Transformers. The option `--sinks-units log2` tells the script to copy these values unchanged, which gives opf the same sink values that OpenMed trained with.

Use the default `--sinks-units ln` for files that follow OpenAI's format. If the script fails on the attention sinks, it suggests trying `log2`.

## How the Scripts Were Checked

These checks were run on November 22, 2026.

- **Our fine-tuned model.** We converted the Transformers copy back to opf format. All 107 weights and the `config.json` matched the original `opf train` checkpoint bit for bit.
- **OpenAI's base model.** We converted the published Transformers copy back to opf format. 100 of the 107 weights matched the published opf copy bit for bit. In the other 7 weights, 17 attention sink values differ by the smallest possible step. Two neighboring opf values can turn into the same Transformers value, so the original value cannot be recovered from the Transformers file alone. Both versions produce identical Transformers weights.
- **OpenMed v2.** The converted checkpoint loaded in `opf redact` and correctly labeled the names, date, record number, phone number, and email in the example sentence from its model card [3].
- **A small evaluation of OpenMed v2.** We ran `opf eval` on the first 500 records of the test split. It reached a span F1 score of 0.953 and a span recall of 0.932. This shows the conversion works. It is not a full comparison with our model, which was evaluated on all 100,000 test records.

## References

[1] OpenAI. (n.d.-a). *openai/privacy-filter* [Source code]. GitHub. https://github.com/openai/privacy-filter

[2] OpenAI. (n.d.-b). *Privacy Filter* [Model]. Hugging Face. https://huggingface.co/openai/privacy-filter

[3] OpenMed. (n.d.). *OpenMed/privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2
