# Privacy Filter Model Checkpoint Conversion Scripts

The scripts in this folder convert OpenAI Privacy Filter checkpoints between two file formats. A checkpoint is the saved set of numbers, called weights, that makes up a trained model.

## Why Two Formats Exist

The same model can be saved in two layouts.

- **OpenAI Privacy Filter (OPF) format.** The `opf train` command writes a checkpoint in this format. The `opf eval` and `opf redact` commands read it to score the model or redact text [1].
- **Hugging Face Transformers format.** The Transformers library loads models in this format [2].

Both layouts hold the same model. They only differ in how the weights are named, grouped, and stored. This project needs to move in both directions.

- I trained and evaluated my fine-tuned model in OPF format. I converted the checkpoint to Transformers format but have not verified its predictions in Transformers.
- OpenMed published its v2 model only in Transformers format [3]. I converted it to OPF format so I could evaluate it with `opf eval`, the same tool I used for my model.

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

The `convert` step applies those rules to a fine-tuned OPF checkpoint. It writes the Transformers weights and places the configuration and tokenizer files alongside them. When OpenMed v2's reference metadata is available, the script compares tensor names and shapes. This checks the layout, not the predictions. To try a sample prediction, add `--check-transformers` and make sure PyTorch and Transformers are installed.

```bash
python scripts/convert_opf_to_hf.py convert \
  --opf-dir models/opf_pii_phi_fine_tuned/opf-info/ckpt \
  --hf-config models/opf_pii_phi_fine_tuned/hf/config.json \
  --tokenizer-dir models/opf_pii_phi_fine_tuned/hf \
  --out-dir models/opf_pii_phi_fine_tuned/hf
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

To move from opf units to Transformers units, you multiply by the natural log of 2, which is about 0.693. OpenAI's published base model follows this rule, and so does my converted model.

OpenMed v2 does not follow this rule. Its Transformers file still holds the opf base-2 values. Its sinks are within about 0.04 of OpenAI's base-2 values but about 1.3 away from OpenAI's natural log values. This means OpenMed v2 runs with attention sinks that are about 1.44 times too large when it is loaded with Transformers. The option `--sinks-units log2` tells the script to copy these values unchanged, which gives opf the same sink values that OpenMed trained with.

Use the default `--sinks-units ln` for files that follow OpenAI's format. If the script fails on the attention sinks, it suggests trying `log2`.

## How the Scripts Were Checked

These checks were run on November 22, 2026.

- **Earlier fine-tuned model (v1).** I converted its Transformers copy back to OPF format. All 107 weights and the configuration matched the original v1 checkpoint bit for bit. This result applies only to v1.
- **OpenAI's base model.** I converted the published Transformers copy back to opf format. 100 of the 107 weights matched the published opf copy bit for bit. In the other 7 weights, 17 attention sink values differ by the smallest possible step. Two neighboring opf values can turn into the same Transformers value, so the original value cannot be recovered from the Transformers file alone. Both versions produce identical Transformers weights.
- **OpenMed v2.** The converted checkpoint loaded in `opf redact` and correctly labeled the names, date, record number, phone number, and email in the example sentence from its model card [3].
- **A small evaluation of OpenMed v2.** I ran `opf eval` on the first 500 records of the test split as a smoke test. It reached a span F1 score of 0.953 and a span recall of 0.932.

I later evaluated both OPF checkpoints on all 100,000 test records. The [evaluation comparison notebook](../opf-model-eval-comparison.ipynb) shows the results for my current fine-tuned model and OpenMed v2.

## References

[1] OpenAI. (n.d.-a). *openai/privacy-filter* [Source code]. GitHub. https://github.com/openai/privacy-filter

[2] OpenAI. (n.d.-b). *Privacy Filter* [Model]. Hugging Face. https://huggingface.co/openai/privacy-filter

[3] OpenMed. (n.d.). *OpenMed/privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2
