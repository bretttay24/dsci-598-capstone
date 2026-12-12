## Technical Challenge: Converting OpenMed's Model

**Challenge.** I wanted to score my fine-tuned model and OpenMed v2 with the same tool and the same scoring rules. OpenAI's `opf eval` command only reads OpenAI Privacy Filter (OPF) format, but OpenMed publishes its model only in Hugging Face Transformers format. Both formats hold the same weights, but they name, group, and store them differently. OpenMed's file also stores one small group of weights, called attention sinks, in different units than Transformers normally expects.

**Resolution.** I used AI to help me write a conversion script. To keep the conversion exact, the rules come from OpenAI's base model, which is published in both formats. A rule is only kept if it reproduces OpenAI's file bit for bit. The script rebuilds each OPF weight from OpenMed's file and checks that it converts back to the original exactly before writing anything. An option tells the script which units the attention sinks use. Before the full evaluation, I checked the converted model on OpenMed's example sentence and on 500 test records.

| Path | Description |
| --- | --- |
| [Converting model formats](../converting-model-formats/README.md) | Why the project needs both formats and how the conversion stays exact |
| [Transformers to OPF guide](../converting-model-formats/transformers-to-opf.md) | The steps I followed to convert OpenMed v2, including the attention sink units |
| [convert_hf_to_opf.py](../../scripts/convert_hf_to_opf.py) | The script that converts a Transformers checkpoint to OPF format |
| [Script notes](../../scripts/README.md) | Technical notes on the conversion scripts and how I checked them |
| [Evaluation comparison notebook](../../opf-model-eval-comparison.ipynb) | Results for both models on the same 100,000 test records |
