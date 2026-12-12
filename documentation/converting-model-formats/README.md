# Converting Between Model Formats

The OpenAI Privacy Filter model can be saved in two different file formats. This folder explains why the project needs both formats and how to convert a model from one to the other.

## One Model, Two Formats

A checkpoint is the saved set of numbers, called weights, that makes up a trained model. The same checkpoint can be stored in two layouts.

- **opf format.** OpenAI's `opf` command line tool reads and writes this format [1]. The commands `opf train`, `opf eval`, and `opf redact` all use it.
- **Transformers format.** The Hugging Face Transformers library and the Hugging Face model hub use this format [2]. Most other machine learning tools expect it.

Both formats hold exactly the same numbers. They differ in how the weights are named and grouped. One small group of weights, called attention sinks, is also stored in different units. The how-to guides explain this where it matters.

## Why the Project Converts in Both Directions

The project compares two models on the same test data, and each one starts in a different format.

- **My fine-tuned model started in OPF format.** I trained it with `opf train`, as described in the [Runpod training guide](../opf-model-training-with-runpod/README.md). I converted the checkpoint to Transformers format but have not verified its predictions there. My reported test scores come from OPF.
- **OpenMed v2 starts in Transformers format.** OpenMed publishes its model only in that format [3]. Converting it to opf format lets me score it with `opf eval`, the same tool and the same scoring rules I used for my own model. That keeps the comparison fair.

## How the Conversion Stays Exact

OpenAI publishes its base model in both formats in the same Hugging Face repository [2]. Having one model in both formats makes it possible to work out the exact rule that turns each opf weight into its Transformers weight. A rule is only kept if it reproduces OpenAI's published file bit for bit. The proven rules are saved in one mapping file that both conversion scripts share.

The forward script applies the rules. The reverse script undoes them and then runs the rules forward again to confirm that it gets back the exact file it started from.

## Where the Models Live

This is how I set up the models on my computer. Each model folder keeps its two formats side by side.

```text
models/
├── base-privacy-filter/          <- OpenAI's base model, used to prove the mapping
│   ├── model.safetensors         <- Transformers format
│   └── original/                 <- opf format
├── opf_pii_phi_fine_tuned/       <- my fine-tuned model
│   ├── hf/                       <- Transformers format
│   └── opf-info/ckpt/            <- opf format
└── privacy-filter-nemotron-v2/   <- OpenMed v2
    ├── hf/                       <- Transformers format
    └── opf-info/ckpt/            <- opf format
```

The weight files, named `model.safetensors`, are about 2.8 gigabytes (GB) each. That is too large to store in this GitHub repository, so these folders on GitHub hold only smaller files, such as configuration files, tokenizers, and evaluation results. The full models are on Hugging Face.

| Hugging Face page | Local folder | Description |
| --- | --- | --- |
| [openai/privacy-filter](https://huggingface.co/openai/privacy-filter) | `models/base-privacy-filter/` | OpenAI's base model. The Transformers files are at the top level, and the opf files are in the [original/](https://huggingface.co/openai/privacy-filter/tree/main/original) folder [2]. |
| [bretttay24/opf_pii_phi](https://huggingface.co/bretttay24/opf_pii_phi) | `models/opf_pii_phi_fine_tuned/` | My fine-tuned model. The [opf checkpoint](https://huggingface.co/bretttay24/opf_pii_phi/blob/main/model.safetensors) is at the top level, and the [Transformers export](https://huggingface.co/bretttay24/opf_pii_phi/tree/main/transformers) is in the `transformers/` folder. |
| [OpenMed/privacy-filter-nemotron-v2](https://huggingface.co/OpenMed/privacy-filter-nemotron-v2) | `models/privacy-filter-nemotron-v2/` | OpenMed's model, published only in Transformers format [3]. I did not publish my converted opf copy. |

I have not scored either model in Transformers format, neither my export nor OpenMed's published model. All my reported scores come from the opf checkpoints.

## How-To Guides

| Path | Description |
| --- | --- |
| [opf-to-transformers.md](opf-to-transformers.md) | Convert a checkpoint from `opf train` to Transformers format |
| [transformers-to-opf.md](transformers-to-opf.md) | Convert a Transformers checkpoint, such as OpenMed v2, to opf format so `opf eval` can score it |

## Related Files

| Path | Description |
| --- | --- |
| [convert_opf_to_hf.py](../../scripts/convert_opf_to_hf.py) | Proves the mapping and converts opf checkpoints to Transformers format |
| [convert_hf_to_opf.py](../../scripts/convert_hf_to_opf.py) | Converts Transformers checkpoints back to opf format |
| [opf_to_hf_mapping.json](../../scripts/opf_to_hf_mapping.json) | The proven conversion rules that both scripts use |
| [scripts/README.md](../../scripts/README.md) | Technical notes on the scripts and how they were tested |

## What You Need

- The project's Python environment in `.venv`. It has NumPy and `huggingface_hub`, which both scripts need, plus PyTorch, Transformers, and `opf` for the optional checks.
- OpenAI's base model in `models/base-privacy-filter/`. The forward script can download it for you.
- A terminal open at the root of the repository. The scripts look for their default files relative to that folder.

## References

[1] OpenAI. (n.d.-a). *OpenAI Privacy Filter* [Computer software]. GitHub. https://github.com/openai/privacy-filter

[2] OpenAI. (n.d.-b). *Privacy Filter* [Model]. Hugging Face. https://huggingface.co/openai/privacy-filter

[3] OpenMed. (n.d.). *privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2
