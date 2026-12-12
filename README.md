# Fine-Tuning OpenAI Privacy Filter for PII and PHI Detection

*M.S. in Artificial Intelligence Capstone | Maryville University*

I fine-tuned [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter) (OPF), released under the [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0), to find personally identifiable information (PII) and protected health information (PHI) in text [2]. I adapted the base model from 8 categories to the 55 categories in my prepared copy of [NVIDIA Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII), a dataset released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) [1]. For example, the model can mark a first name and a blood type as two distinct pieces of sensitive information in the same sentence.

> [!NOTE]
> OpenMed's [Privacy Filter Nemotron v2](https://huggingface.co/OpenMed/privacy-filter-nemotron-v2), released under the [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0), inspired this project [3]. I fine-tuned OpenAI's base model and used OpenMed's model for comparison.

## Model and Dataset on Hugging Face

I published my fine-tuned model and my prepared data on Hugging Face.

| Resource | Description |
| --- | --- |
| [bretttay24/opf_pii_phi](https://huggingface.co/bretttay24/opf_pii_phi) | My fine-tuned model in both OPF and Transformers formats |
| [bretttay24/nemotron-pii-opf](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf) | My converted training and test files and the label list |

NVIDIA hosts the original Parquet files on its [Nemotron-PII dataset page](https://huggingface.co/datasets/nvidia/Nemotron-PII) [1]. My saved prediction files and my converted copy of OpenMed's weights are not published.

## Evaluation Results

I evaluated my checkpoint and OpenMed's `privacy-filter-nemotron-v2` [3] on the same 100,000 synthetic test records using `opf eval` in typed mode. The table reports scores for spans, or stretches of text, where the category matters. Each model name links to its saved metrics.

| Model | Span precision | Span recall | Span F1 |
| --- | ---: | ---: | ---: |
| [My fine-tuned OPF model](models/opf_pii_phi_fine_tuned/opf-info/opf-eval-v2/v2_metrics.json) | 96.38% | 93.39% | 94.86% |
| [OpenMed v2](models/privacy-filter-nemotron-v2/opf-info/eval_openmed/openmed_metrics.json) | 97.09% | 93.35% | 95.18% |

I focused on recall because a missed span can leave sensitive information exposed. My model had slightly higher recall on this test split. OpenMed v2 had higher precision and F1. The [comparison notebook](opf-model-eval-comparison.ipynb) shows how recall differed by category.

These results describe performance on synthetic text, not on real patient records or other real-world documents. OpenMed lists Nemotron-PII among its training sources but does not specify whether it used any records from the test split [3].

## Data and Training

I converted the Nemotron-PII training and test files from Parquet to JSON Lines (JSONL). The conversion kept the document text, entity categories, and character offsets. The [before-and-after example](data/README.md#before-and-after) shows how `Saba` and `B positive` keep their positions when the annotation format changes.

I fine-tuned the model with `opf train` on Runpod. Of the 100,000 records in the training split, I used 90,000 to train and 10,000 for validation. I kept the checkpoint from epoch 5 because it had the lowest validation loss. I did not use any test records to train or select that checkpoint. The [training summary](models/opf_pii_phi_fine_tuned/opf-info/ckpt/finetune_summary.json) records the split and checkpoint selection.

## Model Formats

I converted OpenMed's published Transformers model to OPF so I could evaluate both checkpoints with the same tool. I also converted my fine-tuned OPF checkpoint to Hugging Face Transformers format.

My [model repository](https://huggingface.co/bretttay24/opf_pii_phi) holds both formats. The OPF checkpoint is at the top level, and the Transformers export is in the `transformers/` folder. I have not scored either model in Transformers format, neither my export nor OpenMed's published model. The scores above come from the OPF checkpoints.

## Repository Guide

| Path | Description |
| --- | --- |
| [Data exploration notebook](data-exploration-nvidia-nemotron-pii.ipynb) | Explore the source records and their annotations. |
| [Data preparation walkthrough](data/scripts/explanation-of-prepare-nemotron-to-opf-script.md) | Follow the conversion from Nemotron spans to OPF training examples. |
| [Model overview](models/README.md) | Identify my checkpoint, the OpenAI base model, and the OpenMed comparison model. |
| [Runpod training guide](documentation/opf-model-training-with-runpod/README.md) | Follow the setup, training run, and checkpoint download. |
| [Checkpoint conversion guide](documentation/converting-model-formats/README.md) | See how I converted between OPF and Transformers formats. |
| [Runpod evaluation guide](documentation/opf-model-evaluation-with-runpod/README.md) | Follow the evaluation procedure and locate the outputs from each run. |
| [Technical challenges](documentation/challenges/README.md) | Read short write-ups of problems I ran into and how I resolved them. |

## License

I release my own code and documentation in this repository under the [Apache 2.0 license](LICENSE). Third-party files keep their own licenses. NVIDIA's [dataset card](data/nvidia-nemotron-pii/README.md) and my [label space](data/nvidia-nemotron-pii/fine-tuning-files/label_space.json), which is derived from NVIDIA's data, are under CC BY 4.0, OpenMed's [model card](models/privacy-filter-nemotron-v2/README.md) belongs to OpenMed, and the files in `models/base-privacy-filter/` come from OpenAI's [model repository](https://huggingface.co/openai/privacy-filter).

## References

[1] NVIDIA. (n.d.). *Nemotron-PII* [Data set]. Hugging Face. https://huggingface.co/datasets/nvidia/Nemotron-PII

[2] OpenAI. (n.d.). *OpenAI Privacy Filter* [Model]. Hugging Face. https://huggingface.co/openai/privacy-filter

[3] OpenMed. (2026). *OpenMed/privacy-filter-nemotron-v2: Second-generation Nemotron-schema privacy filter* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2