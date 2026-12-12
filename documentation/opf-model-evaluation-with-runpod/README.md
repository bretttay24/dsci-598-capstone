# Evaluating the Models on Runpod

This guide shows how I score two models on the full Nemotron-PII test set with `opf eval`. The evaluations run on the same kind of rented Runpod graphics processing unit (GPU) pod that I used for training.

> [!NOTE]
> I evaluated both models on the same 100,000 test records. The [comparison notebook](../../opf-model-eval-comparison.ipynb) shows their saved scores side by side.

## Evaluation

I evaluated the two models on a held-out test dataset that I did not use to train my model. `opf eval` runs each model on every test example and compares its predictions with the labeled spans of personal information [1].

The scores answer three questions.

- **Precision.** Of everything the model flagged, how much was really personal information of the right category?
- **Recall.** Of all the real personal information, how much did the model find?
- **F1.** A single score that balances precision and recall.

Recall gets extra attention in this project. A missed piece of personal information is the main risk, because it slips through unprotected.

## The Two Models

| Model | Where it comes from | Checkpoint on my computer |
| --- | --- | --- |
| My fine-tuned model | I trained it with `opf train`. Epoch 5 had the lowest validation loss. Its [training summary](../../models/opf_pii_phi_fine_tuned/opf-info/ckpt/finetune_summary.json) records the split and checkpoint choice. The weights are on [Hugging Face](https://huggingface.co/bretttay24/opf_pii_phi). | `models/opf_pii_phi_fine_tuned/opf-info/ckpt/` |
| OpenMed v2 | Published by OpenMed in Transformers format on [Hugging Face](https://huggingface.co/OpenMed/privacy-filter-nemotron-v2) [2]. I converted it to opf format with the [conversion guide](../converting-model-formats/transformers-to-opf.md). My converted copy is not published. | `models/privacy-filter-nemotron-v2/opf-info/ckpt/` |

The [model overview](../../models/README.md) describes both models and OpenAI's base model. Both models use the same 55 categories from Nemotron-PII [3], so their scores can be compared category by category.

## Keeping the Comparison Fair

Both models are scored the same way.

- **Same test file.** All 100,000 examples in my [test.jsonl](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/test.jsonl) on Hugging Face. I converted it from NVIDIA's [test Parquet file](https://huggingface.co/datasets/nvidia/Nemotron-PII/blob/main/data/test-00000-of-00001.parquet) in the [Nemotron-PII dataset](https://huggingface.co/datasets/nvidia/Nemotron-PII) [3].
- **Same command.** Only the checkpoint and the output file names change.
- **Same decoding.** Decoding turns the model's per-token guesses into labeled spans. Neither checkpoint has a `viterbi_calibration.json` file, so opf decodes both with its neutral default settings.
- **Same scoring rules.** opf's typed mode, with spans measured in characters.

## What the Test Set Shows

These are the span scores for both models on all 100,000 test records. The [comparison notebook](../../opf-model-eval-comparison.ipynb) at the root of the repository has the full results, including recall by category.

| Model | Span precision | Span recall | Span F1 |
| --- | ---: | ---: | ---: |
| [My fine-tuned model](../../models/opf_pii_phi_fine_tuned/opf-info/opf-eval-v2/v2_metrics.json) | 96.38% | 93.39% | 94.86% |
| [OpenMed v2](../../models/privacy-filter-nemotron-v2/opf-info/eval_openmed/openmed_metrics.json) | 97.09% | 93.35% | 95.18% |

My model had slightly higher recall. OpenMed v2 had higher precision and F1.

I used only the training split to fine-tune my model and [choose the checkpoint](../opf-model-training-with-runpod/04-train-with-tmux.md#2-start-the-full-training-run). OpenMed lists Nemotron-PII as a training source but does not say whether it used any records from the test split [2].

These scores measure performance on synthetic test records. They do not establish how either model performs on real personal or health information.

## How the Guides Fit Together

The evaluation builds on two other guides. The pod setup comes from the [Runpod training guide](../opf-model-training-with-runpod/README.md), and OpenMed v2 has to pass through the [conversion guide](../converting-model-formats/README.md) before `opf eval` can read it. The steps below then score each model in turn.

| Path | Description |
| --- | --- |
| [01-evaluate-my-model.md](01-evaluate-my-model.md) | Score my fine-tuned model on the full test set and read the top-level results |
| [02-evaluate-openmed.md](02-evaluate-openmed.md) | Score the converted OpenMed v2 checkpoint the same way |

## References

[1] OpenAI. (n.d.). *OpenAI Privacy Filter* [Computer software]. GitHub. https://github.com/openai/privacy-filter

[2] OpenMed. (n.d.). *privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2

[3] Steier, A., Manoel, A., Haushalter, A., & Van Segbroeck, M. (2025). *Nemotron-PII: Synthesized data for privacy-preserving AI* [Data set]. NVIDIA. https://huggingface.co/datasets/nvidia/Nemotron-PII
