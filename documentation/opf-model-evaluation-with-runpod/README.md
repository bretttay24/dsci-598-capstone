# Evaluating the Models on Runpod

This guide shows how I score two models on the full Nemotron-PII test set with `opf eval`. The evaluations run on the same kind of rented Runpod graphics processing unit (GPU) pod that I used for training.

> [!NOTE]
> I evaluated both models on the same 100,000 test records. The [comparison notebook](../../opf-model-eval-comparison.ipynb) shows their saved scores side by side.

## What Evaluation Means

Evaluation means scoring a trained model on examples it never trained on. Each test example holds a piece of text and the exact spans of personal information inside it. `opf eval` runs the model on every example and compares its predictions with those true spans [1].

The scores answer three questions.

- **Precision.** Of everything the model flagged, how much was really personal information of the right category?
- **Recall.** Of all the real personal information, how much did the model find?
- **F1.** A single score that balances precision and recall.

Recall gets extra attention in this project. A missed piece of personal information is the main risk, because it slips through unprotected.

## The Two Models

| Model | Where it comes from | Checkpoint on my computer |
| --- | --- | --- |
| My fine-tuned model | I trained it with `opf train`. Epoch 5 had the lowest validation loss. | [Fine-tuned checkpoint summary](../../models/opf_pii_phi_fine_tuned/opf-info/ckpt/finetune_summary.json) |
| OpenMed v2 | Published by OpenMed in Transformers format [2]. I converted it to opf format with the [conversion guide](../converting-model-formats/transformers-to-opf.md). | `models/privacy-filter-nemotron-v2/opf-info/ckpt/` |

Both models use the same 55 categories from Nemotron-PII [3], so their scores can be compared category by category.

## Keeping the Comparison Fair

Both models are scored the same way.

- **Same test file.** All 100,000 examples in `test.jsonl`.
- **Same command.** Only the checkpoint and the output file names change.
- **Same decoding.** Decoding turns the model's per-token guesses into labeled spans. Neither checkpoint has a `viterbi_calibration.json` file, so opf decodes both with its neutral default settings.
- **Same scoring rules.** opf's typed mode, with spans measured in characters.

## What the Test Set Shows

I used only the training split to fine-tune my model and [choose the checkpoint](../opf-model-trianing-with-runpod/04-train-with-tmux.md#2-start-the-full-training-run). OpenMed lists Nemotron-PII as a training source but does not say whether it used any records from the test split [2].

These scores measure performance on synthetic test records. They do not establish how either model performs on real personal or health information.

## How the Guides Fit Together

The evaluation builds on two other guides. The pod setup comes from the [Runpod training guide](../opf-model-trianing-with-runpod/README.md), and OpenMed v2 has to pass through the [conversion guide](../converting-model-formats/README.md) before `opf eval` can read it. The steps below then score each model in turn.

| Path | Description |
| --- | --- |
| [01-evaluate-my-model.md](01-evaluate-my-model.md) | Score my fine-tuned model on the full test set and read the top-level results |
| [02-evaluate-openmed.md](02-evaluate-openmed.md) | Score the converted OpenMed v2 checkpoint the same way |


## Project Status

- [x] Evaluate my fine-tuned model on the full 100,000-example test set
- [x] Convert OpenMed v2 to opf format and check it on 500 test examples
- [x] Evaluate OpenMed v2 on the full test set
- [x] Compare the two models on all 100,000 test records

## References

[1] OpenAI. (n.d.). *OpenAI Privacy Filter* [Computer software]. GitHub. https://github.com/openai/privacy-filter

[2] OpenMed. (n.d.). *privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2

[3] Steier, A., Manoel, A., Haushalter, A., & Van Segbroeck, M. (2025). *Nemotron-PII: Synthesized data for privacy-preserving AI* [Data set]. NVIDIA. https://huggingface.co/datasets/nvidia/Nemotron-PII
