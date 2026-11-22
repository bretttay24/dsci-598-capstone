# Evaluating the Models on Runpod

This guide shows how I score two models on the full Nemotron-PII test set with `opf eval`. The evaluations run on the same kind of rented Runpod graphics processing unit (GPU) pod that I used for training.

> [!NOTE]
> This is a growing project. The evaluation of my fine-tuned model is done. The OpenMed v2 evaluation is planned but not run yet. The comparison and analysis will come after both runs exist.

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
| My fine-tuned model | Trained with `opf train` in the [Runpod training guide](../opf-model-trianing-with-runpod/README.md). opf saved the epoch 3 weights, which had the lowest validation loss. | `models/opf_pii_phi_v1/opf-info/ckpt/` |
| OpenMed v2 | Published by OpenMed in Transformers format [2]. I converted it to opf format with the [conversion guide](../converting-model-formats/transformers-to-opf.md). | `models/privacy-filter-nemotron-v2/opf-info/ckpt/` |

Both models use the same 55 categories from Nemotron-PII [3], so their scores can be compared category by category.

## Keeping the Comparison Fair

Both models are scored the same way.

- **Same test file.** All 100,000 examples in `test.jsonl`.
- **Same command.** Only the checkpoint and the output file names change.
- **Same decoding.** Decoding turns the model's per-token guesses into labeled spans. Neither checkpoint has a `viterbi_calibration.json` file, so opf decodes both with its neutral default settings.
- **Same scoring rules.** opf's typed mode, with spans measured in characters.

## Known Limitation

During training I used the first 10,000 records of `test.jsonl` as validation data. Their scores decided which epoch to keep. My model never trained on them, but they still helped choose it, so its score on the full test file is slightly optimistic. OpenMed v2 had no such advantage. The [training guide](../opf-model-trianing-with-runpod/04-train-with-tmux.md) describes this in more detail.

Both evaluations save every prediction. That makes it possible to score both models again on only the other 90,000 records later, on my own computer, without paying for the pod again.

## How the Guides Fit Together

The evaluation builds on two other guides. The pod setup comes from the [Runpod training guide](../opf-model-trianing-with-runpod/README.md), and OpenMed v2 has to pass through the [conversion guide](../converting-model-formats/README.md) before `opf eval` can read it. The steps below then score each model in turn.

| Path | Description |
| --- | --- |
| [01-evaluate-my-model.md](01-evaluate-my-model.md) | Score my fine-tuned model on the full test set and read the top-level results |
| [02-evaluate-openmed.md](02-evaluate-openmed.md) | Score the converted OpenMed v2 checkpoint the same way |


## Project Status

- [x] Evaluate my fine-tuned model on the full 100,000-example test set
- [x] Convert OpenMed v2 to opf format and check it on 500 test examples
- [ ] Evaluate OpenMed v2 on the full test set
- [ ] Score both models on the 90,000 examples that were not used for validation
- [ ] Compare the two models and analyze the results

## References

[1] OpenAI. (n.d.). *OpenAI Privacy Filter* [Computer software]. GitHub. https://github.com/openai/privacy-filter

[2] OpenMed. (n.d.). *privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2

[3] Steier, A., Manoel, A., Haushalter, A., & Van Segbroeck, M. (2025). *Nemotron-PII: Synthesized data for privacy-preserving AI* [Data set]. NVIDIA. https://huggingface.co/datasets/nvidia/Nemotron-PII
