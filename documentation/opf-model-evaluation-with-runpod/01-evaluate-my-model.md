# Step 1. Evaluate My Fine-Tuned Model

I scored my fine-tuned model on all 100,000 examples in the test file. I used the epoch 5 checkpoint from `/workspace/ckpt`. It had the lowest validation loss on the records set aside from the training split.

[Back to the guide overview](README.md)

## Before You Start

- The pod is running, the `opf` tool is installed, and the test file is in `/workspace/data/fine-tuning-files/`. Steps 1 to 3 of the [training guide](../opf-model-training-with-runpod/README.md) cover this.
- The trained checkpoint is still in `/workspace/ckpt/` from the training run.

## 1. Start a tmux Session

The full evaluation takes about half an hour. Running it inside a terminal multiplexer (tmux) session keeps it going if the connection to the pod drops. The [training guide](../opf-model-training-with-runpod/04-train-with-tmux.md#why-tmux-is-necessary) explains why.

I closed the training session and started a fresh one.

```bash
tmux new -s eval
```

## 2. Run the Evaluation

```bash
mkdir -p /workspace/eval

opf eval /workspace/data/fine-tuning-files/test.jsonl \
  --checkpoint /workspace/ckpt \
  --eval-mode typed \
  --per-class \
  --label-counts \
  --metrics-out /workspace/eval/v2_metrics.json \
  --predictions-out /workspace/eval/v2_predictions.jsonl \
  --timings-out /workspace/eval/v2_timings.json \
  --progress-every 10000 2>&1 | tee /workspace/eval/v2_eval.log
```

| Option | What it does |
| --- | --- |
| `--checkpoint /workspace/ckpt` | Scores my fine-tuned model instead of OpenAI's base model |
| `--eval-mode typed` | A prediction only counts if the category is right too. Finding a phone number but labeling it `ssn` is a miss. |
| `--per-class` | Reports precision, recall, and F1 for each of the 55 categories |
| `--label-counts` | Compares how many of each category were in the data with how many the model predicted |
| `--metrics-out` | Saves all the scores to a JavaScript Object Notation (JSON) file for later analysis |
| `--predictions-out` | Saves every predicted span for all 100,000 examples |
| `--timings-out` | Saves speed and throughput numbers |
| `--progress-every 10000` | Prints a progress line every 10,000 examples |
| `2>&1 \| tee …log` | Shows the output on screen and also saves it to a log file |

### Settings Left at Their Defaults

These settings were not in the command. The timings file records what opf used.

- **Decoding.** opf used Viterbi decoding, its default. Viterbi picks the most likely sequence of tags for a whole sentence instead of guessing each token on its own.
- **Calibration.** The checkpoint has no `viterbi_calibration.json` file, so every decoding adjustment was set to zero.
- **Span measurement.** Spans were compared in characters, with spaces at their edges trimmed off.

## 3. How It Ran

A token is one of the small pieces of text the model reads. The run processed about 20.9 million tokens in 33 minutes, at about 10,634 tokens per second including time spent writing predictions.

## 4. Copy the Results

Copy the four files from `/workspace/eval/` to `models/opf_pii_phi_fine_tuned/opf-info/opf-eval-v2/`. The saved filenames retain the run's `v2` prefix.

| Path | Description |
| --- | --- |
| [v2_metrics.json](../../models/opf_pii_phi_fine_tuned/opf-info/opf-eval-v2/v2_metrics.json) | Saved evaluation scores |
| `v2_predictions.jsonl` | Predicted spans for every test example. I keep this file locally because it is too large for git, and it is not published. |
| [v2_timings.json](../../models/opf_pii_phi_fine_tuned/opf-info/opf-eval-v2/v2_timings.json) | Runtime and evaluation settings |
| [v2_eval.log](../../models/opf_pii_phi_fine_tuned/opf-info/opf-eval-v2/v2_eval.log) | Full output, including scores by category |

## 5. Top-Level Results

| Level | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Spans, category must match | 96.38% | 93.39% | 94.86% |
| Tokens, any category | 98.78% | 97.77% | 98.27% |

- **Span level.** A span is one stretch of personal information, such as a full phone number. A predicted span counts as correct when it falls inside a true span of the same category. A true span counts as found when a predicted span of the same category covers all of it.
- **Token level.** Each token is checked on its own. This row only asks whether the model flagged a token as personal information, not which category it chose.
- **What it means.** The model found 93.39% of the reference spans with the right category. It flagged 97.77% of sensitive tokens when the category did not have to match.

## Next Step

[Step 2. Evaluate OpenMed v2](02-evaluate-openmed.md)
