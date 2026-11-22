# Step 1. Evaluate My Fine-Tuned Model

In this step I score my fine-tuned model on all 100,000 examples in the test file. The model is the checkpoint that `opf train` saved in `/workspace/ckpt`, which holds the epoch 3 weights.

[Back to the guide overview](README.md)

## Before You Start

- The pod is running, the `opf` tool is installed, and the test file is in `/workspace/data/fine-tuning-files/`. Steps 1 to 3 of the [training guide](../opf-model-trianing-with-runpod/README.md) cover this.
- The trained checkpoint is still in `/workspace/ckpt/` from the training run.

## 1. Start a tmux Session

The full evaluation takes about half an hour. Running it inside a terminal multiplexer (tmux) session keeps it going if the connection to the pod drops. The [training guide](../opf-model-trianing-with-runpod/04-train-with-tmux.md#why-tmux-is-necessary) explains why.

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
  --metrics-out /workspace/eval/my_model_metrics.json \
  --predictions-out /workspace/eval/my_model_predictions.jsonl \
  --timings-out /workspace/eval/my_model_timings.json \
  --progress-every 10000 2>&1 | tee /workspace/eval/my_model_eval.log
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

Each block of 10,000 examples took about 205 seconds, at roughly 10,300 tokens per second. A token is one of the small pieces of text the model reads. The whole test set has about 20.9 million tokens and took about 34 minutes.

## 4. Copy the Results

The run wrote four files to `/workspace/eval/`. I copied them to `models/opf_pii_phi_v1/opf-info/opf-eval-mymodel/` on my computer.

| File | What it holds |
| --- | --- |
| `my_model_metrics.json` | Every score, overall and for each category |
| `my_model_predictions.jsonl` | The predicted spans for every test example |
| `my_model_timings.json` | Speed numbers and the settings opf used |
| `my_model_eval.log` | Everything the run printed |

## 5. Top-Level Results

| Level | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Spans, category must match | 0.965 | 0.935 | 0.950 |
| Tokens, any category | 0.989 | 0.978 | 0.983 |

- **Span level.** A span is one stretch of personal information, such as a full phone number. A predicted span counts as correct when it falls inside a true span of the same category. A true span counts as found when a predicted span of the same category covers all of it.
- **Token level.** Each token is checked on its own. This row only asks whether the model flagged a token as personal information, not which category it chose.
- **What it means.** The model finds about 93.5% of the spans with the right category. It flags 97.8% of the personal information tokens in some form. The gap between the two rows suggests that many misses are partial spans or wrong categories rather than information the model skipped entirely. The per-category scores will show where.

These scores include the 10,000 examples that helped choose the epoch, so they are slightly optimistic. The [overview](README.md#known-limitation) explains this.

## Next Step

[Step 2. Evaluate OpenMed v2](02-evaluate-openmed.md)
