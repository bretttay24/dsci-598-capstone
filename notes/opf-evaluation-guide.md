# Understanding Privacy Filter evaluation

Evaluation checks how well a saved model finds sensitive information in annotated text. It compares the model's predictions with the dataset's expected answers, often called ground truth.

Evaluation does not train the model or change its weights. It produces scores and, when requested, files containing predictions and timing measurements.

This guide describes the local OpenAI Privacy Filter evaluation implementation. OpenAI publishes the source project online [1]. The commands below are instructions, not completed evaluation results.

## What goes into evaluation

Evaluation needs a saved checkpoint and a labeled dataset.

- The checkpoint contains the model weights and its label configuration.
- Each dataset record contains text and annotations identifying sensitive spans.
- A span is a section of text with a start position, an end position, and a category.

The project uses synthetic NVIDIA Nemotron-PII records. They are not real personal or health records.

| Path | Description |
|---|---|
| [train.jsonl](../data/nvidia-nemotron-pii/fine-tuning-files/train.jsonl) | Training input. A small subset can also check whether evaluation runs. |
| [test.jsonl](../data/nvidia-nemotron-pii/fine-tuning-files/test.jsonl) | Held-out input for the final evaluation. |
| [label_space.json](../data/nvidia-nemotron-pii/fine-tuning-files/label_space.json) | Category definitions supplied during fine-tuning. |

Use the model directory through `--checkpoint`. Evaluation reads the label definitions from that checkpoint, so it does not need a separate `--label-space-json` argument.

If `--checkpoint` is omitted, the command uses the environment or default base checkpoint. It does not automatically find your fine-tuned model.

## Check that evaluation works

Run commands from the repository root.

After a smoke-test checkpoint has been saved successfully, evaluate a small portion of the training data.

```bash
uv run opf eval \
  data/nvidia-nemotron-pii/fine-tuning-files/train.jsonl \
  --checkpoint models/opf_pii_phi_smoke \
  --device cuda \
  --n-ctx 512 \
  --max-examples 20 \
  --eval-mode typed \
  --per-class \
  --metrics-out outputs/opf_pii_phi_smoke/metrics.json \
  --predictions-out outputs/opf_pii_phi_smoke/predictions.jsonl \
  --timings-out outputs/opf_pii_phi_smoke/timings.json
```

This is only a pipeline check. Scores on training records are not held-out performance estimates.

The checkpoint path must match an actual completed training output. If you used another smoke-test directory, change the command accordingly.

## Run the final held-out evaluation

After training and model selection are finished, evaluate the intended checkpoint on the complete held-out test split.

```bash
uv run opf eval \
  data/nvidia-nemotron-pii/fine-tuning-files/test.jsonl \
  --checkpoint models/opf_pii_phi \
  --device cuda \
  --eval-mode typed \
  --per-class \
  --label-counts \
  --metrics-out outputs/opf_pii_phi/metrics.json \
  --predictions-out outputs/opf_pii_phi/predictions.jsonl \
  --timings-out outputs/opf_pii_phi/timings.json
```

Do not use the test scores to repeatedly choose training settings. Use validation data for those decisions and preserve the test split for the final assessment.

The commands require a working CUDA-capable graphics processing unit (GPU). Evaluation usually requires less memory than full training, but it can still exceed available memory.

## What appears in the terminal

The command prints a summary containing example and token counts, elapsed time, and processing speed.

In typed mode, it also reports loss and token accuracy. The detection table includes precision, recall, F1, and F2 where those values can be calculated.

- `--per-class` prints category-specific metrics.
- `--label-counts` prints ground-truth and predicted label counts.
- `--preview` optionally shows a highlighted example and token tags.

The terminal summary is not the same as a saved report. Request the output files explicitly if you want to keep machine-readable results.

## What the saved files contain

The commands above create three files in their selected output directory.

| File name | Contents |
|---|---|
| `metrics.json` | Evaluation summary, metric values, configuration, and command arguments. |
| `predictions.jsonl` | One JSON record per example with its identifier, text, and predicted spans. |
| `timings.json` | Timing measurements and processing throughput. |

Without the corresponding output flags, those files are not saved. Parent directories are created as needed. Use a new output directory to preserve an earlier evaluation, because writing to the same filenames can replace previous results.

### Reading the metrics file

The top-level sections in `metrics.json` are `summary`, `metrics`, `config`, and `args`.

- `summary` gives counts, elapsed time, and selected overall scores.
- `metrics` contains detailed scores, including detection and per-class measurements.
- `config` records settings such as the checkpoint, dataset, and decoding mode.
- `args` records the command arguments.

For example, look under `metrics` for `detection.recall` and `detection.span.recall`. These measure different things, as explained below.

Some scores are absent when their denominator is zero. An absent score is not automatically a score of zero.

### Reading the predictions file

The following is an illustrative prediction record, not an actual model result.

```json
{
  "example_id": "synthetic-example",
  "text": "Contact Jane.",
  "predicted_spans": {
    "first_name: Jane": [[8, 12]]
  }
}
```

The span entry identifies the predicted category, text, and character positions. Each line in the real output file contains one compact JSON object.

This file retains the example text. It is not automatically a masked dataset and does not include a full expected-versus-predicted error explanation for every record.

## Understanding the scores

### Precision

Precision asks how much of what the model flagged was actually sensitive.

For an illustrative token-level example, if the model flags 100 tokens and 90 are sensitive, precision is 90%.

Low precision means more ordinary text is flagged. This can cause unnecessary masking.

### Recall

Recall asks how much of the sensitive information the model found.

If the ground truth contains 100 sensitive tokens and the model finds 80, token-level recall is 80%.

Low recall means sensitive information is missed. Recall deserves particular attention in this project, but it should be reported alongside precision.

### F1 and F2

F1 combines precision and recall using their harmonic mean. Both need to be strong for F1 to be strong.

F2 gives more weight to recall than precision. It provides another view when missed sensitive information is especially important.

### Loss and token accuracy

Loss measures how well the model's probability estimates fit the expected token labels. Lower loss is generally better under comparable settings.

Token accuracy measures how often the full token label is correct. Many tokens may be ordinary text, labeled `O`. A model can therefore have high accuracy while still missing important entities.

Do not use token accuracy alone as evidence that the model protects sensitive information well.

## Token detection and span detection are different

The local implementation has an important distinction between its metric families.

| Metric family | What it checks |
|---|---|
| `detection.*` | Token-level sensitive-versus-background detection, regardless of entity category. |
| `detection.span.*` | Decoded entity-span detection using containment matching. Category identity matters in typed mode. |
| `by_class.<token-label>.*` | Category-specific token-label results. |
| `by_class.<category>.span.*` | Category-specific span results. |

For token detection, predicting the wrong sensitive category can still count as finding a sensitive token. Category-specific scores reveal errors that the broad detection scores do not.

### Span matching is not strict exact-boundary matching

By default, spans are evaluated in character space. The local evaluator uses separate containment checks for precision and recall.

- For precision, a predicted span matches when it is fully inside a ground-truth span.
- For recall, a ground-truth span matches when it is fully inside a predicted span.
- In typed mode, the categories must also match.

Suppose the ground truth marks `Jane Smith` as one entity, but the model marks only `Jane` with the same category. The prediction can count toward span precision, but it does not fully cover the ground-truth entity for span recall.

Conversely, an overly broad prediction can cover the full ground-truth span for recall while failing the precision containment check.

These are not strict exact-match entity scores. State the matching rule when reporting results, and do not relabel these scores as exact-match performance.

## Typed and untyped evaluation

Typed evaluation checks category identity when matching spans. Use it for the fine-tuned model when its category names match the prepared dataset.

Untyped evaluation ignores category identity during span matching. It is useful when comparing models that use different category systems.

```bash
--eval-mode untyped
```

Untyped mode hides category-dependent loss and token accuracy. It also reports `ground_truth_label_recall`, which measures how much of each original category's annotated character coverage was found by any predicted span.

This is coverage recall, not proof that the model assigned the correct category.

## Comparing the base and fine-tuned models

The base Privacy Filter model uses broader categories than this project's expanded label set.

- A typed comparison on shared categories needs a clear, consistent label mapping.
- Do not assume differently named categories match automatically.
- An untyped comparison on the same records can assess detection without requiring category agreement.
- Untyped scores do not demonstrate fine-grained category classification.

Use the same evaluation records and comparable decoding settings when making a comparison. Record any differences in context length, preprocessing, or matching rules.

## What to report for the capstone

- The checkpoint and held-out dataset used.
- The number of evaluated examples.
- Precision, recall, and F1, with extra attention to recall.
- Whether scores measure token detection or span detection.
- Whether evaluation is typed or untyped.
- The containment rule used for the built-in span scores.
- Category-level weaknesses and categories with little test support.
- Any limitations of the base-model comparison.

Strong results on synthetic Nemotron-PII records do not establish performance on other datasets or real-world text. External evaluation provides additional evidence, not proof of generalization.

## References

[1] OpenAI. (n.d.). *Privacy Filter* [Source code]. GitHub. https://github.com/openai/privacy-filter
