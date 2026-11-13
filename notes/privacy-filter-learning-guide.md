# Understanding and Customizing OpenAI Privacy Filter

## What this guide will help you do

Your goal is to start with OpenAI's Privacy Filter, change the categories it can predict, evaluate that change before training, and then fine-tune your own model. OpenMed's Nemotron v2 model is an example of a similar adaptation, not the starting checkpoint you need to download.

This guide assumes you understand basic neural networks but are new to token classification. It focuses on the repository, the classification head, what training actually teaches, and how decoding turns predictions into usable spans. It does not cover building dataset JSONL files.

The implementation details below were checked against this project's local OpenAI reference copy. OpenMed's public model card and label-space file were also reviewed. Commands describe that local implementation, not a promise that every future release will behave identically. No model was trained or evaluated while writing this guide.

## 1. The short explanation of Privacy Filter

OpenAI Privacy Filter identifies pieces of text that belong to privacy-related categories. These pieces are called spans. A span has a start position, an end position, and a category, such as a person's name or an account number.

Unlike a conversational language model, Privacy Filter does not generate an explanation or predict the next word. It assigns scores to labels at each token position and then decodes those scores into spans. It uses context on both sides of a token to help decide what the token represents. The standard released label set has eight entity categories. [2, 3]

Think of the system as four connected stages.

```text
Text
  -> tokenizer
  -> transformer backbone
  -> classification head
  -> decoder and character-span conversion
  -> labeled spans
```

The tokenizer divides text into tokens. The backbone builds a contextual representation for each token. The classification head scores the possible labels. The decoder chooses a coherent sequence of labels and the span-conversion code maps that sequence back to positions in the original text.

Masking is a later use of those spans. Deciding that a span is an `employee_id` and deciding to replace it with a placeholder are related, but separate, operations.

## 2. Understand the three things you are changing

It helps to separate the label space, the learned weights, and the decoding policy.

| Component | What it controls | What it does not do |
|---|---|---|
| Label space | Which categories exist and which output index represents each label | Teach the model the meaning of a new category |
| Learned weights | Which contextual patterns produce high scores for each category | Guarantee a valid sequence of boundary tags |
| Decoding policy | How token scores become coherent spans and how detection tradeoffs are adjusted | Create knowledge of a category the classifier has never learned |

Adding `medical_record_number` to a JSON configuration makes that category available to the system. It does not, by itself, teach the model how a medical record number differs from an employee ID.

Likewise, replacing an output label's name does not change what its weight vector detects. Renaming `private_person` to `employee_id` would relabel a learned name detector, not turn it into an employee-ID detector.

## 3. Read the GitHub repository by following one example

You do not need to understand every transformer operation before using OPF. Start with the files that connect your label definition to training and evaluation. These public links let you revisit the upstream code without relying on access to this capstone repository. The local reference copy remains the authority for the behavior described here. [2]

### First pass through the repository

| Path | Description |
|---|---|
| [README.md](https://github.com/openai/privacy-filter/blob/main/README.md) | Read the model overview, output shape, and repository structure first. |
| [FINETUNING.md](https://github.com/openai/privacy-filter/blob/main/FINETUNING.md) | Learn the supported training workflow and custom-label option. |
| [opf/__main__.py](https://github.com/openai/privacy-filter/blob/main/opf/__main__.py) | See how the `redact`, `eval`, and `train` commands are dispatched. |
| [opf/_train/args.py](https://github.com/openai/privacy-filter/blob/main/opf/_train/args.py) | Check which training options actually exist and their defaults. |
| [opf/_common/label_space.py](https://github.com/openai/privacy-filter/blob/main/opf/_common/label_space.py) | Understand how span categories become token labels and how configuration is validated. |
| [opf/_train/runner.py](https://github.com/openai/privacy-filter/blob/main/opf/_train/runner.py) | Follow checkpoint loading, head rebuilding, optimization, validation, and saving. |
| [opf/_model/model.py](https://github.com/openai/privacy-filter/blob/main/opf/_model/model.py) | Find the actual classifier and the forward pass that produces token scores. |

### Second pass through prediction and evaluation

| Path | Description |
|---|---|
| [opf/_eval/preprocess.py](https://github.com/openai/privacy-filter/blob/main/opf/_eval/preprocess.py) | See how annotated spans become token-level training targets. |
| [opf/_core/sequence_labeling.py](https://github.com/openai/privacy-filter/blob/main/opf/_core/sequence_labeling.py) | Inspect label lookup tables and the windows used to process examples. |
| [opf/_core/decoding.py](https://github.com/openai/privacy-filter/blob/main/opf/_core/decoding.py) | Read the allowed boundary transitions and Viterbi calibration handling. |
| [opf/_core/spans.py](https://github.com/openai/privacy-filter/blob/main/opf/_core/spans.py) | Follow the conversion from token labels to character spans. |
| [opf/_eval/args.py](https://github.com/openai/privacy-filter/blob/main/opf/_eval/args.py) | Check evaluation, diagnostic, and export options. |
| [opf/_eval/runner.py](https://github.com/openai/privacy-filter/blob/main/opf/_eval/runner.py) | Follow the evaluation workflow. |
| [opf/_eval/metrics.py](https://github.com/openai/privacy-filter/blob/main/opf/_eval/metrics.py) | Check what the reported metrics actually measure. |
| [opf/_model/weights.py](https://github.com/openai/privacy-filter/blob/main/opf/_model/weights.py) | Understand native checkpoint tensor naming and serialization. |
| [examples/scripts/finetuning/finetune_custom_label_demo.sh](https://github.com/openai/privacy-filter/blob/main/examples/scripts/finetuning/finetune_custom_label_demo.sh) | Study an end-to-end custom-label experiment with before-and-after evaluation. |

For the first detailed reading, follow this sequence in the training runner.

1. `main` resolves the starting checkpoint and target label space.
2. `_prepare_tokenized_examples` prepares the supervision.
3. `_rebuild_output_head_for_target_labels` adapts the classifier when labels differ.
4. `_train_one_epoch` calculates loss and updates parameters.
5. `_evaluate_windows` measures validation loss and token accuracy.
6. The final part of `main` saves the selected weights and matching configuration.

The example shell script is useful for understanding experiment organization. Its tiny demonstration splits and training settings are not a recipe for a full Nemotron experiment.

## 4. Eight categories do not mean eight output neurons

The original model has eight entity categories, but each category has four token-boundary forms. There is also one outside label, `O`. This is the BIOES scheme. [2]

| Tag | Meaning |
|---|---|
| `B` | Beginning of a multi-token entity |
| `I` | Inside a multi-token entity |
| `O` | Outside an entity |
| `E` | End of a multi-token entity |
| `S` | An entire entity represented by one token |

For an illustrative tokenizer split, a fictional organization's two-token identifier might look like this.

| Token | Target label |
|---|---|
| `Employee` | `O` |
| `code` | `O` |
| `is` | `O` |
| `ZX` | `B-employee_id` |
| `42` | `E-employee_id` |
| `.` | `O` |

This is a conceptual example, not the output of the actual tokenizer. A single word may span several tokens, and a short identifier may be one token or several.

For `K` entity categories, the number of token classes is `1 + 4K`.

- Eight categories require 33 token classes.
- Fifty-five categories require 221 token classes.
- Three organizational categories require 13 token classes.

In the native implementation, the classifier is `Transformer.unembedding`. Despite that name, it is the token-classification head here, not a next-word vocabulary predictor. It is a linear layer without a bias. For a checkpoint with hidden size 640, its weight matrix changes from `[33, 640]` to `[221, 640]` when moving from eight to 55 categories. [2]

For a batch of `B` examples containing `T` token positions, the expanded model emits scores with shape `[B, T, 221]`.

The central calculation is `scores_for_token = W_head @ contextual_token_vector`. The backbone produces the contextual vector. Training teaches the rows of `W_head`, and potentially the backbone itself, how to separate the categories.

## 5. What OpenMed documents, and what you can reasonably infer

OpenMed's v2 model card explicitly reports the following. These are documented statements, not guesses. [5]

- The model has 55 entity categories and 221 BIOES token classes.
- It was initialized from OpenMed's first-generation Nemotron Privacy Filter branch.
- It used full fine-tuning with OpenAI's `opf train`.
- It reports bf16 training precision.
- Its broader training mix includes synthetic examples derived from NVIDIA Nemotron-PII, Gretel, and AI4Privacy.
- It recommends BIOES-aware decoding and attention to span merging for masking.

The accompanying public label-space JSON gives the actual ordered category list. This project's prepared label-space file contains the same ordered 55 entity categories, although its category-version identifier differs. [4]

The likely overall workflow was to define the fine-grained label space, adapt the output layer, train against typed span supervision, and evaluate the resulting checkpoint. The card does not provide enough detail to establish the exact initial head weights, hyperparameters, data mappings, or decoder-calibration procedure.

In particular, v2 did not simply start from the original eight-category OpenAI checkpoint. It continued from an earlier adapted OpenMed model. Your experiment can reproduce the idea of fine-grained adaptation without reproducing the entire v2 training history.

There is also a precision detail worth keeping separate. The local OPF training runner converts the loaded model to float32 before optimization. Its `--output-param-dtype` option controls the saved weights, not the training arithmetic. Therefore, saving bf16 weights with this version of OPF does not reproduce OpenMed's reported bf16 training setup. [2, 5]

## 6. Your first experiment should change the head without training

Your proposed first step is useful, but it needs a precise name.

**An expanded-head, zero-update baseline changes the classifier and performs no learning.**

That is different from head-only training, where the backbone stays frozen but the new classifier learns from examples. It is also different from full fine-tuning, where both the backbone and classifier can change.

| Experiment | Classification head | Backbone | Question it answers |
|---|---|---|---|
| Original OpenAI model | Original trained head | Original weights | What can the released model already detect? |
| Expanded head, zero updates | Adapted initialization | Original weights | What does the target-label initialization do before learning? |
| Head-only training, optional | Trained for target labels | Frozen original weights | How useful are the existing contextual representations for the new categories? |
| Full fine-tuning | Trained for target labels | Allowed to update | How much does adapting the full model improve the task? |

### What OPF actually does when it rebuilds the head

The local `_rebuild_output_head_for_target_labels` helper does more than create random rows. Its behavior is important to interpreting your baseline. [2]

1. It creates a new linear layer with the target number of token classes.
2. It initializes its weights from a normal distribution with standard deviation 0.02.
3. For each token label with an exact name match, it copies the corresponding old row.
4. For an unfamiliar boundary-tagged label, it tries to copy an existing row with the same boundary.
5. Its preferred fallback is the corresponding `secret` row. If that is unavailable, it uses the first available row with that boundary.
6. Rows without an exact match or available fallback retain their random initialization.

For example, `B-account_number` can match an existing row exactly. `B-employee_id` does not match the original label set, so it normally receives the old `B-secret` row.

Even a label that seems semantically equivalent is not matched by meaning. `email` and `private_email` have different names, so their boundary-tagged rows do not match exactly. The helper does not read the words and infer that they are related.

With the standard eight-category label names and this project's target list, only `O` and the four `account_number` rows match exactly. That gives five exact copies and 216 fallback copies in a 221-row head, assuming the source checkpoint uses that standard schema.

This means many new categories initially have identical weight rows. Before training, they produce identical scores for the same token. A decoder may choose one of those tied labels because of ordering and implementation details, not because the model knows that label's meaning.

The expanded label set also changes competition among outputs. Copying many rows does not preserve the old softmax distribution, even when some original rows are retained. Do not interpret this baseline as a capable zero-shot 55-category classifier.

### How to preserve that state before training

The local CLI has no zero-update export mode. `opf train --epochs 0` is rejected, and there is no documented `--head-only` or `--freeze-backbone` flag. Do not use a tiny learning rate as a substitute for a true no-update baseline. [2]

For your experiment, a small custom export adapter is needed. It has not been implemented by this guide. Its job would be to perform the same setup as training, stop before optimization, and save a separate checkpoint.

The adapter should follow these steps.

1. Load a native, compatible OpenAI checkpoint and resolve its original label names.
2. Load your target label-space JSON through OPF's label-space resolver.
3. Construct the model from the original checkpoint.
4. Apply the same dtype conversion and head-remapping helper used by the training runner.
5. Save all model parameters with OPF's `save_named_tensors`, not a differently named Transformers state dictionary.
6. Save a matching configuration with the new `num_labels`, `category_version`, `span_class_names`, and `ner_class_names`.
7. Record the source checkpoint, initialization policy, random seed, parameter dtype, and copied-row counts.
8. Reload the exported checkpoint and verify that it produces the expected output width.
9. Verify that backbone tensors did not change, apart from any explicitly recorded dtype conversion.

The source locations to reuse are the head-remapping helper and checkpoint-writing section in the training runner, the label-space resolver, and the native weight-saving helper. These are internal interfaces, so an adapter that imports them should be tied to the inspected OPF version.

Save this checkpoint separately from the original model and from the eventual trained checkpoint. Then start full fine-tuning from this exported checkpoint. That way, the before-and-after comparison uses exactly the same head initialization rather than rebuilding a second head.

If your adapter initializes random rows, seed PyTorch explicitly. The local `--shuffle-seed` controls dataset splitting and shuffling, but the inspected runner does not use it to seed PyTorch's head initialization.

## 7. A special guide to changing labels

### Normally, change configuration rather than library source

OPF already accepts a custom ontology through `--label-space-json`. An ontology here simply means the agreed set of categories and their meanings.

For a fictional organization, a label-space file could contain the following.

```json
{
  "category_version": "organization_v1",
  "span_class_names": [
    "O",
    "employee_id",
    "customer_reference",
    "internal_project_code"
  ]
}
```

OPF expands these three entity categories into 13 token classes. You do not need to manually write all the BIOES variants. Use a distinct version name rather than reusing a built-in version such as `v2` for a different taxonomy.

For the Nemotron experiment, the corresponding input already exists in this project. The table distinguishes files you edit from files that OPF generates.

| Path | Description |
|---|---|
| [data/nvidia-nemotron-pii/fine-tuning-files/label_space.json](../data/nvidia-nemotron-pii/fine-tuning-files/label_space.json) | Edit this only if changing the intended target category list or its version. It currently defines 55 entity categories plus `O`. |
| [Public OpenMed label-space JSON](https://huggingface.co/OpenMed/privacy-filter-nemotron-v2/blob/main/label_space_fine_v1.json) | Use this as a reference for the ordered OpenMed category list, not as a requirement to use its trained weights. |
| [opf/_common/label_space.py](https://github.com/openai/privacy-filter/blob/main/opf/_common/label_space.py) | Normally unchanged. It already parses custom labels, expands BIOES tags, and validates consistency. |
| [opf/_train/runner.py](https://github.com/openai/privacy-filter/blob/main/opf/_train/runner.py) | Normally unchanged for supported full fine-tuning. Read it to understand remapping and export. |
| [opf/_train/args.py](https://github.com/openai/privacy-filter/blob/main/opf/_train/args.py) | Normally unchanged. Change this only when deliberately implementing an additional training mode. |
| [opf/_core/decoding.py](https://github.com/openai/privacy-filter/blob/main/opf/_core/decoding.py) | Normally unchanged. Its BIOES constraints are constructed from the resolved label space. |

The new output directory will contain `config.json` and `model.safetensors`. Those are generated checkpoint artifacts, not files to edit independently. The configuration must describe the output rows that the weights actually contain.

If you implement the zero-update adapter described above, create it as a separate project utility rather than changing the meaning of `opf train`. A genuine head-only training mode would require explicit parameter freezing and an appropriate optimizer setup. Neither feature is added by changing the label-space JSON.

### Keep names, order, and weights synchronized

The category list is ordered. That order determines which token class each output row represents.

Changing the order in a saved configuration without making the corresponding weight changes can silently attach the wrong names to predictions. Changing `num_labels` from 33 to 221 without rebuilding and saving the head cannot create the missing weight rows.

The native OPF configuration uses `span_class_names` and `ner_class_names`. Hugging Face Transformers checkpoints often expose `id2label` and `label2id` instead. Do not assume that editing a Transformers mapping automatically updates native OPF metadata, or the reverse.

OpenMed's public artifacts include Transformers-oriented configuration. This local OPF loader requires its own encoder configuration contract and tensor naming. The presence of `model.safetensors` alone does not establish compatibility. Use a verified native OpenAI checkpoint as your starting point, and verify any converted checkpoint before using it with this OPF version. [2, 5]

### Decide whether labels replace or extend the original taxonomy

Passing a custom label list defines the target output space. It does not automatically append your categories to the original eight.

For example, a list containing only the three organizational categories and `O` replaces the original taxonomy. If the organization also needs email detection, email must be part of the target policy and training supervision.

Decide these policy questions before training.

- Is `customer_reference` different from `account_number`?
- Should publicly displayed staff identifiers be labeled?
- Does a generic date count, or only a date linked to a person?
- Should a project code be labeled everywhere or only in confidential contexts?
- What should happen when two categories could describe the same characters?

The current model assigns one token label at each position. It is not a general nested-span classifier. Overlapping annotation policies need careful resolution because the preprocessing code removes overlapping entity spans and assigns a single target label to each token. [2]

## 8. How training teaches the model what to identify

The category names are bookkeeping. The examples, their annotations, and the loss supply the learning signal.

Imagine the following fictional examples.

```text
Employee code ZX42 signed in.
Customer reference ZX42 was closed.
ZX42 appears in a public product catalog.
```

Your annotation policy might label `ZX42` as `employee_id` in the first example, `customer_reference` in the second, and leave it outside an entity in the third.

This teaches more than a string pattern. To distinguish these cases, the model needs to use surrounding context. Include varied contexts, confusing alternatives, and examples where a similar-looking string should not be labeled. Otherwise, the model may learn that every string resembling `ZX42` should receive the same category.

For Nemotron, the same principle applies to `account_number`, `medical_record_number`, `employee_id`, and other identifiers. Fine-grained classification requires examples that distinguish these categories, not just examples that show that an identifier is sensitive.

### What one training step does

The local training code first converts character annotations into BIOES token targets. A single-token entity receives an `S-` target. A multi-token entity receives `B-`, optional `I-`, and `E-` targets. It then uses masked token-level cross-entropy loss. Padding does not contribute to that loss. [2]

During a training step, the model produces a score for every class at every token. Cross-entropy penalizes low probability for the annotated target. Backpropagation calculates how parameters contributed to that error, and AdamW updates the parameters.

With full fine-tuning, the optimizer receives all model parameters in this local implementation. The model can adjust both the label readout and its internal contextual representations. With a frozen-backbone experiment, only the classifier would be updated.

The local training loop does not optimize a learned CRF transition matrix or backpropagate through Viterbi decoding. It optimizes token classification. The decoder's structural rules and calibration biases are separate. A class named `ViterbiCRFDecoder` does not mean that `opf train` performs CRF training.

### What to inspect while learning

Training loss and token accuracy are useful diagnostics, but they are not enough. Most positions may be `O`, so high token accuracy can coexist with poor recall on sensitive spans.

Inspect per-category performance and actual errors. A rare category may need more varied supervision. A category confused with another may need clearer definitions and contrasting examples. Boundary errors may point to inconsistent annotation rules, token alignment, or decoding behavior rather than a failure to recognize the entity type.

Keep the test split out of these decisions. Use training and validation data to choose settings and inspect errors during development.

## 9. Use OPF to fine-tune your own checkpoint

The following commands are templates. Replace `/path/to/...` values with real paths. They are not commands that were executed for this guide.

Use the intended Python environment. From the capstone repository root, an editable installation of the local reference package makes the command refer to the inspected source rather than an unrelated installed release. [2]

```bash
python -m pip install -e models/references/privacy-filter-main
opf train --help
opf eval --help
```

Keep the original checkpoint read-only. After implementing and exporting the zero-update baseline, a full fine-tuning command would look like this.

```bash
opf train /path/to/train.jsonl \
  --checkpoint /path/to/expanded-untrained-checkpoint \
  --validation-dataset /path/to/validation.jsonl \
  --label-space-json data/nvidia-nemotron-pii/fine-tuning-files/label_space.json \
  --output-dir /path/to/finetuned-checkpoint \
  --device cuda \
  --epochs 1 \
  --batch-size 1 \
  --grad-accum-steps 4 \
  --learning-rate 1e-5 \
  --n-ctx 1024
```

These are illustrative smoke-test settings, not recommended final hyperparameters. An epoch still traverses the supplied training data. For an intentionally small check, also use `--max-train-examples` and `--max-validation-examples`.

Starting from the exported expanded checkpoint preserves the head you already evaluated. If its ordered labels match the target label-space JSON, OPF does not rebuild that head again. To perform a normal adaptation without the pretraining evaluation stage, use the original compatible OpenAI checkpoint instead and let OPF rebuild its head during training.

The controls have different purposes.

- `--checkpoint` selects the starting weights, not the output location.
- `--label-space-json` selects the target taxonomy.
- `--validation-dataset` keeps validation separate from the held-out test set.
- `--learning-rate` controls update size.
- `--batch-size` and `--grad-accum-steps` control micro-batches and accumulation.
- `--n-ctx` controls processing-window length. It is not the same thing as changing the model's local attention architecture.
- `--output-param-dtype bf16` optionally changes serialization precision. It does not enable bf16 training.

The local runner uses non-overlapping windows. Very small windows can remove useful context or cut an entity across a window boundary. Choose the context setting deliberately and use consistent settings in comparisons.

Do not size training hardware using inference claims alone. The local runner uses float32 model parameters, gradients, AdamW state, and saved best-state copies. Sparse expert activation does not mean that only the active parameter count needs storage during training.

### What OPF saves

| Generated artifact | Purpose |
|---|---|
| `config.json` | Architecture, parameter dtype, and the resolved label vocabulary |
| `model.safetensors` | The selected model's learned parameters |
| `finetune_summary.json` | Training settings, epoch diagnostics, selected epoch, and head-remapping statistics |
| `USAGE.txt` | Example commands for using the saved checkpoint |

The local runner selects the epoch with the lowest validation loss, or training loss when validation is unavailable. It does not select the best epoch by span F1 or recall. The saved artifacts do not include an optimizer-state resume checkpoint. [2]

## 10. How decoding improves the output without teaching new meanings

Suppose independent token predictions produce this sequence.

```text
B-employee_id   I-customer_reference   O
```

That is not a coherent BIOES entity. It begins one category, switches to the inside of another, and never ends the first.

Independent argmax simply chooses the highest-scoring label at each token. Viterbi decoding instead chooses a high-scoring complete path subject to allowed transitions.

For example, after `B-employee_id`, the local constrained decoder allows `I-employee_id` or `E-employee_id`, not `I-customer_reference`. Valid starts are `O`, `B-*`, or `S-*`. Valid endings are `O`, `E-*`, or `S-*`. These constraints are built from the resolved labels, so you normally do not rewrite them when adding a category. [2]

This can repair structural inconsistencies, but it cannot reliably distinguish two unfamiliar categories whose head rows are identical.

### Calibration adjusts tradeoffs

The local decoder supports six transition biases. These are numeric preferences on allowed transitions, not new neural-network weights learned by the training loop.

| Bias | General tendency when increased, with other scores fixed |
|---|---|
| `transition_bias_background_stay` | Rewards remaining outside entities |
| `transition_bias_background_to_start` | Rewards starting an entity after background |
| `transition_bias_inside_to_continue` | Rewards continuing a multi-token entity |
| `transition_bias_inside_to_end` | Rewards ending a multi-token entity |
| `transition_bias_end_to_background` | Rewards returning to background after a completed entity |
| `transition_bias_end_to_start` | Rewards beginning another entity after a completed entity |

These tendencies interact across the whole path. Increasing the start bias may increase recall and false positives, but it does not guarantee a particular metric change.

The local CLI accepts a calibration file through `--viterbi-calibration-path`. If no explicit path is supplied, it looks for `viterbi_calibration.json` inside the checkpoint directory. If no file is found, transition biases are zero. Viterbi constraints still apply with zero biases.

This is the supported artifact structure.

```json
{
  "operating_points": {
    "default": {
      "biases": {
        "transition_bias_background_stay": 0.0,
        "transition_bias_background_to_start": 0.0,
        "transition_bias_inside_to_continue": 0.0,
        "transition_bias_inside_to_end": 0.0,
        "transition_bias_end_to_background": 0.0,
        "transition_bias_end_to_start": 0.0
      }
    }
  }
}
```

This all-zero file illustrates the format, not a tuned policy. The local schema requires these exact keys and exposes only the `default` operating point. The inspected CLI does not provide an automatic calibration-search command.

To tune decoding, first fix a trained checkpoint. Evaluate candidate bias settings on validation data, compare recall and precision, and choose a policy that meets your requirements. Freeze that choice before the final test evaluation. Do not tune the biases on the held-out test split.

The biases are shared transition preferences, not separate thresholds for every category. A request such as "raise recall only for medical record numbers" is not directly implemented by those six global controls.

### Keep detection and masking policies separate

OpenMed recommends merging overlapping or consecutive spans for masking. That can be useful when the goal is to avoid exposing any part of an identifier. [5]

However, merging adjacent `first_name` and `last_name` predictions changes the boundaries and potentially the category representation. Do not apply a broad masking merge and then report the result as unchanged typed entity predictions.

Keep the original typed spans for classification evaluation. Treat any additional merging or redaction as an explicit downstream policy, and evaluate that policy separately.

## 11. Evaluate what changed, not just whether the score increased

Use the same examples, category definitions, context settings, decoder settings, whitespace policy, and metric definitions when comparing the zero-update checkpoint with the fine-tuned checkpoint.

For the expanded-head baseline, the native CLI supports typed evaluation because that exported checkpoint knows the target label vocabulary.

```bash
opf eval /path/to/test.jsonl \
  --checkpoint /path/to/expanded-untrained-checkpoint \
  --device cuda \
  --n-ctx 1024 \
  --eval-mode typed \
  --decode-mode viterbi \
  --span-metrics-space char \
  --per-class \
  --label-counts \
  --metrics-out /path/to/baseline-metrics.json \
  --predictions-out /path/to/baseline-predictions.jsonl
```

Repeat with the fine-tuned checkpoint and different output filenames. During development, run these comparisons on validation data. Use the held-out Nemotron test set for the final planned comparison, not for iterative model or decoder selection.

For error inspection, OPF also exposes `--preview`, `--preview-example-id`, and `--predictions-token-logprobs-topk`. Token-score diagnostics can help distinguish a confused classifier from a decoder choosing between plausible paths. Those scores are not automatically calibrated probabilities of real-world correctness.

### Original-model comparisons need a different question

The original eight-category model cannot directly produce the full Nemotron taxonomy. Typed evaluation against unsupported category names is rejected by the local preprocessing code.

Use an explicit, defensible mapping for categories both models support, or use `--eval-mode untyped` to ask whether the model detects spans regardless of category.

Those answer different questions. Untyped evaluation cannot demonstrate that the model learned to distinguish `first_name`, `last_name`, and `employee_id`. A broad original category also cannot automatically be treated as equivalent to every finer category that seems related.

### Important metric detail in this local OPF version

Do not describe every OPF span score as exact-boundary F1. The inspected evaluator uses directional containment for its span precision and recall calculations. A prediction contained inside a gold span can count toward precision, while a prediction covering a gold span can count toward recall. It also derives the main gold span sequence through token projection. [2]

This differs from strict matching of the original character boundaries and category. Selecting `--span-metrics-space char` chooses the coordinate space, not an exact-match policy.

For your capstone, keep the primary exact-span evaluation explicit. Compare predicted `(start, end, category)` tuples with the original held-out character annotations using the same evaluator for all models. Label the native OPF containment metrics separately. Also inspect character coverage and boundary errors when considering leakage risk.

Precision describes how many predictions are correct under the chosen matching rule. Recall describes how much of the annotated target information was found. F1 balances the two. For this privacy task, missed spans deserve particular attention, but recall alone is not enough if the model masks most of the document.

## 12. A practical sequence for your capstone and an organization

For your capstone, the next steps can follow a clear experimental order.

1. Keep the existing 55-category label definition and document its meaning and ordering.
2. Verify a native OpenAI starting checkpoint and record its actual label vocabulary.
3. Implement and export the expanded-head checkpoint without optimizer updates.
4. Evaluate that checkpoint as an initialization baseline, not a trained fine-grained model.
5. Start `opf train` from that exact checkpoint and use a separate validation split.
6. Compare uncalibrated decoding first so training is the main changed variable.
7. Tune decoding on validation data as a separate experiment.
8. Freeze the model, taxonomy, and decoding policy before final test evaluation.
9. Compare with the OpenMed baseline using the same evaluation protocol, while reporting that its training history differs.

For an organization, the process is the same in principle. Replace the Nemotron category definitions with the organization's approved span policy. The critical work is agreeing on what counts as each category, supplying consistent supervision, and measuring errors that matter in that setting.

A category is learned from the distinction between examples, not from its name. A better decoder can improve how learned evidence becomes spans, but it is not a replacement for learning that distinction.

Nemotron and the other datasets discussed here are synthetic. Strong results on them are evidence about those evaluations, not proof of performance on an organization's documents or a guarantee of anonymization or compliance. Production use needs authorized in-domain validation, suitable access controls, and a broader privacy process. [1, 2, 5]

## References

[1] NVIDIA. (n.d.). *Nemotron-PII* [Data set]. Hugging Face. https://huggingface.co/datasets/nvidia/Nemotron-PII

[2] OpenAI. (n.d.-a). *openai/privacy-filter* [Source code and documentation]. GitHub. https://github.com/openai/privacy-filter

[3] OpenAI. (n.d.-b). *Privacy Filter* [Model]. Hugging Face. https://huggingface.co/openai/privacy-filter

[4] OpenMed. (n.d.). *label_space_fine_v1.json* [Label-space configuration]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2/blob/main/label_space_fine_v1.json

[5] OpenMed. (2026). *OpenMed/privacy-filter-nemotron-v2: Second-generation Nemotron-schema privacy filter* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2
