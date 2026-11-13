# Privacy Filter fine-tuning setup

The goal is to fine-tune OpenAI Privacy Filter on the synthetic NVIDIA Nemotron-PII dataset. The trained checkpoint will be saved in `models/opf_pii_phi`. A checkpoint contains the model weights and the configuration needed to load them.

The commands below describe the setup and planned training workflow. They do not establish that training or evaluation has completed.

## Install the local package

Run commands from the repository root.

```bash
uv add --editable ./models/references/privacy-filter-main
```

Editable installation makes the local source available as the `opf` package and command. Source changes are reflected without reinstalling.

The current [project configuration](../pyproject.toml) already includes `opf` as an editable workspace dependency. There is no need to repeat the installation command before each training run.

Inspect the available commands without starting training.

```bash
uv run opf train --help
uv run opf eval --help
```

## Training inputs

| Path | Description |
|---|---|
| [train.jsonl](../data/nvidia-nemotron-pii/fine-tuning-files/train.jsonl) | Prepared synthetic training records with span annotations. |
| [test.jsonl](../data/nvidia-nemotron-pii/fine-tuning-files/test.jsonl) | Held-out records reserved for final evaluation. |
| [label_space.json](../data/nvidia-nemotron-pii/fine-tuning-files/label_space.json) | Input that defines the target entity categories. |

The label-space file is a training input, not a training output. Keep it alongside the prepared dataset. Pass it through `--label-space-json` so training uses the expanded category set instead of the base model's categories.

The file lists `O` first, followed by the entity categories. `O` marks text outside an entity. Training expands the categories into Begin, Inside, Outside, End, and Single (BIOES) token labels.

## Source code, base weights, and trained weights

These are separate locations with different purposes.

- `models/references/privacy-filter-main` contains the local model source code.
- `~/.opf/privacy_filter` is the default location for downloaded base weights.
- `models/opf_pii_phi` is the intended output location for the fine-tuned checkpoint.

When `--checkpoint` is omitted, OpenAI Privacy Filter first checks `OPF_CHECKPOINT`. If that environment variable is not set, it uses the default checkpoint location. If the default directory does not exist, it downloads the base checkpoint from `openai/privacy-filter` on Hugging Face [1].

This explains why a training command can create files outside the repository. `--output-dir` controls the trained checkpoint destination, not the base-model download destination.

It is fine to leave the base weights in the default location. Future runs reuse them.

To keep the base weights inside the project, wait for the download to finish and stop any process using the checkpoint before moving the completed directory to `models/opf_base`. Then add the following argument to training commands.

```bash
--checkpoint models/opf_base
```

This argument must point to an existing checkpoint containing its configuration and weights. It does not redirect an automatic download into a missing directory. The source-code directory is not a substitute for a checkpoint.

## Start with a smoke test

A smoke test checks that the package, data, and hardware can complete a small training run.

```bash
uv run opf train \
  data/nvidia-nemotron-pii/fine-tuning-files/train.jsonl \
  --label-space-json data/nvidia-nemotron-pii/fine-tuning-files/label_space.json \
  --output-dir models/opf_pii_phi_smoke \
  --max-train-examples 100 \
  --validation-split 0.1 \
  --batch-size 1 \
  --n-ctx 512 \
  --epochs 1 \
  --device cuda
```

The output directory must be absent or empty. If a previous smoke test has already written files there, choose a new output directory. Do not overwrite a checkpoint you want to keep.

This run caps the number of loaded training examples at 100 and reserves 10% for validation. It does not use the held-out test file. A successful smoke test does not establish full-run speed or model quality.

## Train the intended checkpoint

After checking hardware feasibility, use the following as a starting configuration.

```bash
uv run opf train \
  data/nvidia-nemotron-pii/fine-tuning-files/train.jsonl \
  --label-space-json data/nvidia-nemotron-pii/fine-tuning-files/label_space.json \
  --output-dir models/opf_pii_phi \
  --validation-split 0.1 \
  --epochs 1 \
  --device cuda
```

This is not a tuned configuration. It uses the local command's default batch size and context settings. Those settings may require more memory than the smoke test.

The local training implementation selects the best epoch by validation loss when validation is available. It writes the following files into the output directory.

```text
models/opf_pii_phi/
  config.json
  model.safetensors
  finetune_summary.json
  USAGE.txt
```

The generated `config.json` includes the resolved label definitions. The saved checkpoint does not need a separate copy of the input label-space file.

Keep the held-out test split out of training and model selection. After training, evaluate on that split and report precision, recall, and F1, with particular attention to recall. Results on synthetic data do not establish real-world performance.

## Local hardware cautions

The model has about 1.5 billion total parameters, with about 50 million active per token [1]. Low inference requirements do not imply low training requirements.

The local training implementation converts the model to 32-bit floating point and trains all parameters with AdamW. It also keeps a copy of the best model state in system memory.

A rough budget for weights, gradients, and two optimizer states is about 24 GB before activations, temporary buffers, and graphics processing unit (GPU) overhead. This is an estimate, not a measured peak for this implementation.

An 8 GB or 16 GB GPU is likely insufficient for this training path. A 24 GB GPU is tight, and even a 48 GB GPU should be tested before a full run. Smaller batches and context windows reduce activation memory but do not remove the parameter and optimizer costs.

No hardware capacity, training duration, or full-run success is established by these notes.

## References

[1] OpenAI. (n.d.). *Privacy Filter* [Source code]. GitHub. https://github.com/openai/privacy-filter
