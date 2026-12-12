# Step 3. Set Up the Pod and Run a Smoke Test

A smoke test is a small, quick run that checks everything works before you spend money on the real job. In this step I check the graphics processing unit (GPU), install the OpenAI Privacy Filter (OPF) code, add my data, and train on only 1,000 examples.

Every command on this page runs in the Visual Studio Code (VS Code) terminal that is connected to the pod, as set up in [Step 2](02-connect-vscode.md).

[Back to the guide overview](README.md)

## 1. Go to the Workspace and Download the OPF Code

A new terminal can start at `/`, which is the top folder of the whole system. The prompt then ends in `:/#`. Move into the workspace folder and copy the OPF code from GitHub [1].

```bash
cd /workspace
git clone https://github.com/openai/privacy-filter
```

`git clone` downloads the whole repository into a new folder named `privacy-filter`.

## 2. Smoke Test the GPU

First, ask the machine which GPU it has.

```bash
nvidia-smi
```

This is the important part of my output.

```text
| NVIDIA-SMI 595.112.07             Driver Version: 595.112.07     CUDA Version: 13.2     |
|   0  NVIDIA A100-SXM4-80GB          On  |   00000000:90:00.0 Off |                    0 |
| N/A   35C    P0             65W /  400W |       0MiB /  81920MiB |      0%      Default |
```

- `NVIDIA A100-SXM4-80GB` confirms the GPU model.
- `0MiB / 81920MiB` shows that none of the 80 gigabytes (GB) of GPU memory is in use yet.
- `CUDA Version: 13.2` is the newest version of Compute Unified Device Architecture (CUDA) that the GPU driver supports. CUDA is NVIDIA's software layer that lets programs like PyTorch run on the GPU.

Next, check that PyTorch can actually use the GPU.

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

It should print `True`.

> [!WARNING]
> `nvidia-smi` only proves the machine can see the GPU. The Python check proves PyTorch can use it. On my first pod, an RTX PRO 6000, `nvidia-smi` looked fine but the Python check printed `False` with the message `CUDA unknown error`. The software versions matched, so the problem was that machine. I terminated the pod and deployed a new one. If a fresh pod prints `False`, terminate it right away. It only costs a few cents.

## 3. Install OPF

```bash
cd /workspace/privacy-filter
pip install -e .
```

- `pip install` reads the project's `pyproject.toml` file and installs OPF along with the packages it depends on.
- `-e` means an editable install. Python uses the code in this folder directly instead of making a separate copy.
- The `.` means "the project in the current folder".

The install adds a new `opf` command. It works from any folder on the pod.

I did not create a virtual environment. The pod is a temporary machine used for this one job, so installing straight into its Python is fine.

Then check the GPU again.

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Installing packages can replace the PyTorch version, and a mismatched version may no longer reach the GPU. Seeing `True` again means the install did not break anything.

## 4. Add the Fine-Tuning Files

My data lives in my project inside Windows Subsystem for Linux (WSL). I copied it to the pod with Windows File Explorer.

1. Open Windows File Explorer and go to the project folder inside WSL. The address starts with `\\wsl.localhost\Ubuntu\home\`.
2. Select the `fine-tuning-files` folder and press Ctrl+C.
3. In the VS Code window connected to the pod, create a folder named `data` inside `/workspace`.
4. Select the `data` folder in the Explorer panel and press Ctrl+V.

> [!TIP]
> Copy from Windows File Explorer, not from a second VS Code window that is connected to WSL. When I dragged files between two VS Code windows, the pod window could not read the WSL paths and showed an `ENOENT: no such file or directory` error.

After the copy, the workspace looks like this.

```text
/workspace/
├── privacy-filter/          <- OPF code from GitHub
└── data/
    └── fine-tuning-files/
        ├── label_space.json <- custom label list
        ├── train.jsonl      <- 100,000 training examples
        └── test.jsonl       <- 100,000 test examples
```

JavaScript Object Notation (JSON) is a common text format for structured data. The data files use JSON Lines (JSONL), where each line is one JSON record. Each record holds a piece of text and the spans of personally identifiable information (PII) inside it.

## 5. Read the Training Options

```bash
opf train --help
```

This prints every option for `opf train`. These are the ones I used.

| Option | What it does |
| --- | --- |
| `dataset` | The training file. It is the first value after `opf train` and has no flag name. |
| `--validation-split` | Fraction of the training records to set aside for validation |
| `--shuffle-seed` | Keeps the split repeatable for the same input records |
| `--max-train-examples` | Loads only this many training examples. I used it for the smoke test. |
| `--label-space-json` | A JSON file that defines custom labels |
| `--epochs` | How many full passes to make through the training data |
| `--learning-rate` | How big each update to the model's weights is |
| `--weight-decay` | A setting that gently pulls weights toward zero to limit overfitting |
| `--output-param-dtype` | The number format used when saving the trained weights |
| `--output-dir` | The folder where the trained model is saved |

An epoch is one full pass through all of the training examples. Overfitting means the model memorizes the training data and does worse on new data.

## 6. Check the Label File

The help text says that when a label file sets `span_class_names`, the first entry must be `O`. The `O` label means "outside", which marks text that is not PII. This one-line check prints the file's keys and its first five labels.

```bash
python -c "import json; d=json.load(open('/workspace/data/fine-tuning-files/label_space.json')); print(list(d)); print(d.get('span_class_names', [])[:5])"
```

The second line of output should start with `['O', ...`.

## 7. Smoke Test the Training

Use a small sample of the training file for one epoch. Set aside 10% of the sample for validation and leave the test file for the final evaluation. The smoke test writes to its own checkpoint folder.

```bash
cd /workspace
time opf train /workspace/data/fine-tuning-files/train.jsonl \
  --max-train-examples 1000 \
  --validation-split 0.10 \
  --shuffle-seed 0 \
  --label-space-json /workspace/data/fine-tuning-files/label_space.json \
  --epochs 1 \
  --output-dir /workspace/ckpt_test
```

The `\` at the end of each line tells the terminal that the command continues on the next line.

The output below is from my earlier smoke test, which used 200 test records for validation. It shows what a completed run looks like. The counts, scores, and timing are not results from the training-only command above.

```text
Default OPF checkpoint not found at /root/.opf/privacy_filter. Downloading from HuggingFace repo 'openai/privacy-filter' to /root/.opf/privacy_filter.
Download complete: /root/.opf/privacy_filter ... 2.80GB / 2.80GB
info: rebuilt output head for target label space (221 labels; copied_rows=221; exact=5; fallback=216)
training plan: epochs=1 train_examples=1000 train_windows=1000 validation_examples=200 validation_windows=200 progress_interval_s=15.0
train progress: epoch=1/1 batch=145/250 ... train_loss=1.311527 train_token_accuracy=0.8182 eta_epoch=00:11 eta_total=00:11
train progress: epoch=1/1 batch=250/250 ... train_loss=1.058789 train_token_accuracy=0.8406 eta_epoch=00:00 eta_total=00:00
epoch 1/1: train_loss=1.058789 val_loss=0.730418 val_token_accuracy=0.8571 optimizer_steps=250
finetune complete
output_checkpoint: /workspace/ckpt_test
best_epoch: 1 validation_loss: 0.730418

real    0m50.609s
```

### How to Read the Output

- **Model download.** The first run downloads the 2.80 GB base model to `/root/.opf/privacy_filter`. Later runs on the same pod reuse it.
- **221 labels.** OPF tags every token with a position tag. The tags are Begin, Inside, End, and Single, plus `O` for text that is not PII. My label file has 55 PII categories, and 55 categories times 4 position tags plus `O` gives 221 output labels.
- **Training loss went down.** It fell from 1.31 to 1.06 during the epoch, which means the model was learning.
- **Validation results.** After 1,000 examples the validation loss was 0.73 and the validation token accuracy was about 86%.
- **Time.** The whole command took about 50 seconds. About 25 seconds of that was training. The rest was the download and startup.


## Next Step

[Step 4. Train the Full Model](04-train-with-tmux.md)

## References

[1] OpenAI. (n.d.). *OpenAI Privacy Filter* [Computer software]. GitHub. https://github.com/openai/privacy-filter
