# Fine-Tuning OpenAI Privacy Filter on Runpod

This guide shows how I fine-tuned the OpenAI Privacy Filter (OPF) model on a rented cloud computer from Runpod. I controlled everything from Visual Studio Code (VS Code) on my own laptop. 

> [!NOTE]
> This is a growing project. The setup, smoke test, and full training steps are documented. The download, evaluation, and analysis sections are placeholders that I will fill in as the project moves forward.

## What the Project Does

OPF is an open model from OpenAI. It finds and masks personally identifiable information (PII) in text, such as names, email addresses, and phone numbers [1]. The model has 1.5 billion parameters in total, but only about 50 million of them are active for each piece of text it reads [1].

Fine-tuning means taking a model that is already trained and training it a little more on your own labeled examples. In this project I fine-tuned OPF on the Nemotron-PII dataset from NVIDIA [3]. The dataset is fully synthetic, so it contains no real personal data. I used a custom label file so the model learns the 55 fine-grained PII categories in that dataset instead of its 8 default categories [1].

## Why a Cloud GPU

A GPU is a processor built to do many math operations at the same time. Training a model needs a lot of that kind of math.

My training file has 100,000 examples and my test file has another 100,000 examples. That is too much to train on a laptop in a reasonable time. Runpod rents GPUs by the second. I rented one NVIDIA A100 with 80 gigabytes (GB) of GPU memory for about $2.20 per hour.

## How the Pieces Fit Together

The training runs on the Runpod machine. My laptop only shows a window into it.

```text
Your laptop                                   Runpod pod
+---------------------------+                 +-------------------------------+
| VS Code window            |  -- SSH -->     | NVIDIA A100 GPU               |
| (you type and click here) |                 | /workspace files, Python, opf |
+---------------------------+                 | training runs here            |
                                              +-------------------------------+
```

Secure Shell (SSH) is the secure connection between the two machines. A pod is Runpod's name for one rented machine.

## What You Need

- A Runpod account with some credit added
- VS Code installed on your computer
- An SSH key, which [Step 1](01-create-pod.md) shows you how to make
- Your training and test data in JavaScript Object Notation (JSON) Lines format (JSONL), where each line is one JSON record
- A label space JSON file, if you use custom labels like I did

## Guide Steps

| Path | Description |
| --- | --- |
| [01-create-pod.md](01-create-pod.md) | Make an SSH key, add it to Runpod, and deploy a GPU pod |
| [02-connect-vscode.md](02-connect-vscode.md) | Install the Remote - SSH extension, connect VS Code to the pod, and open `/workspace` |
| [03-setup-and-smoke-test.md](03-setup-and-smoke-test.md) | Check the GPU, install OPF, add the data, and run a small test training job |
| [04-train-with-tmux.md](04-train-with-tmux.md) | Run the full training inside a terminal multiplexer (tmux) session, monitor it, and plan the download and evaluation |

The screenshots live in the `images` folder next to these files.

## Command Summary

These are the commands I ran on the pod, in order. Each step page explains what they do.

```bash
# Step 3. Go to the workspace and download the OPF code
cd /workspace
git clone https://github.com/openai/privacy-filter

# Step 3. Smoke test the GPU
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"

# Step 3. Install OPF, then check the GPU again
cd /workspace/privacy-filter
pip install -e .
python -c "import torch; print(torch.cuda.is_available())"

# Step 3. Read the training options
opf train --help

# Step 3. Check the label file (the first label must be "O")
python -c "import json; d=json.load(open('/workspace/data/fine-tuning-files/label_space.json')); print(list(d)); print(d.get('span_class_names', [])[:5])"

# Step 3. Smoke test training on 1,000 examples
cd /workspace
time opf train /workspace/data/fine-tuning-files/train.jsonl \
  --validation-dataset /workspace/data/fine-tuning-files/test.jsonl \
  --max-train-examples 1000 \
  --max-validation-examples 200 \
  --label-space-json /workspace/data/fine-tuning-files/label_space.json \
  --epochs 1 \
  --output-dir /workspace/ckpt_test

# Step 4. Start a tmux session, then run the full training inside it
tmux new -s train
cd /workspace
opf train /workspace/data/fine-tuning-files/train.jsonl \
  --validation-dataset /workspace/data/fine-tuning-files/test.jsonl \
  --max-validation-examples 10000 \
  --label-space-json /workspace/data/fine-tuning-files/label_space.json \
  --epochs 5 \
  --learning-rate 1e-4 \
  --weight-decay 0.0 \
  --output-param-dtype bf16 \
  --output-dir /workspace/ckpt 2>&1 | tee /workspace/train.log
```

## Project Status

- [x] Create a Runpod pod with an A100 GPU
- [x] Connect VS Code to the pod
- [x] Install OPF and run the smoke test
- [x] Start the full 5-epoch training run
- [ ] Download the trained model and training log
- [ ] Plot training and validation curves
- [ ] Evaluate my best model on the full 100,000-example test set
- [ ] Evaluate the published OpenMed privacy-filter-nemotron-v2 model on the same test set [2]
- [ ] Compare the two models and analyze the results

## References

[1] OpenAI. (n.d.). *OpenAI Privacy Filter* [Computer software]. GitHub. https://github.com/openai/privacy-filter

[2] OpenMed. (n.d.). *privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2

[3] Steier, A., Manoel, A., Haushalter, A., & Van Segbroeck, M. (2025). *Nemotron-PII: Synthesized data for privacy-preserving AI* [Data set]. NVIDIA. https://huggingface.co/datasets/nvidia/Nemotron-PII
