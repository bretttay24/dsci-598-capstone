# Fine-Tuning OpenAI Privacy Filter on Runpod

This guide shows how I fine-tuned the OpenAI Privacy Filter (OPF) model on a rented cloud computer from Runpod. I controlled everything from Visual Studio Code (VS Code) on my own laptop. 

> [!NOTE]
> I used 90,000 training records to fine-tune the model and the remaining 10,000 training records to choose the checkpoint. I kept the test file separate for [evaluation](../opf-model-evaluation-with-runpod/README.md).

## What the Project Does

OPF is an open model from OpenAI. It finds and masks personally identifiable information (PII) in text, such as names, email addresses, and phone numbers [1]. The model has 1.5 billion parameters in total, but only about 50 million of them are active for each piece of text it reads [1].

Fine-tuning means taking a model that is already trained and training it a little more on your own labeled examples. In this project I fine-tuned OPF on the Nemotron-PII dataset from NVIDIA [2]. The dataset is fully synthetic, so it contains no real personal data. I used a custom label file so the model learns the 55 fine-grained PII categories in that dataset instead of its 8 default categories [1].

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
| [04-train-with-tmux.md](04-train-with-tmux.md) | Run the full training inside a terminal multiplexer (tmux) session, monitor it, and copy the results to my computer |

The screenshots live in the `images` folder next to these files.

## Project Status

- [x] Create a Runpod pod with an A100 GPU
- [x] Connect VS Code to the pod
- [x] Install OPF and run the smoke test
- [x] Finish the full five-epoch training run
- [x] Download the checkpoint with its [training summary](../../models/opf_pii_phi_fine_tuned/opf-info/ckpt/finetune_summary.json) and the [training log](../../models/opf_pii_phi_fine_tuned/opf-info/train.log)
- [ ] Plot training and validation curves

The evaluation of the trained model is tracked in the [evaluation guide](../opf-model-evaluation-with-runpod/README.md).

## References

[1] OpenAI. (n.d.). *OpenAI Privacy Filter* [Computer software]. GitHub. https://github.com/openai/privacy-filter

[2] Steier, A., Manoel, A., Haushalter, A., & Van Segbroeck, M. (2025). *Nemotron-PII: Synthesized data for privacy-preserving AI* [Data set]. NVIDIA. https://huggingface.co/datasets/nvidia/Nemotron-PII
