# Step 4. Train the Full Model

In this step I fine-tune the OpenAI Privacy Filter (OPF) model on all of my Nemotron-PII training data. Nemotron-PII is a synthetic dataset of personally identifiable information (PII). The full run takes hours on the pod's graphics processing unit (GPU), so it has to keep going even if my laptop sleeps or my Wi-Fi drops. This page explains how I used a terminal multiplexer (tmux) to protect the run, how I check on it, and what comes next once it finishes.

[Back to the guide overview](README.md)

## Why tmux Is Necessary

My Visual Studio Code (VS Code) window talks to the pod through a Secure Shell (SSH) connection. A normal VS Code terminal depends on that connection. If the connection drops, the terminal closes and anything running in it stops. For a training run that lasts several hours, that would throw away all the progress.

tmux is a program that runs terminal sessions on the pod itself. A tmux session keeps running after you disconnect, and you can reconnect to it later. It is like leaving the training running in a room on the pod instead of carrying it around on your laptop.

| What happens | Normal terminal | Training inside tmux | Files on the pod |
| --- | --- | --- | --- |
| You close your laptop, lose Wi-Fi, or close VS Code | Stops | Keeps running | Kept |
| You stop the pod | Stops | Stops | Erased |
| You terminate the pod | Stops | Stops | Erased |

The files are erased when the pod stops because my pod has no volume, and the container disk is cleared when a pod stops [4]. The pod also keeps billing every second it is running, whether or not you are connected.

### The tmux Commands I Use

| What you want to do | Command |
| --- | --- |
| Start a session named `train` | `tmux new -s train` |
| Leave the session running in the background | Press Ctrl+B, let go, then press D |
| Go back into the session later | `tmux attach -t train` |
| List the sessions that are running | `tmux ls` |
| Scroll up through the output | Press Ctrl+B, then `[`, use the arrow keys, and press `q` when done |

Leaving a session running in the background is called detaching. Going back in is called attaching. Detaching is optional. If training is running inside tmux, it keeps going whether you detach first or simply close VS Code.

## 1. Start a tmux Session

```bash
tmux new -s train
```

The terminal looks almost the same, but a green bar appears at the bottom. The green bar tells you that you are inside tmux.

> [!TIP]
> If the terminal says `tmux: command not found`, install it with `apt-get update && apt-get install -y tmux` and try again.

## 2. Start the Full Training Run

Inside the tmux session, run the full training command.

```bash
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

<img src="images/tmux_training_terminal_command.png" alt="VS Code terminal inside a tmux session with the full opf train command entered" width="800">

### What Changed From the Smoke Test

- **No `--max-train-examples`.** The run uses all 100,000 training examples.
- **`--max-validation-examples 10000`.** After each epoch, the model is scored on 10,000 test examples. Scoring does not train the model, so it is much faster than training.
- **`--epochs 5`.** The model makes 5 full passes through the training data.
- **`--learning-rate 1e-4` and `--weight-decay 0.0`.** These settings, along with the 5 epochs, follow the recipe that OpenMed published for a full fine-tune of OPF on the same Nemotron-PII data [2].
- **`--output-param-dtype bf16`.** The trained weights are saved in 16-bit brain floating point (bf16), a number format that takes half the space of the usual 32-bit format. The OpenMed recipe also trained in bf16 [2].
- **`2>&1 | tee /workspace/train.log`.** `2>&1` sends error messages to the same place as normal output. `tee` shows the output on screen and also saves it to `train.log`, so the scores can be plotted later.

> [!IMPORTANT]
> Known limitation. I used test.jsonl as the validation dataset, so the same 10,000 test examples were scored after every epoch. The model never trained on them, but their scores were used to pick the best epoch. That means results on the full test set would be slightly optimistic. A cleaner setup holds out validation data from train.jsonl with --validation-split and leaves the test file untouched. For final results I plan to evaluate on the 90,000 test examples that were not used for validation.

### Why 5 Epochs and Not 2

The model is only scored on the validation data at the end of each epoch. Two epochs would give only two points on each curve, which is not enough to see overfitting. Overfitting means the model starts memorizing the training data. It shows up when the validation loss stops falling and starts to rise while the training loss keeps falling. Five epochs give five points, which is enough to see that pattern.

The smoke test printed a `best_epoch` line, so OPF tracks which epoch had the lowest validation loss. I still need to confirm in `finetune_summary.json` which epoch's weights end up saved.

## 3. Leave It Running

Once the first `train progress` line appears, press Ctrl+B, then D. You return to a normal terminal and the training keeps going. You can close VS Code or your laptop.

## 4. Check on the Run

Reconnect with VS Code by clicking `workspace [SSH: ...]` under **Recent** on the welcome page. Then open a terminal and use any of these.

```bash
# Watch the log as it grows. Ctrl+C stops watching, not training.
tail -f /workspace/train.log

# Show only the end-of-epoch scores
grep "^epoch" /workspace/train.log

# Jump back into the live training session
tmux attach -t train

# Watch GPU use, refreshing every second. Ctrl+C to exit.
watch -n 1 nvidia-smi
```

The `eta_total` value in each `train progress` line shows how much time is left.

The Runpod **Pods** page also shows live use. During my run the GPU was at 91% utilization and was using 30% of its memory, which is about 24 gigabytes (GB) of the 80 GB.

<img src="images/runpod_running.png" alt="Runpod Pods page showing the opf_training pod with 91 percent GPU utilization, 30 percent GPU memory, and a cost of 2.20 dollars per hour" width="800">

## 5. Results

> [!NOTE]
> Placeholder. The full run has not finished yet. I will fill in this section when it does.

| Epoch | Training loss | Validation loss | Validation token accuracy |
| --- | --- | --- | --- |
| 1 | Pending | Pending | Pending |
| 2 | Pending | Pending | Pending |
| 3 | Pending | Pending | Pending |
| 4 | Pending | Pending | Pending |
| 5 | Pending | Pending | Pending |

- Total training time is pending.
- Total cost is pending.
- Best epoch is pending.

I plan to plot training loss and validation loss for each epoch from `train.log` to check for overfitting.

## 6. Copy the Results to My Computer

> [!NOTE]
> Placeholder. These are the planned steps. I have not run them yet.

The pod has no volume, so everything must be copied off before the pod is stopped. These are the files to keep.

| Path on the pod | What it holds |
| --- | --- |
| `/workspace/ckpt/` | The trained model, including `config.json`, `model.safetensors`, `finetune_summary.json`, and `USAGE.txt` |
| `/workspace/train.log` | Everything the training run printed, used for plotting |
| Evaluation output files | Scores from the full test set, once those runs exist |

There are two planned ways to copy them.

- **VS Code.** Right-click a file or folder in the Explorer panel and choose **Download**. This saves to a Windows folder. Then move the files into the Windows Subsystem for Linux (WSL) project through File Explorer at `\\wsl.localhost\Ubuntu\home\...`.
- **Secure Copy Protocol (SCP) from the WSL terminal.** SCP copies files over SSH. The exposed Transmission Control Protocol (TCP) connection supports it [3]. Replace `PORT` and `POD_IP` with the values from the pod's **Connect** tab.

```bash
scp -P PORT -r root@POD_IP:/workspace/ckpt ./
scp -P PORT root@POD_IP:/workspace/train.log ./
```

The SCP commands use the WSL key, which is also saved in my Runpod account.

> [!WARNING]
> Check that the files arrived and that `model.safetensors` has a reasonable size before you stop the pod. After the pod stops, the files are gone.

## 7. Evaluate on the Full Test Set

> [!NOTE]
> Placeholder. This part of the project is planned but not started.

I plan to use the same A100 pod to score two models on all 100,000 test examples.

- My best checkpoint from this training run
- OpenMed's published `privacy-filter-nemotron-v2` model, which uses the same Nemotron label schema [1]

Then I will copy the evaluation outputs to my computer, plot the results, and compare the two models. The first step will be reading the evaluation options.

```bash
opf eval --help
```

The commands for this section will be added once I run them.

## 8. Stop the Pod

Only after the files are safely on your computer, go to the Runpod **Pods** page and terminate the pod. With no volume there is nothing left on the pod to keep, and a terminated pod stops all billing.

[Back to the guide overview](README.md)

## References

[1] OpenMed. (n.d.). *privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2

[2] OpenMed. (2026). *OpenMed/privacy-filter-nemotron: Fine-grained PII extraction with 55 categories* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron

[3] Runpod. (n.d.-a). *Connect to a Pod with SSH*. Runpod Documentation. https://docs.runpod.io/pods/configuration/use-ssh

[4] Runpod. (n.d.-b). *Storage options*. Runpod Documentation. https://docs.runpod.io/pods/storage/types
