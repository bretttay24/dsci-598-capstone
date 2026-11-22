# Step 2. Evaluate OpenMed v2

In this step I score OpenMed's published model on the same 100,000 test examples, with the same command I used for my own model [1].

> [!NOTE]
> Placeholder. These are the planned steps. I have not run the full evaluation yet.

[Back to the guide overview](README.md)

## Before You Start

`opf eval` only reads opf format, and OpenMed publishes its model only in Transformers format. I converted it first with the [conversion guide](../converting-model-formats/transformers-to-opf.md). The converted checkpoint is in `models/privacy-filter-nemotron-v2/opf-info/ckpt/` on my computer. It holds two files, `model.safetensors` and `config.json`.

Like my own checkpoint, it has no `viterbi_calibration.json` file. Both models are therefore decoded with the same neutral settings.

## 1. Copy the Checkpoint to the Pod

Copy the checkpoint folder to `/workspace/openmed_ckpt/` on the pod. I use the same method as for the data files in [Step 3 of the training guide](../opf-model-trianing-with-runpod/03-setup-and-smoke-test.md#4-add-the-fine-tuning-files). The weights file is about 2.8 gigabytes (GB), so the copy takes a while.

Then check the file size on the pod.

```bash
ls -l /workspace/openmed_ckpt
```

`model.safetensors` should be exactly 2,799,224,616 bytes. A smaller file means the copy did not finish.

## 2. Start a tmux Session

```bash
tmux new -s eval_openmed
```

## 3. Run the Evaluation

```bash
mkdir -p /workspace/eval_openmed

opf eval /workspace/data/fine-tuning-files/test.jsonl \
  --checkpoint /workspace/openmed_ckpt \
  --eval-mode typed \
  --per-class \
  --label-counts \
  --metrics-out /workspace/eval_openmed/openmed_metrics.json \
  --predictions-out /workspace/eval_openmed/openmed_predictions.jsonl \
  --timings-out /workspace/eval_openmed/openmed_timings.json \
  --progress-every 10000 2>&1 | tee /workspace/eval_openmed/openmed_eval.log
```

The options are the same as in [Step 1](01-evaluate-my-model.md#2-run-the-evaluation). Only the checkpoint folder and the output file names are different. The two models have the same size, so this run should also take about 34 minutes.

## 4. Check That the Run Looks Right

Right after the conversion, I scored the converted model on the first 500 test examples on my laptop. It reached a span F1 of 0.953. The full run should land in the same general range. A much lower score would point to a broken copy of the checkpoint.

## 5. Copy the Results

Copy the four files from `/workspace/eval_openmed/` to `models/privacy-filter-nemotron-v2/opf-info/opf-eval-openmed/` on my computer. That mirrors the layout of my own model's results. Then terminate the pod as described in the [training guide](../opf-model-trianing-with-runpod/04-train-with-tmux.md#7-stop-the-pod).

## Results

> [!NOTE]
> Placeholder. I will add the top-level scores after the run.

[Back to the guide overview](README.md)

## References

[1] OpenMed. (n.d.). *privacy-filter-nemotron-v2* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2
