## Technical Challenge: Fine-Tuning and Evaluating on a Rented GPU

**Challenge.** Fine-tuning OpenAI Privacy Filter (OPF) took research to set up. Fine-tuning changes every weight in the model, so it needs a graphics processing unit (GPU) with a lot of memory. My fine-tuning data, which I converted from NVIDIA's Nemotron-PII dataset, has a [training file](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/train.jsonl) and a [test file](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/test.jsonl) with 100,000 records each. Training and evaluating on that much data was more than my computer could handle.

**Resolution.** I read OpenAI's fine-tuning guide and looked at my options for renting a GPU. I chose Runpod, which rents GPUs by the second, and used one NVIDIA A100 with 80 gigabytes (GB) of GPU memory for about $2.20 per hour. I controlled the rented machine from Visual Studio Code (VS Code) on my laptop. I ran a small test training job before the full run to check that everything worked. I ran both the training and the evaluations on Runpod and wrote guides for each so I and others can repeat them.

| Path | Description |
| --- | --- |
| [Runpod training guide](../opf-model-training-with-runpod/README.md) | Why I used a cloud GPU and how I set up, ran, and downloaded the training |
| [Choosing a GPU](../opf-model-training-with-runpod/01-create-pod.md#3-choose-a-gpu) | The GPUs I tried and what I learned when picking one |
| [Runpod evaluation guide](../opf-model-evaluation-with-runpod/README.md) | How I scored my model and OpenMed v2 on the full test file |
| [Training summary](../../models/opf_pii_phi_fine_tuned/opf-info/ckpt/finetune_summary.json) | The record of the training split and the checkpoint I kept |
| [bretttay24/opf_pii_phi](https://huggingface.co/bretttay24/opf_pii_phi) | My fine-tuned model from the training run, published on Hugging Face |
| [bretttay24/nemotron-pii-opf](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf) | My converted training and test files, published on Hugging Face |
| [OpenAI's fine-tuning guide](https://github.com/openai/privacy-filter/blob/main/FINETUNING.md) | OpenAI's instructions for `opf train` |
