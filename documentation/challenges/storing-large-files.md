# Technical Challenge: Storing Large Files

**Challenge.** A single file above 100 MiB can't be pushed to GitHub [1]. I kept my model weights, data files, and evaluation predictions on my computer, and several were too large to push. I left them out of git, but my notebooks and guides still pointed to them, so readers on GitHub couldn't open them.

**Resolution.** I moved the files I could share to Hugging Face, which is built to host model weights and datasets, and linked them from GitHub. I confirmed that the uploaded weights matched my local files. The Parquet files belong to NVIDIA, so I link to their copy instead of uploading my own.

| File | Where it lives now |
| --- | --- |
| OPF checkpoint weights (2.8 GB) | [model.safetensors](https://huggingface.co/bretttay24/opf_pii_phi/blob/main/model.safetensors) in my model repository |
| Transformers weights (2.8 GB) | [transformers/model.safetensors](https://huggingface.co/bretttay24/opf_pii_phi/blob/main/transformers/model.safetensors) in my model repository |
| Converted training data (JSONL) | [train.jsonl](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/train.jsonl) in my dataset repository |
| Converted test data (JSONL) | [test.jsonl](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf/blob/main/data/test.jsonl) in my dataset repository |
| Original training data (Parquet) | [train-00000-of-00001.parquet](https://huggingface.co/datasets/nvidia/Nemotron-PII/blob/main/data/train-00000-of-00001.parquet) in NVIDIA's dataset repository |
| Original test data (Parquet) | [test-00000-of-00001.parquet](https://huggingface.co/datasets/nvidia/Nemotron-PII/blob/main/data/test-00000-of-00001.parquet) in NVIDIA's dataset repository |
| Evaluation predictions (JSONL) | Still only on my computer. I have not published them. |

## References

[1] GitHub. (n.d.). *About large files on GitHub*. GitHub Docs. https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github
