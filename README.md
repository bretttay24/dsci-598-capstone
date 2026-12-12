# Fine-Tuning OpenAI Privacy Filter for PII and PHI Detection

*M.S. in Artificial Intelligence Capstone | Maryville University*

Personally identifiable information (PII), such as a name or email address, can identify a person. Protected health information (PHI) is health information that can be linked to a person. My goal is to keep both out of text that AI systems read and send. I approached that goal in three phases.

1. **Build the model.** I fine-tuned [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter) (OPF) to detect the 55 categories in NVIDIA's Nemotron-PII dataset and evaluated it [3, 4]. This is the core of the project.
2. **Add the model to Presidio.** Presidio is an open-source framework that finds and masks sensitive data [1]. I wrapped my model as a Presidio recognizer so it can work next to Presidio's own rules.
3. **Keep personal data out of agent conversations.** I used Agent Hooks in Microsoft Agent Framework to run the filter on every turn of an agent's conversation [2].

Phases 2 and 3 are proof-of-concept demos. I have not scored them on a dataset, and I will not score them in this project.

> [!NOTE]
> OpenMed's [Privacy Filter Nemotron v2](https://huggingface.co/OpenMed/privacy-filter-nemotron-v2) inspired this project [5]. I fine-tuned OpenAI's base model myself and used OpenMed's model for comparison.

## Model and Dataset on Hugging Face

I published the two main outputs of this project on Hugging Face. The model is the result of Phase 1 and the detector used in Phases 2 and 3. The dataset is the data I trained and evaluated it on. Both links below go to Hugging Face, not to files in this repository.

| Hugging Face page | Description |
| --- | --- |
| [Model: bretttay24/opf_pii_phi](https://huggingface.co/bretttay24/opf_pii_phi) | My fine-tuned model. The OPF checkpoint is at the top level, and the Transformers export is in the `transformers/` folder. |
| [Dataset: bretttay24/nemotron-pii-opf](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf) | My converted Nemotron-PII training and test files, plus the list of 55 categories |

## Phase 1: Build the Model

I converted the Nemotron-PII data into my [Hugging Face dataset](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf), fine-tuned OPF on a rented graphics processing unit (GPU), and published the result as my [Hugging Face model](https://huggingface.co/bretttay24/opf_pii_phi). I kept the checkpoint with the lowest validation loss. I then scored my model and OpenMed v2 on the same 100,000 synthetic test records. My model had a span recall of 93.39% compared with 93.35% for OpenMed v2. OpenMed v2 had a higher span F1 score, 95.18% compared with 94.86%. These results come from synthetic text and may not carry over to real documents.

| Path | Description |
| --- | --- |
| [Comparison notebook](opf-model-eval-comparison.ipynb) | Full results, including recall by category |
| [Data overview](data/README.md) | How I converted the data and where each file lives |
| [Model overview](models/README.md) | My model, OpenAI's base model, and OpenMed's model |

## Phase 2: Add the Model to Presidio

I load my model from its OPF checkpoint and wrap it as a Presidio recognizer.

| Path | Description |
| --- | --- |
| [opf_recognizer.py](scripts/opf_recognizer.py) | The recognizer code |
| [Presidio demo notebook](presidio_and_presidio_opf.ipynb) | Presidio with and without my model |
| [Overlapping identification](documentation/challenges/overlapping-identification.ipynb) | What happens when my model and Presidio label the same text |

## Phase 3: Keep Personal Data Out of Agent Conversations

I wrote three sample filters that run my model and Presidio inside an agent built with Microsoft Agent Framework. Each filter masks personal data at a different point in the agent's run.

| Path | Description |
| --- | --- |
| [presidio_hooks_anonymize.py](scripts/presidio_hooks_anonymize.py) | Masks personal data before the model call and does not restore it |
| [presidio_hooks_rehydrate.py](scripts/presidio_hooks_rehydrate.py) | Masks personal data before the model call and restores it in the reply |
| [presidio_hooks_input_guard.py](scripts/presidio_hooks_input_guard.py) | Masks personal data as soon as the request comes in and restores it in the reply |
| [Agent Hooks demo notebook](presidio_hooks_microsoft_agent_framework.ipynb) | All three filters running on a demo agent, with traces |

## Key Notebooks

| Path | Phase | Description |
| --- | --- | --- |
| [data-exploration-nvidia-nemotron-pii.ipynb](data-exploration-nvidia-nemotron-pii.ipynb) | 1 | Checks that my conversion preserved the records and labels, and explores the label counts |
| [opf-fine-tuned-training.ipynb](opf-fine-tuned-training.ipynb) | 1 | Training and validation curves from my fine-tuning run |
| [opf-model-eval-comparison.ipynb](opf-model-eval-comparison.ipynb) | 1 | Full comparison of my model and OpenMed v2, including recall by category |
| [presidio_and_presidio_opf.ipynb](presidio_and_presidio_opf.ipynb) | 2 | Presidio with and without my model |
| [overlapping-identification.ipynb](documentation/challenges/overlapping-identification.ipynb) | 2 | What happens when my model and Presidio label the same text |
| [presidio_hooks_microsoft_agent_framework.ipynb](presidio_hooks_microsoft_agent_framework.ipynb) | 3 | The three sample filters running on a demo agent, with traces |

## How-To Guides

Each guide lives in its own folder under `documentation/` and explains what I did in enough detail to repeat it.

| Path | Phase | Description |
| --- | --- | --- |
| [opf-model-training-with-runpod/](documentation/opf-model-training-with-runpod/README.md) | 1 | Fine-tune OPF on a rented GPU from Runpod |
| [opf-model-evaluation-with-runpod/](documentation/opf-model-evaluation-with-runpod/README.md) | 1 | Score my model and OpenMed v2 with `opf eval` |
| [converting-model-formats/](documentation/converting-model-formats/README.md) | 1 | Convert checkpoints between OPF and Transformers formats |
| [integrating-privacy-filter-with-presidio/](documentation/integrating-privacy-filter-with-presidio/presidio-concepts-and-opf-recognizer.md) | 2 | Plug my model into Presidio as a recognizer |
| [integrating-presidio-to-agent-hooks/](documentation/integrating-presidio-to-agent-hooks/presidio-in-agent-hooks.md) | 3 | Run the filter inside an agent with Agent Hooks |

## Technical Challenges

| Path | Description |
| --- | --- |
| [Converting the training data](documentation/challenges/converting-the-training-data.md) | Turning NVIDIA's Parquet files into the format OPF trains on |
| [Fine-tuning on a rented GPU](documentation/challenges/fine-tuning-on-a-rented-gpu.md) | Training and evaluating on Runpod |
| [Converting OpenMed's model](documentation/challenges/converting-openmed-model-to-opf.md) | Scoring both models with the same tool |
| [Storing large files](documentation/challenges/storing-large-files.md) | Moving files too large for GitHub to Hugging Face |

## License

I release my own code and documentation in this repository under the [Apache 2.0 license](LICENSE). Third-party files keep their own licenses. NVIDIA's [dataset card](data/nvidia-nemotron-pii/README.md) and my [label space](data/nvidia-nemotron-pii/fine-tuning-files/label_space.json), which is derived from NVIDIA's data, are under CC BY 4.0, OpenMed's [model card](models/privacy-filter-nemotron-v2/README.md) belongs to OpenMed, and the files in `models/base-privacy-filter/` come from OpenAI's [model repository](https://huggingface.co/openai/privacy-filter).

## References

[1] Data Privacy Stack. (n.d.). *Presidio*. https://presidio.dataprivacystack.org/

[2] Microsoft. (2026, September 15). *Agent hooks*. https://learn.microsoft.com/en-us/agent-framework/agents/agent-hooks

[3] NVIDIA. (n.d.). *Nemotron-PII* [Data set]. Hugging Face. https://huggingface.co/datasets/nvidia/Nemotron-PII

[4] OpenAI. (n.d.). *OpenAI Privacy Filter* [Model]. Hugging Face. https://huggingface.co/openai/privacy-filter

[5] OpenMed. (2026). *OpenMed/privacy-filter-nemotron-v2: Second-generation Nemotron-schema privacy filter* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2
