# Fine-Tuning OpenAI Privacy Filter for PII and PHI Detection

*M.S. in Artificial Intelligence Capstone | Maryville University*

Personally identifiable information (PII), such as a name or email address, can identify a person. Protected health information (PHI) is health information that can be linked to a person. My goal is to keep both out of text that AI systems read and send. I approached that goal in three phases.

1. **Build the model.** I fine-tuned [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter) (OPF) to detect the 55 categories in NVIDIA's Nemotron-PII dataset and evaluated it [3, 4]. This is the core of the project.
2. **Add the model to Presidio.** Presidio is an open-source framework that finds and masks sensitive data [1]. I wrapped my model as a Presidio recognizer so it can work next to Presidio's own rules.
3. **Keep personal data out of agent conversations.** I used Agent Hooks in Microsoft Agent Framework to run the filter on every turn of an agent's conversation [2].

Phases 2 and 3 are proof-of-concept demos. I have not scored them on a dataset, and I will not score them in this project.

> [!NOTE]
> OpenMed's [Privacy Filter Nemotron v2](https://huggingface.co/OpenMed/privacy-filter-nemotron-v2) inspired this project [5]. I fine-tuned OpenAI's base model myself and used OpenMed's model for comparison.

## Phase 1: Build the Model

I converted the Nemotron-PII data to the format OPF trains on, fine-tuned OPF on a rented graphics processing unit (GPU), and kept the checkpoint with the lowest validation loss. I then scored my model and OpenMed v2 on the same 100,000 synthetic test records. My model had a span recall of 93.39% compared with 93.35% for OpenMed v2. OpenMed v2 had a higher span F1 score, 95.18% compared with 94.86%. These results come from synthetic text and may not carry over to real documents.

| Path | Description |
| --- | --- |
| [bretttay24/opf_pii_phi](https://huggingface.co/bretttay24/opf_pii_phi) | My fine-tuned model on Hugging Face, in OPF and Transformers formats |
| [bretttay24/nemotron-pii-opf](https://huggingface.co/datasets/bretttay24/nemotron-pii-opf) | My converted training and test files on Hugging Face |
| [Data overview](data/README.md) | How I converted the data and where each file lives |
| [Runpod training guide](documentation/opf-model-training-with-runpod/README.md) | How I fine-tuned the model |
| [Runpod evaluation guide](documentation/opf-model-evaluation-with-runpod/README.md) | How I scored both models |
| [Comparison notebook](opf-model-eval-comparison.ipynb) | Full results, including recall by category |
| [Model overview](models/README.md) | My model, OpenAI's base model, and OpenMed's model |
| [Checkpoint conversion guide](documentation/converting-model-formats/README.md) | How I converted between OPF and Transformers formats |

## Phase 2: Add the Model to Presidio

| Path | Description |
| --- | --- |
| [Presidio and OpfRecognizer](documentation/integrating-privacy-filter-with-presidio/presidio-concepts-and-opf-recognizer.md) | How my recognizer plugs the model into Presidio |
| [opf_recognizer.py](scripts/opf_recognizer.py) | The recognizer code |
| [Presidio demo notebook](presidio_and_presidio_opf.ipynb) | Presidio with and without my model |
| [Overlapping identification](documentation/challenges/overlapping-identification.ipynb) | What happens when my model and Presidio label the same text |

## Phase 3: Keep Personal Data Out of Agent Conversations

| Path | Description |
| --- | --- |
| [Presidio in Agent Hooks](documentation/integrating-presidio-to-agent-hooks/presidio-in-agent-hooks.md) | How the filter runs inside an agent and the three sample filters |
| [Agent Hooks demo notebook](presidio_hooks_microsoft_agent_framework.ipynb) | The sample filters running on a demo agent |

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
