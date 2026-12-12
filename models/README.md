# Models

I used OpenAI Privacy Filter (OPF) to train my model and compare it with OpenMed's model on the same Nemotron-PII test records.

| Path | Description |
| --- | --- |
| [base-privacy-filter/](base-privacy-filter/) | OpenAI's original model detects eight categories of sensitive information. OpenAI released it under the Apache 2.0 license [1]. |
| [opf_pii_phi_fine_tuned/](opf_pii_phi_fine_tuned/) | My model. I fine-tuned OpenAI's base model on the Nemotron-PII training split using `opf train`. The weights can be downloaded from my [Hugging Face model page](https://huggingface.co/bretttay24/opf_pii_phi). |
| [privacy-filter-nemotron-v2/](privacy-filter-nemotron-v2/README.md) | OpenMed adapted OpenAI's model to detect 55 Nemotron categories and released it under the Apache 2.0 license [2]. |

In both comparison folders, `hf/` holds the configuration and tokenizer files for Hugging Face Transformers. `opf-info/` holds the model checkpoint and files from my OPF runs, including logs and evaluation results.

OpenMed published its model in Transformers format. I converted it to OPF so I could evaluate it with `opf eval`. For my own model, I went the other way. After training and evaluating it in OPF, I converted it to Transformers format. I have not verified that the converted model makes predictions in Transformers.

## References

[1] OpenAI. (n.d.). *OpenAI Privacy Filter* [Model]. Hugging Face. https://huggingface.co/openai/privacy-filter

[2] OpenMed. (2026). *OpenMed/privacy-filter-nemotron-v2: Second-generation Nemotron-schema privacy filter* [Model]. Hugging Face. https://huggingface.co/OpenMed/privacy-filter-nemotron-v2