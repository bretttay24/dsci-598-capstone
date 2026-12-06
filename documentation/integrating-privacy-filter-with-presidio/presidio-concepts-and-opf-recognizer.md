# Presidio Concepts and the OPF Recognizer

I use [Presidio](https://presidio.dataprivacystack.org/) to detect and redact personally identifiable information (PII) and protected health information (PHI) in text, with my fine-tuned OpenAI Privacy Filter (OPF) checkpoint as one of its detectors. This file explains the Presidio concepts my integration relies on and how `OpfRecognizer` plugs my model into them.

## How Presidio's Analyzer Works

Presidio's Analyzer finds entities in text [2]. An **entity** is a span of text that can identify a person, such as a phone number or a street address. The **AnalyzerEngine** orchestrates one or more **recognizers**, and each recognizer reports the entities it finds as **RecognizerResult** objects. A recognizer can be rule-based, model-based, or both [1].

The diagram below is from Presidio's own documentation [2].

![Presidio Analyzer architecture, showing text input flowing through the PII Analyzer, out to built-in, custom pattern, and custom model recognizers, and back out as detected PII](images/presidio-analyzer-architecture.png)

Three details from the diagram matter for my integration.

- Every recognizer sits inside the same **Recognizers** box, whether it is built in or custom. The Analyzer treats them the same way.
- The diagram's **Custom models** box is where my own detector fits. Presidio does not care whether a recognizer runs a regular expression, a checksum, a named entity recognition (NER) model, or something else entirely. It only needs results back in the same shape.
- A **RecognizerRegistry** holds the list of recognizers the Analyzer uses [1]. I control that list, so I can register only my recognizer instead of Presidio's built-in ones.

## The Objects I Build On

| Object | What it does | Source |
| --- | --- | --- |
| `EntityRecognizer` | The abstract base class for every recognizer. It declares the entities it supports and a method that returns `RecognizerResult` objects for a piece of text. | [1] |
| `LocalRecognizer` | A subclass of `EntityRecognizer` for a recognizer that runs in the same process as the `AnalyzerEngine`, instead of calling out to a remote service. | [3] |
| `RecognizerResult` | Holds one detected entity's type, start offset, end offset, and a confidence score. | [1] |
| `RecognizerRegistry` | Holds the recognizers an `AnalyzerEngine` uses. | [1] |

`OpfRecognizer` subclasses `LocalRecognizer`, because my model runs locally and needs no remote call.

## How I Built `OpfRecognizer`

[opf_recognizer.py](../../scripts/opf_recognizer.py) adapts my fine-tuned OPF checkpoint to Presidio's recognizer interface. OpenAI's base Privacy Filter model only covers 8 categories, such as `private_email` and `private_phone`. I fine-tuned OPF to expand that to the 55 labels the NVIDIA Nemotron-PII dataset gives me, such as `ssn`, `email`, and `phone_number`. Those 55 labels are more precise than Presidio's own built-in recognizers, which cover 21 entity types by default in the Presidio version this project installs, such as `US_SSN`, `EMAIL_ADDRESS`, and `PHONE_NUMBER`. I do not want to collapse my 55 labels down to Presidio's smaller built-in set just to integrate with it, so I decided not to map my labels into Presidio's own entity names.

- **Declaring supported entities.** The constructor reads my checkpoint's `config.json` and passes every label except `O` (outside an entity) to `EntityRecognizer`'s `supported_entities` parameter. This is the same 55-label set from my [label space](../../data/nvidia-nemotron-pii/fine-tuning-files/label_space.json), so Presidio reports my model's own categories, such as `ssn` or `email`, rather than Presidio's built-in ones.
- **Loading the model.** `load()` is the method Presidio calls once, when the `AnalyzerEngine` is built. I use it to construct one reusable native OPF instance in typed output mode with Viterbi decoding, rather than reloading the model on every call.
- **Returning results.** `analyze()` is the method Presidio calls for every piece of text. I call my model's own `redact()` method, check that it preserved the original character offsets, and wrap each detected span in a `RecognizerResult`. I only return spans whose label is in the `entities` list Presidio passes in, so a caller can ask for a subset of my labels.
- **A fixed score, not a confidence.** OPF's typed output has no per-span confidence. I give every result the same fixed score, high enough that my recognizer wins over Presidio's built-in recognizers on overlapping spans, but it does not mean the model is more confident on one span than another.

## Only My Recognizer, by Default

A `RecognizerRegistry` that adds only `OpfRecognizer`, and never calls Presidio's `load_predefined_recognizers()`, keeps every detected entity limited to my 55 fine-tuned labels. An `AnalyzerEngine` only loads Presidio's built-in recognizers automatically when the registry passed to it is empty. Passing in a registry that already holds a recognizer, like mine, skips that automatic step, so no built-in Presidio recognizer runs alongside it.

## Related File

| Path | Description |
| --- | --- |
| [opf_recognizer.py](../../scripts/opf_recognizer.py) | The Presidio recognizer that wraps my fine-tuned OPF checkpoint |

## References

[1] Data Privacy Stack. (n.d.-a). *Concepts in Presidio*. https://presidio.dataprivacystack.org/learn_presidio/concepts/

[2] Data Privacy Stack. (n.d.-b). *Learn Presidio*. https://presidio.dataprivacystack.org/learn_presidio/

[3] Data Privacy Stack. (n.d.-c). *Supporting detection of new types of PII entities*. https://presidio.dataprivacystack.org/analyzer/adding_recognizers/
