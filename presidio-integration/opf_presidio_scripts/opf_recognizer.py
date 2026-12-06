"""Presidio custom recognizer wrapping the native OPF checkpoint."""

import json
from pathlib import Path

import torch
from opf import OPF
from presidio_analyzer import LocalRecognizer, RecognizerResult


CHECKPOINT = Path(__file__).resolve().parents[2] / "models/opf_pii_phi_fine_tuned/opf-info/ckpt"


class OpfRecognizer(LocalRecognizer):
    """Adapt native OPF spans to Presidio without translating the trained labels.

    https://presidio.dataprivacystack.org/analyzer/adding_recognizers/#creating-a-new-entityrecognizer-in-code
    """

    def __init__(self, checkpoint=CHECKPOINT, score=0.9):
        """Create a recognizer from a native checkpoint directory, e.g. OpfRecognizer()."""
        self.checkpoint = Path(checkpoint)
        # Higher than Presidio's built-in recognizer scores so OPF wins ties on overlapping spans.
        self.score = score
        config = json.loads((self.checkpoint / "config.json").read_text())
        labels = [label for label in config["span_class_names"] if label != "O"]
        super().__init__(supported_entities=labels)

    def load(self):
        """Set up one reusable OPF instance. Presidio calls self.load() during initialization.

        No arguments or return value. OPF initializes the weights on first prediction.
        https://github.com/openai/privacy-filter/blob/main/opf/_api.py
        """
        self.model = OPF(model=self.checkpoint, device="cuda" if torch.cuda.is_available() else "cpu",
                         output_mode="typed", decode_mode="viterbi")

    def analyze(self, text, entities, nlp_artifacts=None):
        """Return spans in the original text for the requested labels. OPF needs no NLP artifacts.

        Example: recognizer.analyze("My blood type is B positive.", ["blood_type"])
        https://github.com/data-privacy-stack/presidio/blob/main/presidio-analyzer/presidio_analyzer/recognizer_result.py
        """
        result = self.model.redact(text)
        if result.warning or result.text != text:
            raise ValueError("OPF could not preserve the original text offsets.")
        # self.score is a fixed placeholder, not model confidence.
        return [RecognizerResult(span.label, span.start, span.end, score=self.score)
                for span in result.detected_spans if span.label in entities]
