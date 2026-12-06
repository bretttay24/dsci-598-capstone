"""Agent Hooks interceptor that anonymizes PII/PHI with the OPF checkpoint's 55 entity labels.

This hook is irreversible: a redacted span becomes its entity-type label (e.g. ``<phone_number>``),
with no way to recover the original text. Compare with ``presidio_hooks_rehydrate.PresidioRehydrateHook``,
which tokenizes reversibly and restores the originals on the way out.
"""

import time

from agent_hooks import ALLOW, AgentContext, Decision, Transform, Verdict
from presidio_analyzer import AnalyzerEngine, RecognizerRegistry, RecognizerResult
from presidio_anonymizer import AnonymizerEngine

from .opf_recognizer import OpfRecognizer

_registry = RecognizerRegistry()
# Only OpfRecognizer is registered, so Presidio's built-in recognizers (EMAIL_ADDRESS,
# PHONE_NUMBER, CREDIT_CARD, etc.) never run: AnalyzerEngine only auto-loads predefined
# recognizers when the registry passed to it is empty. This keeps detected entities limited
# to the 55 labels the OPF checkpoint was fine-tuned on.
_registry.add_recognizer(OpfRecognizer())
_analyzer = AnalyzerEngine(registry=_registry)
_anonymizer = AnonymizerEngine()

# Set to False to drop textual_explanation/pattern_name/validation_result from decision logs,
# keeping only entity_type, recognizer, score, and span if the extra detail is too verbose.
_LOG_EXPLANATION_DETAILS = True


def _recognizer_name(result: RecognizerResult) -> str:
    """Return the name of the recognizer that produced `result`, or "unknown" if absent.

    `analysis_explanation.recognizer` is only populated by recognizers that build an
    `AnalysisExplanation` (e.g. Presidio's pattern recognizers); `OpfRecognizer` does not, so this
    falls back to `recognition_metadata["recognizer_name"]`, which the engine always sets.

    Example: _recognizer_name(RecognizerResult("phone_number", 0, 5, 0.9))
    """
    explanation = result.analysis_explanation
    if explanation and explanation.recognizer:
        return explanation.recognizer
    if result.recognition_metadata:
        return result.recognition_metadata.get(RecognizerResult.RECOGNIZER_NAME_KEY, "unknown")
    return "unknown"


def _log_decision_process(results) -> None:
    """Log Presidio's decision process for each detected span without revealing the matched text.

    Always prints `entity_type`, `recognizer`, `score`, and character offsets. When
    `_LOG_EXPLANATION_DETAILS` is True, also prints each result's `textual_explanation`,
    `pattern_name` (the regex pattern's name, never the matched text), and `validation_result`
    (e.g. a checksum outcome) from its `analysis_explanation`. None of these fields include the
    original text, so this stays safe to log even for anonymized/rehydrated spans.

    Example: _log_decision_process(_analyzer.analyze(text="Call 212-555-5555.", language="en",
    return_decision_process=True))
    """
    for result in results:
        explanation = result.analysis_explanation
        recognizer = _recognizer_name(result)
        line = (
            f"Presidio-Decision: entity={result.entity_type} recognizer={recognizer} "
            f"score={result.score:.2f} span=[{result.start}:{result.end}]"
        )
        if _LOG_EXPLANATION_DETAILS and explanation:
            if explanation.textual_explanation:
                line += f" explanation={explanation.textual_explanation!r}"
            if explanation.pattern_name:
                line += f" pattern_name={explanation.pattern_name!r}"
            if explanation.validation_result is not None:
                line += f" validation_result={explanation.validation_result}"
        print(line)


def _anonymize(text: str) -> str:
    """Redact PII/PHI spans in `text`, replacing each with its entity-type label.

    Example: _anonymize("My phone number is 212-555-5555.")
    """
    results = _analyzer.analyze(text=text, language="en", return_decision_process=True)
    _log_decision_process(results)
    return _anonymizer.anonymize(text=text, analyzer_results=results).text


def _anonymize_content(content):
    """Anonymize all text found within a chat message `content` field.

    `content` may be a plain string, a list of content-part dicts (e.g. text, image) for a single
    message, or a list of full message dicts (`role` + `content`). The agent framework uses the
    message-dict shape for `context["target"]["content"]` at the `output` interception point
    whenever the agent's response contains more than one message; without recursing into each
    message's own `content` field, those entries would pass through unanonymized. Non-text content
    parts and unrecognized dict shapes are left untouched.

    Example: _anonymize_content("My phone number is 212-555-5555.")
    """
    if isinstance(content, str):
        return _anonymize(content)
    if isinstance(content, list):
        return [_anonymize_content_item(item) for item in content]
    return content


def _anonymize_content_item(item):
    """Anonymize one entry of a `content` list: a content part, a message dict, or passthrough.

    Example: _anonymize_content_item({"type": "text", "text": "Call 212-555-5555."})
    """
    if isinstance(item, dict):
        if item.get("type") == "text" and "text" in item:
            return {**item, "text": _anonymize(item["text"])}
        if "content" in item:
            return {**item, "content": _anonymize_content(item["content"])}
    return item


class PresidioAnonymizeHook:
    """Agent Hooks interceptor that anonymizes PII/PHI in transit.

    Only logs at `pre_model_call` and `output`, the two interception points this hook actually
    transforms. Every other point is allowed through silently.

    Example: PresidioAnonymizeHook().intercept(context)
    """

    def intercept(self, context: AgentContext) -> Verdict:
        point = context["interception_point"]
        if point == "pre_model_call":
            started = time.perf_counter()
            anonymized = [
                {**message, "content": _anonymize_content(message.get("content"))}
                for message in context["messages"]
            ]
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(f"Hook-{point.upper()}-Presidio-Anonymize: anonymized in {elapsed_ms:.1f} ms")
            return Verdict(
                decision=Decision.TRANSFORM,
                reason="presidio_anonymized",
                transform=Transform(path="$target", value=anonymized),
            )
        if point == "output":
            started = time.perf_counter()
            anonymized_content = _anonymize_content(context["target"].get("content"))
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(f"Hook-{point.upper()}-Presidio-Anonymize: anonymized in {elapsed_ms:.1f} ms")
            return Verdict(
                decision=Decision.TRANSFORM,
                reason="presidio_anonymized",
                transform=Transform(path="$target.content", value=anonymized_content),
            )
        return ALLOW
