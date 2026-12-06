"""Agent Hooks interceptor that replaces PII/PHI with placeholders and rehydrates them on the way out.

Compare with ``presidio_hooks_anonymize.PresidioAnonymizeHook``, which anonymizes irreversibly with
entity-type labels and never restores the originals.
"""

import re
import time
from itertools import count

from agent_hooks import ALLOW, AgentContext, Decision, Transform, Verdict
from presidio_analyzer import AnalyzerEngine, RecognizerRegistry, RecognizerResult
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

from .opf_recognizer import OpfRecognizer

_registry = RecognizerRegistry()
# Only OpfRecognizer is registered, so Presidio's built-in recognizers (EMAIL_ADDRESS,
# PHONE_NUMBER, CREDIT_CARD, etc.) never run: AnalyzerEngine only auto-loads predefined
# recognizers when the registry passed to it is empty. This keeps detected entities limited
# to the 55 labels the OPF checkpoint was fine-tuned on.
_registry.add_recognizer(OpfRecognizer())
_analyzer = AnalyzerEngine(registry=_registry)
_anonymizer = AnonymizerEngine()

# Matches the reversible placeholders this hook writes, e.g. [[PHONE_NUMBER_1]].
_PLACEHOLDER_PATTERN = re.compile(r"\[\[[A-Z0-9_]+\]\]")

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
    original text, so this stays safe to log even for placeholder-tokenized spans.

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


def _make_operator(entity_type: str, mapping: dict[str, str]) -> OperatorConfig:
    """Build a Presidio custom operator that replaces one entity type with placeholders.

    Each call to the returned operator's lambda assigns the next `[[ENTITY_TYPE_N]]` placeholder for
    that type and stores `{placeholder: original_text}` in `mapping` so it can be reversed later.

    Example: _make_operator("phone_number", {})
    """
    counter = count(1)

    def _replace_with_placeholder(original: str) -> str:
        placeholder = f"[[{entity_type.upper()}_{next(counter)}]]"
        mapping[placeholder] = original
        return placeholder

    return OperatorConfig("custom", {"lambda": _replace_with_placeholder})


def _insert_placeholders(text: str, mapping: dict[str, str]) -> str:
    """Replace each detected PII/PHI span in `text` with a unique, reversible `[[LABEL_N]]` placeholder.

    Recorded originals accumulate in `mapping` so a later `_rehydrate` call with the same `mapping`
    can restore them, even across several messages in one session.

    Example: _insert_placeholders("Call Jerry Roberts at 212-555-5555.", {})
    """
    results = _analyzer.analyze(text=text, language="en", return_decision_process=True)
    _log_decision_process(results)
    operators = {result.entity_type: _make_operator(result.entity_type, mapping) for result in results}
    return _anonymizer.anonymize(text=text, analyzer_results=results, operators=operators).text


def _rehydrate(text: str, mapping: dict[str, str]) -> str:
    """Replace any `[[LABEL_N]]` placeholders still present in `text` with their original values.

    A placeholder the model paraphrased instead of echoing verbatim is left out of the response
    entirely, so there is nothing in `text` for this function to restore; it is not a silent failure
    of this function, but it is a real limitation of placeholder-based rehydration to be aware of
    when the model rewrites rather than copies the placeholder text.

    Example: _rehydrate("Call [[PERSON_1]].", {"[[PERSON_1]]": "Jerry Roberts"})
    """
    return _PLACEHOLDER_PATTERN.sub(lambda match: mapping.get(match.group(0), match.group(0)), text)


def _insert_placeholders_in_content(content, mapping: dict[str, str]):
    """Replace PII/PHI found anywhere within a chat message `content` field with placeholders.

    `content` may be a plain string, a list of content-part dicts (e.g. text, image) for a single
    message, or a list of full message dicts (`role` + `content`). The agent framework uses the
    message-dict shape at `context["messages"]` for `pre_model_call`. Message dicts are recursed
    into so their own `content` field gets the same treatment; other content parts and dict shapes
    are left untouched.

    Example: _insert_placeholders_in_content("Call 212-555-5555.", {})
    """
    if isinstance(content, str):
        return _insert_placeholders(content, mapping)
    if isinstance(content, list):
        return [_insert_placeholders_in_content_item(item, mapping) for item in content]
    return content


def _insert_placeholders_in_content_item(item, mapping: dict[str, str]):
    """Insert placeholders into one entry of a `content` list: a content part, a message dict, or passthrough.

    Example: _insert_placeholders_in_content_item({"type": "text", "text": "Call 212-555-5555."}, {})
    """
    if isinstance(item, dict):
        if item.get("type") == "text" and "text" in item:
            return {**item, "text": _insert_placeholders(item["text"], mapping)}
        if "content" in item:
            return {**item, "content": _insert_placeholders_in_content(item["content"], mapping)}
    return item


def _rehydrate_content(content, mapping: dict[str, str]):
    """Restore any placeholders found anywhere within a chat message `content` field.

    `content` may be a plain string, a list of content-part dicts (e.g. text, image) for a single
    message, or a list of full message dicts (`role` + `content`). The agent framework uses the
    message-dict shape for `context["target"]["content"]` at the `output` interception point
    whenever the agent's response contains more than one message; without recursing into each
    message's own `content` field, those entries would pass through still holding placeholders.

    Example: _rehydrate_content("Call [[PERSON_1]].", {"[[PERSON_1]]": "Jerry Roberts"})
    """
    if isinstance(content, str):
        return _rehydrate(content, mapping)
    if isinstance(content, list):
        return [_rehydrate_content_item(item, mapping) for item in content]
    return content


def _rehydrate_content_item(item, mapping: dict[str, str]):
    """Rehydrate one entry of a `content` list: a content part, a message dict, or passthrough.

    Example: _rehydrate_content_item({"type": "text", "text": "Call [[PERSON_1]]."}, {"[[PERSON_1]]": "Jerry Roberts"})
    """
    if isinstance(item, dict):
        if item.get("type") == "text" and "text" in item:
            return {**item, "text": _rehydrate(item["text"], mapping)}
        if "content" in item:
            return {**item, "content": _rehydrate_content(item["content"], mapping)}
    return item


class PresidioRehydrateHook:
    """Agent Hooks interceptor that replaces PII/PHI with placeholders before the model call, then
    rehydrates them after.

    The real values never reach the model; only `[[LABEL_N]]` placeholders do. Each session keeps its
    own placeholder-to-original mapping (keyed by `context["session"]["id"]`) so concurrent sessions
    can't see each other's values, and the mapping is dropped at `agent_shutdown`. Only logs at
    `pre_model_call` and `output`, the two interception points this hook actually transforms. Every
    other point, including `agent_shutdown`, is allowed through silently.

    Example: PresidioRehydrateHook().intercept(context)
    """

    def __init__(self) -> None:
        """Create a hook with an empty per-session mapping store. Example: PresidioRehydrateHook()"""
        self._mappings: dict[str, dict[str, str]] = {}

    def intercept(self, context: AgentContext) -> Verdict:
        point = context["interception_point"]
        session_id = context["session"]["id"]
        if point == "pre_model_call":
            started = time.perf_counter()
            mapping = self._mappings.setdefault(session_id, {})
            messages_with_placeholders = [
                {**message, "content": _insert_placeholders_in_content(message.get("content"), mapping)}
                for message in context["messages"]
            ]
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(f"Hook-{point.upper()}-Presidio-Rehydrate: placeholders inserted in {elapsed_ms:.1f} ms")
            return Verdict(
                decision=Decision.TRANSFORM,
                reason="presidio_placeholders_inserted",
                transform=Transform(path="$target", value=messages_with_placeholders),
            )
        if point == "output":
            started = time.perf_counter()
            mapping = self._mappings.get(session_id, {})
            rehydrated_content = _rehydrate_content(context["target"].get("content"), mapping)
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(f"Hook-{point.upper()}-Presidio-Rehydrate: rehydrated in {elapsed_ms:.1f} ms")
            return Verdict(
                decision=Decision.TRANSFORM,
                reason="presidio_rehydrated",
                transform=Transform(path="$target.content", value=rehydrated_content),
            )
        if point == "agent_shutdown":
            self._mappings.pop(session_id, None)
        return ALLOW
