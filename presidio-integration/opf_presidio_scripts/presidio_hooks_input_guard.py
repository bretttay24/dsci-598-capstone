"""Agent Hooks interceptor that replaces PII/PHI with placeholders at the ``input`` interception
point, then rehydrates them on the way out.

Compare with ``presidio_hooks_rehydrate.PresidioRehydrateHook``, which does the same reversible
placeholder swap but at ``pre_model_call``, the chat seam inside the outgoing model request. Agent
Framework's ``AgentTelemetryLayer`` reads the run's ``context.messages`` to set the ``invoke_agent``
span's input attributes before that seam ever runs, so a ``pre_model_call``-only hook leaves the
original text in that span. This hook transforms at ``input`` instead, the earliest point Agent Hooks
exposes on the agent seam, so the invoke_agent span's input is scrubbed too, not only the model
request.

``pre_model_call`` is only observed here, never transformed. Its content already equals what this
hook wrote at ``input``: Agent Framework resolves ``context.messages`` from the same object the
``input`` transform wrote back into, so nothing downstream in the same run, including
``pre_model_call``, ever sees the original text again.
"""

import time

from agent_hooks import ALLOW, AgentContext, Decision, Transform, Verdict

from .presidio_hooks_rehydrate import _insert_placeholders_in_content, _rehydrate_content


class PresidioInputGuardHook:
    """Agent Hooks interceptor that replaces PII/PHI with placeholders at `input`, then rehydrates
    them at `output`.

    The real values never reach the model, nor the agent invocation span; only `[[LABEL_N]]`
    placeholders do. Each session keeps its own placeholder-to-original mapping (keyed by
    `context["session"]["id"]`) so concurrent sessions can't see each other's values, and the mapping
    is dropped at `agent_shutdown`. Logs at `input`, `pre_model_call`, and `output`: `input` is where
    placeholders are inserted, `pre_model_call` is where they are confirmed already in place, and
    `output` is where the originals are restored. Every other point, including `agent_shutdown`, is
    allowed through silently.

    Example: PresidioInputGuardHook().intercept(context)
    """

    def __init__(self) -> None:
        """Create a hook with an empty per-session mapping store. Example: PresidioInputGuardHook()"""
        self._mappings: dict[str, dict[str, str]] = {}

    def intercept(self, context: AgentContext) -> Verdict:
        point = context["interception_point"]
        session_id = context["session"]["id"]
        if point == "input":
            started = time.perf_counter()
            mapping = self._mappings.setdefault(session_id, {})
            target = context["target"]
            target_with_placeholders = {
                **target,
                "content": _insert_placeholders_in_content(target.get("content"), mapping),
            }
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(f"Hook-{point.upper()}-Presidio-InputGuard: placeholders inserted in {elapsed_ms:.1f} ms")
            return Verdict(
                decision=Decision.TRANSFORM,
                reason="presidio_placeholders_inserted_at_input",
                transform=Transform(path="$target", value=target_with_placeholders),
            )
        if point == "pre_model_call":
            print(f"Hook-{point.upper()}-Presidio-InputGuard: messages already scrubbed at input")
        if point == "output":
            started = time.perf_counter()
            mapping = self._mappings.get(session_id, {})
            rehydrated_content = _rehydrate_content(context["target"].get("content"), mapping)
            elapsed_ms = (time.perf_counter() - started) * 1000
            print(f"Hook-{point.upper()}-Presidio-InputGuard: rehydrated in {elapsed_ms:.1f} ms")
            return Verdict(
                decision=Decision.TRANSFORM,
                reason="presidio_rehydrated",
                transform=Transform(path="$target.content", value=rehydrated_content),
            )
        if point == "agent_shutdown":
            self._mappings.pop(session_id, None)
        return ALLOW
