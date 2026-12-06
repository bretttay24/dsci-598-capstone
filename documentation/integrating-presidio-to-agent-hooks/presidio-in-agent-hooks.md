# Bringing My Fine-Tuned OPF into MAF Agents Through Agent Hooks

My project started with fine-tuning OpenAI Privacy Filter (OPF), adapting it from its base categories to the 55 entity categories in my prepared NVIDIA Nemotron-PII data. More precise labels only help if something puts them to use. [`OpfRecognizer`](../integrating-privacy-filter-with-presidio/presidio-concepts-and-opf-recognizer.md) does that. It wraps my fine-tuned model as a Presidio recognizer, so my model's labels can sit next to Presidio's own rule-based recognizers, and any other custom recognizers I add later, all reading the same text. That gives me layered protection, my model's precise labels plus the customizability of adding or removing rules, instead of relying on one detector alone.

A layered filter only protects a conversation if it runs on every turn. Building the protection layer directly inside an agent is one way to make that happen, but not the only way. This file focuses on Agent Hooks, a feature of Microsoft's Agent Framework (MAF), as the way to build it into an agent. Agent Hooks guarantees a fixed set of interception points in an agent's run, places like the moment a request comes in or the moment the agent is about to call the model, where a developer can plug in code to watch or change what happens there. The sample notebook, [presidio_hooks_microsoft_agent_framework.ipynb](../../presidio_hooks_microsoft_agent_framework.ipynb), demonstrates that the integration works. 

## Agent Hooks

Agent Hooks guarantees those surfaces, called interception points, across a run [1]. The code a developer plugs in at an interception point is called an interceptor. The interceptor is the hook itself, the function that runs when execution reaches that point. Its job is to look at what is about to happen there and decide what the framework should do about it. That decision is called a verdict. A verdict can let the content through unchanged, change it, or block it.

These are the interception points Agent Framework emits across a run [1].

- `agent_startup`
- `input`
- `pre_model_call`
- `post_model_call`
- `pre_tool_call`
- `post_tool_call`
- `output`
- `agent_shutdown`

Agent Hooks is a control plane for agents [1]. Whatever verdict an interceptor returns, the framework enforces it.

Several of these points give my OPF and Presidio filter a place to run. The sample scripts in [scripts/](../../scripts/) show three ways to use them.

## Three Ways I chose to Apply My Fine-Tuned OPF at These Points

Each sample script runs the Presidio pipeline built on my fine-tuned OPF model at the interception points it needs, so the model only ever receives masked values and the output never carries sensitive data back out unmasked. The OPF model finds names and other identifiers and masks them before the model call. In the rehydration example, I mask the text before the model call, let the model work with placeholders instead of the real values, then put the real values back into the output, so the model itself never sees the sensitive data but the output still reflects it. In the input-guard example, I move that same masking one point earlier, from `pre_model_call` to `input`, so the sensitive text never shows up even in telemetry traces that get captured before `pre_model_call` runs.

### [presidio_hooks_anonymize.py](../../scripts/presidio_hooks_anonymize.py)

This script transforms `pre_model_call` and `output`. It finds each sensitive span with my fine-tuned OPF model and replaces it with its entity label, such as `[PERSON]` or `[EMAIL]`, so the model receives only labels where the real text was. It does the same to the model's reply before that reaches the caller, in case the model repeated or guessed at sensitive values. The replacement is irreversible. There is no stored original value anywhere to put back.

### [presidio_hooks_rehydrate.py](../../scripts/presidio_hooks_rehydrate.py)

This script transforms `pre_model_call`, `output`, and `agent_shutdown`. It finds each sensitive span and swaps it for a placeholder, such as `{{PERSON_1}}`, keeping the real value in a mapping tied to that conversation. The model only ever works with placeholders, never the real values. Any placeholder still present in the model's reply gets swapped back for its real value, so the final answer reads naturally even though the model never saw it. The mapping for that conversation is deleted once the run ends, so the real values are not kept around afterward.

### [presidio_hooks_input_guard.py](../../scripts/presidio_hooks_input_guard.py)

This script transforms `input`, `output`, and `agent_shutdown`, and only observes `pre_model_call` without changing it. It swaps each sensitive span for a placeholder the same way the rehydration script does, but one step earlier, before the request reaches the chat step at all. At the chat step, nothing is changed. The script only checks that the text already arrived with placeholders in it, confirming the earlier swap worked. Placeholders in the model's reply are swapped back for their real values, and the conversation's mapping is deleted once the run ends, the same as the rehydration script.

The first two scripts both act at `pre_model_call`, the point closest to what the model actually receives. The third acts earlier, at `input`, for the telemetry reason described above. See the sample notebook for the traces that show this difference in each script.


## Related Files

| Path | Description |
| --- | --- |
| [presidio-concepts-and-opf-recognizer.md](../integrating-privacy-filter-with-presidio/presidio-concepts-and-opf-recognizer.md) | How `OpfRecognizer` plugs my fine-tuned model into Presidio |
| [presidio_hooks_anonymize.py](../../scripts/presidio_hooks_anonymize.py) | Sample filter, irreversible, transforms at `pre_model_call` and `output` |
| [presidio_hooks_rehydrate.py](../../scripts/presidio_hooks_rehydrate.py) | Sample filter, reversible, transforms at `pre_model_call` and `output` |
| [presidio_hooks_input_guard.py](../../scripts/presidio_hooks_input_guard.py) | Sample filter, reversible, transforms at `input` and `output` so the invocation span is scrubbed too |
| [presidio_hooks_microsoft_agent_framework.ipynb](../../presidio_hooks_microsoft_agent_framework.ipynb) | Runs all three sample filters on a demo agent and shows their traces |

## References

[1] Microsoft. (2026, September 15). *Agent hooks*. https://learn.microsoft.com/en-us/agent-framework/agents/agent-hooks
