# Potential Applications of a Fine-Tuned OpenAI Privacy Filter

## Purpose and main conclusion

A fine-tuned OpenAI Privacy Filter (OPF) could become the detection component in an enterprise privacy layer. That layer could block requests, replace sensitive values before sending text to an external large language model (LLM), and restore permitted values for an authorized reader afterward.

The model is not itself a gateway, a policy engine, or a reversible masking system. Those components must be built around it. Presidio offers documented extension points for incorporating a custom detector. An application or gateway can also use OPF without Presidio.

Your intended application is a **privacy control in a trusted gateway or orchestration layer before the downstream generative-model call**. Microsoft Foundry or Databricks may receive and process the original request. The control then blocks it or replaces sensitive values before forwarding it to Claude or another model.

The trust boundary is between the approved platform components and the downstream model processing, not between your organization and every managed cloud service. The detector and mapping store can run in approved cloud infrastructure. The model receives no original values selected for blocking or masking, and the mapping is never included in its prompt.

You also want to collect useful conversations as telemetry and turn them into datasets. The intended trace contains sanitized model inputs and outputs, captured after privacy filtering and before any authorized restoration. Enabling content tracing alone does not establish that order.

Research was conducted on November 13, 2026. Platform documentation changes, and several features discussed below are previews or Beta features. This is a feasibility study and proposed architecture. No integration was deployed or tested.

## 1. Direct answers about where your model could fit

| Potential application | Feasibility | What is required |
|---|---|---|
| OPF inside a custom Presidio pipeline | Yes. Presidio documents local and remote custom recognizers. | An adapter that translates OPF spans into Presidio results and maps the category names. |
| That Presidio pipeline behind a gateway | Yes, as a custom integration. | An approved service that detects, applies policy, rewrites requests, and manages restoration. It need not be self-hosted. |
| OPF behind a gateway without Presidio | Yes, as a custom integration. | The same policy and lifecycle controls, implemented around OPF's own span output. |
| OPF as an automatically available Foundry guardrail | Not established by the reviewed documentation. | Foundry's configurable guardrails do not document an arbitrary OPF-checkpoint upload hook. Use a separate service or gateway rather than assuming this is a native option. |
| OPF in a Foundry-connected model gateway | Feasible through a custom gateway layer. | A supported model API contract and gateway connection. OPF inspects traffic inside the gateway, while the actual generative model remains downstream. |
| OPF as a Databricks custom blocking policy | Feasible through documented custom-policy interfaces, subject to feature and networking restrictions. | A compatible policy function or external-policy adapter that denies the request before the governed model call. Databricks receiving the original is acceptable under this design. |
| OPF as the replacement engine for Databricks' built-in sensitive-data redactor | No documented drop-in replacement was found. | Implement a custom preprocessing service rather than assuming a built-in checkbox can select your checkpoint. |
| OPF in the agent process itself | Yes, when you control that process. | A mandatory interception point for every protected model call, not an optional tool selected by the agent. A separate service can also share the detector across agents. |
| Sanitized telemetry for building datasets | Feasible with explicitly controlled capture points. | Record masked inputs and validated outputs, exclude mappings and restored values, and verify every logging path. |
| OPF as a pre-upload filter for external LLM fine-tuning | Feasible, with limitations. | An approved batch pipeline that sanitizes the entire training artifact before the training provider receives it. This is separate from training OPF itself. |

These are architectural possibilities, not claims that a validated enterprise connector already exists. The following sections explain the distinctions. [1, 3, 5, 7, 8, 12, 13, 17, 19, 23, 24]

## 2. Separate detection, enforcement, and restoration

Your model answers a detection question.

> Which character ranges appear to belong to the categories I trained it to identify?

The enterprise privacy layer answers different questions.

- Is this category permitted to reach the selected model or provider?
- Should its presence block the whole operation?
- Can it be replaced with a pseudonym?
- Is the destination approved?
- Who may see the original value afterward?
- What happens if detection fails or the request format is unsupported?

The same model could support several policies without retraining. For example, an organization might block `api_key`, pseudonymize `employee_id`, and allow approved nonsensitive context.

However, a model trained for personally identifiable information (PII) and protected health information (PHI) categories is not automatically a general content-safety classifier. Do not expect your Nemotron-adapted model to detect every kind of confidential strategy, harmful instruction, or prompt injection. Those require other controls.

### A category-based decision policy

| Finding | Illustrative action | Important qualification |
|---|---|---|
| Secret or credential, such as `api_key` or `password` | Block the entire outbound request | Do not put the value into the rejection message or logs. |
| An identifier approved for reversible masking | Replace it with a scoped opaque token | Keep the mapping in the approved protected store and restore only for authorized readers. |
| Sensitive content prohibited even in contextual form | Block or send for authorized review | Replacing a name may not remove the sensitivity of the surrounding narrative. |
| Approved nonsensitive content | Allow | An allow rule must not become a bypass for raw sensitive values. |
| Uncertain result, unknown label, malformed offsets, or unsupported payload | Stop or hold for authorized review | Do not silently treat an unevaluated request as safe. |
| Detector timeout or unavailable mapping service | Fail closed | Do not retry by sending the original request directly to another provider. |

A policy can prioritize blocking over masking when several findings occur in one request. Define that explicitly. A request containing both a name and a prohibited credential should not proceed merely because the name was successfully masked.

## 3. The architecture that fits your boundary

```text
Trusted application and approved platform components

  User application or agent
       |
       | original request
       v
  Trusted gateway and privacy service
    May use approved Azure or Databricks infrastructure
    - authenticate caller and select policy
    - parse every supported outbound field
    - run fine-tuned OPF and complementary checks
    - block, pseudonymize, or allow
    - retain scoped mappings in a protected store
       |
       +-- block -> return safe reason, no downstream model call
       |
       +-- capture sanitized input for telemetry
       |
       | masked request only
       v
  Downstream generative model
    Claude or another selected model
       |
       | response containing pseudonyms
       v
  Trusted output validation
       |
       +-- capture sanitized output for telemetry
       |
       v
  Authorized restoration and display
```

The gateway can sit between the user query and the model. Your requirement does not prohibit Foundry or Databricks from receiving the original. It prohibits forwarding protected original values into the downstream model processing.

The detector can run in application middleware or in a separate approved service called by the gateway. A separate service can keep the model loaded and share accelerator capacity across applications. A gateway does not need to load large model weights into its own policy runtime.

The enforcement point must be mandatory. Restrict model credentials and outbound network access so an application cannot bypass the gateway. Route fallbacks through the same privacy policy.

For agents, also inspect retrieved documents, tool results, memory, attachments, and later conversation turns before they enter the protected model call. Sanitizing only the user's first message is not enough. Place this control before any unapproved model-based judge or other model that would otherwise receive the original.

## 4. Using your model directly

The local OPF implementation already exposes a Python API and structured detected spans. Its results include the label, start and end offsets, source text, and a placeholder. That makes it a plausible detection backend for your own service. [24]

You would still need to add the following.

1. A service interface or in-process wrapper that loads your exact fine-tuned checkpoint.
2. An explicit mapping from trained categories to policy actions.
3. Request parsing for the actual model protocols your organization supports.
4. A scoped pseudonym generator and protected mapping store.
5. Authentication, authorization, timeouts, audit events, and fail-closed behavior.
6. Response validation and authorized restoration.

**OPF does not need Presidio to be useful in a gateway.** Presidio is an optional orchestration framework, not a prerequisite.

There are two important details in the local OPF API.

- Its normal span result does not expose a confidence score. Do not invent a calibrated probability when adapting that result to another framework.
- Its generic redacted text is not an entity-specific restoration system. Replacing several names with one category placeholder loses the information needed to distinguish them afterward.

Its serialized result also contains original text and raw span values. Forwarding the entire result object to the downstream model or the sanitized trace store would defeat the protection. Construct those payloads from the sanitized text alone, not from the detector's complete diagnostic result.

If OPF reports that tokenization did not round-trip the input exactly, its offsets may be based on decoded text. Treat that warning as a stop or review condition until alignment is validated. Do not apply those offsets blindly to the original message.

## 5. Integrating OPF into Presidio and Data Privacy Stack

Presidio is now a community-governed project under Data Privacy Stack. It provides detection and de-identification components that can run locally, in containers, or in an organization's infrastructure. It is not inherently a hosted privacy API. [1]

### A custom OPF recognizer is feasible

Presidio documents two relevant extension patterns. [3]

- A `LocalRecognizer` runs detection within the analyzer process.
- A `RemoteRecognizer` calls a separate detector service.

For your design, a remote recognizer could call an **approved OPF service hosted in Azure, another approved environment, or your own infrastructure**. The word remote describes process or network separation. Decide which detector service is trusted to receive the original text rather than assuming every external endpoint is acceptable.

The adapter would translate each OPF span into a Presidio `RecognizerResult` with an entity type, start offset, end offset, and score. Register it with the recognizer registry.

Map categories deliberately. For example, an OPF `medical_record_number` category could map to a dedicated enterprise entity type. Do not collapse your fine-grained categories into a single generic category if policy needs to distinguish them.

Because OPF's standard span result has no confidence field, the adapter needs an explicit scoring policy. A fixed adapter score may satisfy the interface, but it is not evidence that the finding has that probability of being correct. Validate any thresholding or recognizer-conflict behavior against labeled data.

Presidio can combine the OPF recognizer with local pattern recognizers, checksums, and other detection methods. That is useful for identifiers whose formats are easier to verify deterministically. Combining detectors does not eliminate false negatives, and conflicting or overlapping spans need an explicit resolution policy.

### Presidio supports masking, but restoration needs design

Presidio Anonymizer provides operators including replacement, redaction, masking, hashing, and encryption. It also provides deanonymization for reversible operations, such as decryption. [2]

Those operations are not interchangeable.

- Redacting a value removes it.
- Masking characters does not preserve enough information to reconstruct the value by itself.
- Hashing is not reversible and can leak linkability or permit guessing for small value spaces.
- Encryption is reversible with a key, but ciphertext may be cumbersome for an LLM to preserve.
- Scoped pseudonyms use a mapping retained by the application.

Presidio's pseudonymization example demonstrates custom anonymization and deanonymization operators with a value-to-token mapping. This is close to your proposed round trip. The documentation explicitly warns that its sample mapping logic is not thread-safe. It is an educational example, not a production token vault. [4]

Presidio alone also does not provide the complete organizational decision policy, destination controls, or authorization for restoring originals. Build those around the analyzer and anonymizer.

### Can this pipeline be used in a gateway?

Yes. The gateway can call an approved privacy service that uses Presidio plus your custom OPF recognizer. Alternatively, the gateway's application backend can use the libraries directly. Neither approach requires deploying the detector inside every agent.

This is a custom application integration using documented extension points. It is not evidence that Foundry or Databricks automatically accepts any Presidio recognizer as a native built-in guardrail.

## 6. Microsoft Foundry and Azure AI gateways

### Foundry guardrails are not the same as your gateway

Foundry documents guardrails at user input, output, and, for supported agents, tool-call and tool-response intervention points. Its controls cover platform-supported risks. Agent guardrails and some risks remain preview features. [19]

Creating a custom guardrail in that interface means configuring a collection of supported controls. The reviewed documentation does not establish a general mechanism to upload your OPF checkpoint as a replacement detector for one of those controls.

The dedicated Foundry PII-filter documentation describes scanning **LLM completions**, with annotate or annotate-and-block behavior by category. That output check does not establish that the original input was sanitized before reaching a model. Foundry has input guardrails for supported risks, but that does not make every detector available at every intervention point. [20]

Your proposed OPF control follows the input-guardrail pattern. It inspects the original within the trusted platform path and stops or transforms the request before the generative call. That is a reasonable architecture, but wiring OPF into it remains custom work.

### A custom gateway can call your model

Azure API Management's AI gateway capabilities provide a way to govern AI traffic. Its general policies can call another service, change a request body, or terminate processing with a response. These are building blocks for a custom privacy integration, not a built-in OPF connector. [13, 14, 15, 16]

A possible composition is the following.

1. The gateway calls the approved OPF or Presidio privacy service using `send-request`.
2. That service returns a policy decision and, when permitted, sanitized content.
3. A blocked request terminates without a model call.
4. An allowed request forwards only the rewritten body.
5. The application validates the response, captures its sanitized form, and restores permitted values for the authorized reader.

Keep the vault and complicated response processing in the application or privacy service rather than embedding them in gateway policy expressions.

**A managed gateway is acceptable under your stated boundary.** Deploying the detector and policy service in approved Azure infrastructure is also acceptable. A self-hosted gateway remains an option, not a requirement. Azure API Management documents that alternative, but its tier and feature support should be checked separately. [22]

Regardless of hosting, ensure that request tracing does not capture raw bodies before the privacy transformation. Keep the mapping and restored output out of the sanitized telemetry collection.

### Foundry agents can use a gateway, but order still matters

Foundry Agent Service documents connected models behind Azure API Management or other AI model gateways. The reviewed documentation also notes restrictions, including lack of this bring-your-own-model support with the Microsoft Copilot harness. [17]

That connection expects a generative-model API. Your OPF classifier should inspect requests inside the gateway, not pretend to be the agent's chat model.

Placing the privacy gateway between a managed Foundry agent and its model can fit your intent because you permit the agent service to receive original input. The gateway must still intercept all relevant model requests, including tool-result processing, summaries, retries, and fallbacks.

Keep restored values out of the model-facing conversation state. Restoration may run in an approved application component, but it should happen after sanitized output capture and only for the reader or an explicitly authorized destination.

### Claude hosting and the provider boundary

Microsoft currently documents two Claude hosting options in Foundry. With **Hosted on Azure**, prompts and outputs are processed on Azure infrastructure and do not leave Azure. With **Hosted on Anthropic Infrastructure**, they are processed on Anthropic infrastructure and may leave the selected Azure geography. [18]

For both options, the documentation describes Anthropic as the seller, operator, and independent data processor for prompts and outputs. It also distinguishes Microsoft's sharing of Marketplace contact, transaction, and usage information. Do not equate that operational metadata with conversation contents, or assume that Azure hosting removes Anthropic's processing role.

Your privacy layer should therefore sanitize before the Claude invocation regardless of the hosting option. Review the selected deployment's terms for retention and safety processing. The gateway controls the content it sends, not every aspect of a provider's processing contract.

## 7. Databricks guardrails and Unity Gateway

### Separate the current and legacy experiences

The current documentation describes Unity Gateway as the enterprise AI governance layer. Service policies provide content-based guardrails for model, model-provider, and supported tool services. The service-policy functionality reviewed here is in Beta. [5, 11]

Its built-in Sensitive Data Detection policy can block or redact selected categories on input and output. It is deterministic and pattern-based, not your fine-tuned OPF model. Its generic placeholders do not establish an application-owned reversible mapping. [6]

The legacy AI Gateway documentation describes a Presidio-based PII detector with a narrower documented category set and substantial protocol limitations. Its guardrails are not supported on custom model-serving endpoints. The fact that legacy Databricks uses Presidio internally does not mean you can register your own OPF recognizer in that managed instance. [9]

Do not mix legacy limitations, current Unity Gateway features, and cloud-specific availability into one assumed product contract.

### Can a custom policy use OPF?

There are two documented possibilities for a custom blocking decision.

**A custom Python policy** can call an internal or external service and return a decision. A wrapper could call your OPF-powered policy endpoint and translate findings into `ALLOW` or `DENY`. The documented runtime is Databricks-managed serverless compute, not your own cluster. Errors and timeouts deny the interaction in enforcement mode. [12]

**An external service policy** calls a compatible guardrail endpoint over HTTPS. You could build that endpoint around OPF or Presidio plus OPF. The contract requires OAuth machine-to-machine authentication, a specific request and verdict schema, and a response within five seconds. This is not a generic URL pointing directly to an OPF CLI process. [7, 8]

Those interfaces make custom OPF-based blocking plausible. They do not turn a verdict-only custom policy into a general reversible request-rewriting hook. The documented built-in redactor can transform content, but its implementation is not an arbitrary custom-checkpoint slot.

For custom OPF masking and restoration, use a request-transforming gateway or application middleware. It may run in approved managed infrastructure. A custom decision policy alone is not enough to rewrite the payload.

### How this fits your intended boundary

Databricks receiving the original request is acceptable in your design. The relevant requirement is that its enforced input control runs before the selected model receives that request.

For custom blocking, the proposed order is the following.

```text
User query
  -> trusted Databricks gateway
  -> custom input policy calls approved OPF privacy service
      -> DENY: no governed model invocation
      -> ALLOW: governed model invocation may proceed
```

An `ALLOW` verdict does not mask the request. For categories that require masking rather than blocking, transform the payload in approved middleware before the governed model call. Use Databricks' built-in redaction only for its documented categories, not as a substitute for your custom OPF taxonomy.

Custom Python policy availability is region-specific, and current documentation lists restrictions involving compliance security profiles and certain serverless network configurations. Verify the AWS or Azure documentation for the actual deployment rather than assuming parity. [12]

The external-policy five-second deadline also makes cold-starting a large detector per request unsuitable. Measure loaded-model latency, queueing, and long-input behavior.

A blocked model-service interaction can arrive as HTTP 200 with a structured `databricks_service_policy` result. Your application must recognize the policy outcome rather than treating every HTTP 200 response as a successful model answer. [8, 11]

## 8. Blocking before a model call

Blocking can be simpler than reversible masking.

The approved detector finds relevant spans. The policy engine checks whether any finding requires denial. If so, the gateway returns a sanitized reason and makes no protected downstream model call.

For example, the reader might receive "This request contains a prohibited credential." The response should not echo the credential.

The key test is not just that the interface displays a refusal. Verify that the protected model endpoint received **zero calls** for the blocked request, including retries, fallback routes, and background summarization. Calls to your trusted OPF detector are expected. Audit other model calls, such as embedding or judge calls, against their own approved data policies.

Do not rely on an instruction telling the agent to invoke the scanner when necessary. A model-selected tool can be skipped. The privacy control should run deterministically before the protected model operation.

## 9. Reversible masking and local restoration

The round trip you describe is feasible for tasks that can operate on pseudonyms. It is usually called pseudonymization rather than irreversible anonymization because the organization retains a way to recover the originals.

The following values are fictional.

```text
Local input
  Draft a reminder to Nora Vale about case C-742.

Outbound model input
  Draft a reminder to [[PERSON_k7m]] about case [[CASE_q2v]].

Model output
  Hello [[PERSON_k7m]], this is a reminder about case [[CASE_q2v]].

Locally restored display
  Hello Nora Vale, this is a reminder about case C-742.
```

Only the approved restoration service and protected store need the mapping. They may run in trusted cloud infrastructure rather than on the user's machine. The downstream model never needs the lookup table.

Typed tokens help preserve relationships, but even a type such as `MEDICAL_RECORD_NUMBER` reveals some information about the input. If that disclosure is unacceptable, use more neutral tokens and assess whether the task remains useful.

### Request-scoped and conversation-scoped mappings

| Mapping scope | Benefit | Cost |
|---|---|---|
| One request and its response | Short retention and less linkability across requests | Cross-turn references require explicit local handling. |
| One conversation | Stable references across turns | Longer-lived sensitive state, more linkability, and more complicated authorization and deletion. |
| Organization-wide identifiers | Convenient cross-workflow joins | Strong correlation risk and a much larger compromise scope. Not the recommended starting point. |

Within the chosen scope, repeated values may need the same token. However, identical text does not always identify the same person, and different strings can identify one person. OPF detects spans, not a complete identity-resolution graph. Do not infer identity equivalence from matching first names.

### Restoration is controlled lookup, not model reasoning

Restoration should use a local allowlist of exact tokens minted for the current authorized scope.

- Never restore an unknown token, an expired token, or another tenant's token.
- Never infer which raw value an altered token was intended to represent.
- Never apply mappings indiscriminately to an entire model-generated object.
- Keep provenance for user-supplied token-like text so it cannot impersonate a minted token.
- Check the reader's authorization for each value or field.
- Restore only in approved display or downstream-local fields.

Presidio's encryption or deanonymization support does not automatically solve restoration after free-form generation. Original offsets no longer identify the same positions once an LLM rewrites text. Locate and validate surviving tokens in the output instead. [2, 4]

The model can omit, duplicate, alter, or place tokens in inappropriate contexts. A valid token is not proof that the surrounding statement is correct or that disclosure is authorized. For sensitive workflows, constrain the output schema and locally verify references before rendering originals.

Do not send restored output back to the downstream model on the next turn. Maintain a sanitized model-facing conversation representation separately from the authorized raw display. Original values can remain in approved platform storage under your policy, but not in the sanitized trace dataset.

### Some tasks lose essential information

A model can draft a generic reminder while using pseudonyms. It cannot accurately calculate someone's age from an opaque date token or sort by a hidden surname.

For value-dependent operations, perform the sensitive computation locally and send only approved derived information, or keep the entire task local. Choose realistic surrogates only when their semantics are appropriate and their privacy implications are understood.

Restoring values after generation does not restore reasoning the model was unable to perform on hidden inputs.

## 10. Collecting sanitized telemetry and building datasets

Your aim is to enable useful content tracing while recording masked representations. That is different from enabling raw sensitive-content capture and hiding the values in the tracing interface.

### Capture at the correct points

The proposed order is the following.

```text
Original query in trusted application or platform
  -> OPF detection and blocking/masking policy
  -> sanitized input capture
  -> downstream model
  -> response validation and privacy screening
  -> sanitized output capture
  -> authorized restoration for display

Sanitized input and output traces
  -> dataset selection
  -> second privacy screening and leakage checks
  -> approved evaluation or training dataset
```

For a blocked request, record safe metadata such as the policy version, action, and detected categories. Do not copy the offending text into a rejection span or exception message.

For an allowed request, record the actual sanitized model-facing representation. Capture the response before restoration, and screen it for newly generated sensitive values as well as invalid tokens.

Keep the mapping separate from the trace. If a conversation needs consistent pseudonyms, retain them within the approved scope without exporting a raw lookup table with the dataset.

### Foundry tracing settings do not automatically anonymize content

Foundry's tracing guidance says that inputs, outputs, and tool interactions can contain sensitive data and recommends redacting or minimizing that data before it appears in telemetry. [23]

Its protected sensitive-content feature routes generative AI attributes into the `AppGenAIContent` table and restricts who can read them. That is an access-control mechanism, not a PII or PHI removal operation. Turning it on does not turn original prompts into masked prompts. [21]

Content collection is useful only when its capture point sees the sanitized representation. Agent-entry spans, parent spans, SDK auto-instrumentation, tool traces, and exception handlers may capture an earlier original. Suppress, sanitize, or route those fields separately under an explicit policy.

You can keep sanitized conversation content while retaining timing, token counts, policy decisions, and model-version information. Check metadata too. User identifiers, document titles, URLs, request tags, and error messages can themselves contain identifying information.

### Databricks inference tables need the same verification

Unity Gateway inference tables log request and response payloads for monitoring and optimization. Their availability does not establish that every logged field has already been rewritten by a privacy policy. [10]

Verify the order and actual stored payloads for your chosen endpoint and guardrail configuration. Do not assume that a masked downstream model request means a raw ingress request or policy-evaluation trace was never stored.

If a built-in logging path cannot guarantee the sanitized representation you need, disable that content path and emit a separate sanitized trace from your middleware. A filtered query or masked dashboard may protect readers, but it does not mean that the source telemetry contains no originals.

### Dataset preparation is a separate release step

Use the sanitized trace store as the dataset source. Exclude restoration mappings, raw display fields, and any separately retained raw operational logs. Decide whether pseudonyms should be regenerated per training example to reduce unnecessary linkability.

Before export, screen every selected input and target output again, check metadata, and evaluate missed spans and residual sensitive context. Keep the detector and policy versions with the dataset's lineage.

Describe the result as privacy-filtered or pseudonymized. Automated masking alone cannot certify that a dataset contains no PII or PHI. A second check and an explicit release policy are still needed.

## 11. Limits that matter in an enterprise deployment

### Detection does not prove that no sensitive information escaped

Presidio explicitly warns that automated detection can miss sensitive information. The same limitation applies to your model. [1]

Context can identify someone even after named entities are removed. Rare diagnoses, small teams, event descriptions, and combinations of dates and locations can reveal sensitive information.

The defensible claim is that the system detects and transforms designated categories under a tested policy. It is not an unconditional guarantee that an external model can never encounter identifying information.

If an organization requires an absolute prohibition for a workflow, use stricter data minimization, approved structured fields, local human review, or a local generative model. A learned span detector alone cannot provide that guarantee.

### Protect the mapping and every other egress path

The mapping store is a sensitive asset. Use tenant and conversation isolation, access controls, encryption, short retention, audit events without raw values, and explicit deletion. Handle concurrent requests and retries atomically.

Do not store mappings in the sanitized trace collection, model messages, browser-accessible debugging objects, or general-purpose request logs. An approved cloud vault can hold the mapping under its own access and retention policy. Avoid globally deterministic plain hashes of common names or identifiers.

Classify embeddings, rerankers, document parsers, optical character recognition services, safety judges, tools, caches, and tracing providers as either approved original-data processors or consumers of sanitized data. Your acceptance of Foundry or Databricks does not automatically authorize every connected model or partner endpoint to see the original.

For unsupported content, such as images or audio, either process it through an approved privacy path or block it. A text classifier cannot validate an unseen image attachment.

Start without external response streaming. Buffer the response locally for validation and restoration. Streaming later requires handling tokens split across chunks and preventing premature release of unvalidated content.

## 12. Applying the layer to fine-tuning workflows

There are two separate training scenarios.

**Training your OPF detector.** Keep the annotated synthetic text and its spans available to teach the detector in the approved training environment. Masking away every target before this training would remove the examples it needs to learn. Your fine-tuned detector is the privacy component being developed. [24]

**Preparing data for a different, externally trained LLM.** Run OPF and the policy layer in the approved platform before the training provider receives examples, validation files, attachments, or evaluation artifacts. You can start with the sanitized telemetry dataset described above. Sanitize both prompts and target responses. Preserve required token consistency within each example or approved scope.

For that external LLM, local runtime restoration does not remove a raw value already uploaded into its training corpus. The filtering must happen before the upload.

Pseudonymization can change the learning task. An LLM trained on placeholders may learn formatting and relationship handling, but not operations that require the hidden values. Evaluate the downstream model on sanitized inputs and the full local-restoration workflow, not just on raw-text benchmark examples.

## 13. A feasible implementation path for this capstone

The capstone's central deliverable remains the fine-tuned model and held-out synthetic-data evaluation. The enterprise privacy layer is a potential application, not work already completed.

### First prototype

Build a small privacy service around the fine-tuned model. A local mock is useful for initial testing, but the eventual detector can run in approved cloud infrastructure.

- Accept a bounded, explicitly supported text request.
- Return spans internally and a separate policy decision.
- Block one illustrative category.
- Pseudonymize another category with request-scoped tokens.
- Use a mock downstream model and capture exactly what it receives.
- Validate the mock response and restore values only for an authorized caller.
- Record sanitized input and output traces, then construct a small screened dataset from them.

Using OPF directly is the simplest starting point. Add Presidio if combining detectors and reusing its operator abstractions makes the implementation clearer.

### Enterprise integration experiments

Once the service contract works, test it in a trusted gateway or middleware path before a Foundry-connected or Databricks-governed model. Keep the provider adapter separate from the detector so several endpoints can share the same privacy policy.

A Databricks-compatible external-policy endpoint is a plausible blocking integration experiment. Custom reversible masking still requires a transformation layer. For Azure, test a gateway policy calling the privacy service before forwarding the rewritten request. For either platform, verify model-facing traffic and actual trace contents rather than only the user-visible response.

### What to measure

| Test | Required observation |
|---|---|
| Blocked category | No protected downstream model request is made. |
| Detector error or timeout | No raw fallback request is made. |
| Masked request | Captured outbound payload contains only the approved transformed representation. |
| Repeated entities | Tokens remain consistent within the selected scope. |
| Cross-tenant or expired token | Restoration is denied without exposing the original value. |
| Model changes or invents a token | Output is rejected, held, or left un-restored under an explicit policy. |
| Conversation continuation | Raw display values are not resent as model-facing history. |
| Logging and tracing | The sanitized trace collection contains no original values from the test cases, mappings, or restored display fields. |
| Blocked-request telemetry | Audit metadata is retained without copying the offending text. |
| Instrumentation order | Parent spans, tool spans, exceptions, and inference tables do not bypass the intended sanitized capture point. |
| Dataset export | The export uses sanitized trace fields and passes a second privacy screen and leakage evaluation. |
| Detection performance | Measure missed spans, residual sensitive characters, false positives, and per-category recall. |
| End-to-end utility | Check whether masked inputs still support the intended task. |
| Load | Measure warm latency, queueing, long-input limits, memory use, and throughput. |

The practical conclusion is that your fine-tuned OPF model could power an input privacy control inside a trusted Foundry or Databricks workflow. Original text may reach those approved platforms, while blocked requests never invoke the protected model and masked requests forward only the approved representation. Presidio is a plausible integration framework, not a requirement. Sanitized telemetry can support dataset creation if it is captured after filtering and before restoration, with separate validation for model traffic, logging, and dataset release.

## References

[1] Data Privacy Stack. (n.d.-a). *Presidio*. https://presidio.dataprivacystack.org/

[2] Data Privacy Stack. (n.d.-b). *Presidio anonymizer*. https://presidio.dataprivacystack.org/anonymizer/

[3] Data Privacy Stack. (n.d.-c). *Supporting detection of new types of PII entities*. https://presidio.dataprivacystack.org/analyzer/adding_recognizers/

[4] Data Privacy Stack. (n.d.-d). *Use Presidio Anonymizer for pseudonymization of PII data*. https://presidio.dataprivacystack.org/samples/python/pseudonymization/

[5] Databricks. (n.d.-a). *AI governance with Unity Gateway*. https://docs.databricks.com/aws/en/ai-gateway/

[6] Databricks. (n.d.-b). *Detect sensitive data with a service policy*. https://docs.databricks.com/aws/en/data-governance/unity-catalog/service-policies/detect-sensitive-data

[7] Databricks. (n.d.-c). *Enforce a partner guardrail with an external service policy*. https://docs.databricks.com/aws/en/data-governance/unity-catalog/service-policies/external-policies

[8] Databricks. (n.d.-d). *External service policy API reference*. https://docs.databricks.com/aws/en/data-governance/unity-catalog/service-policies/external-policy-api

[9] Databricks. (n.d.-e). *Governance for model serving endpoints (legacy)*. https://docs.databricks.com/aws/en/ai-gateway/overview-serving-endpoints

[10] Databricks. (n.d.-f). *Log requests and responses to inference tables*. https://docs.databricks.com/aws/en/ai-gateway/inference-tables

[11] Databricks. (n.d.-g). *Service policies for AI securables*. https://docs.databricks.com/aws/en/data-governance/unity-catalog/service-policies/

[12] Databricks. (n.d.-h). *Write a custom Python service policy*. https://docs.databricks.com/aws/en/data-governance/unity-catalog/service-policies/python-policies

[13] Microsoft. (n.d.-a). *AI gateway in Azure API Management*. Microsoft Learn. https://learn.microsoft.com/azure/api-management/genai-gateway-capabilities

[14] Microsoft. (n.d.-b). *Azure API Management policy reference - return-response*. Microsoft Learn. https://learn.microsoft.com/azure/api-management/return-response-policy

[15] Microsoft. (n.d.-c). *Azure API Management policy reference - send-request*. Microsoft Learn. https://learn.microsoft.com/azure/api-management/send-request-policy

[16] Microsoft. (n.d.-d). *Azure API Management policy reference - set-body*. Microsoft Learn. https://learn.microsoft.com/azure/api-management/set-body-policy

[17] Microsoft. (n.d.-e). *Bring your own model to Foundry Agent Service*. Microsoft Learn. https://learn.microsoft.com/azure/foundry/agents/how-to/ai-gateway

[18] Microsoft. (n.d.-f). *Data, privacy, and security for Claude models in Microsoft Foundry*. Microsoft Learn. https://learn.microsoft.com/azure/foundry/responsible-ai/claude-models/data-privacy

[19] Microsoft. (n.d.-g). *Guardrails and controls overview in Microsoft Foundry*. Microsoft Learn. https://learn.microsoft.com/azure/foundry/guardrails/guardrails-overview

[20] Microsoft. (n.d.-h). *Personally identifiable information (PII) filter*. Microsoft Learn. https://learn.microsoft.com/azure/foundry/openai/concepts/content-filter-personal-information

[21] Microsoft. (n.d.-i). *Restrict access to sensitive content in Microsoft Foundry traces (preview)*. Microsoft Learn. https://learn.microsoft.com/azure/foundry/observability/how-to/traces-sensitive-content

[22] Microsoft. (n.d.-j). *Self-hosted gateway overview*. Microsoft Learn. https://learn.microsoft.com/azure/api-management/self-hosted-gateway-overview

[23] Microsoft. (n.d.-k). *Set up tracing in Microsoft Foundry*. Microsoft Learn. https://learn.microsoft.com/azure/foundry/observability/how-to/trace-agent-setup

[24] OpenAI. (n.d.). *openai/privacy-filter* [Source code and documentation]. GitHub. https://github.com/openai/privacy-filter
