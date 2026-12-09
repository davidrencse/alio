Verified local preview
======================

Implemented hardware and GGUF inspection, native runtime admission, reproducible
baseline experiments, bounded exact-prefix experiments, deterministic optimization
selection and regression rollback experiments. Quantized cache and speculative
decoding remain experimental rather than daily service defaults.

Added an authenticated local OpenAI-compatible chat service, a streaming terminal
client, session-isolated prefix reuse, cancellation checks, and a bounded queue
for concurrent OpenCode foreground and title requests.

Added the OpenCode provider, actual read/edit verification, the alio launcher,
model/session dashboard, private model selection, status/restart commands and a
local runtime snapshot installer. Preserved explicit limits for thinking mode,
longer prefixes, model formats and unverified production milestones.

Verification results are stored in evidence/. This changelog does not assign
historical implementation dates to reconstructed Git commits.

Output-budget correction
-------------------------

Aligned the OpenCode provider and all active saved configurations with the native
8192-token output ceiling. Reserved a 24576-token input budget in the 32K context,
extended the service deadline to 600 seconds, removed stale body-level output
limits, and retained explicit user compaction settings while supplying defaults
for a constrained local context. Added a synthetic long-response regression check
and generated-token/requested-budget telemetry.

Usability and deployment regression fixes
----------------------------------------

An independent usability audit reproduced concurrent model-selection overwrites,
a refresh cursor error and ignored selection overlays with a shared native server.
Fixed those paths, malformed status handling, small-terminal controls and terminal
capability fallback. Added deterministic private-server routing, session-ID
validation, batch configuration prevalidation and rollback, and installer preflight
with atomic executable/configuration writes. Executable evidence is recorded in
evidence/usability-hardening.json and evidence/usability-routing.json.

Extended measured prefix reuse
-------------------------------

Fixed tokenizer transport reuse after idle native connections. Extended startup
calibration to about 14K tokens with conservative fallback. Added bounded native
prompt normalization for streaming tool turns and retained strict exact-prefix
accounting. Added matched long-prefix coding measurements and a real OpenCode
read/edit check requiring actual reuse. The optimization preserves f16 cache,
target-model sampling and the existing 32K allocation.

Exact-input replay latency
---------------------------

Skip redundant native normalization only for identical same-owner input tokens
within calibrated limits. Retain normalization for changed prompts and strict
cache-counter guards for both paths. Added attempt counters, sampled process RSS
and a reproducible full/auto comparison command. Two independent eight-pair runs
passed correctness and the five-percent latency gate; OpenCode read/edit cache
reuse passed again. Growing-conversation and raw decode speedups are not claimed.

Bounded input-token reuse
--------------------------

Reuse already known input token IDs for an identical complete request from the
same owner after successful native completion. Retain one SHA-256 digest and
existing token IDs; changed fields, owners and failed requests cannot reuse it.
Full diagnostic validation still invokes native rendering and tokenization. The
scoped sequential comparison reduced median first-text latency by 5.8 percent
and total latency by 1.3 percent; OpenCode read/edit cache reuse passed again.
