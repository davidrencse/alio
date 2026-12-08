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
