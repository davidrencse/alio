Local deployment acceptance and recovery
=======================================

The supported daily path is dashboard -> OpenCode -> authenticated ALIO endpoint
-> pinned llama.cpp -> verified local GGUF. The separate Ollama path bypasses the
ALIO service and is labeled accordingly in the model picker.

Acceptance gates
----------------

* Unit, contract and concurrency tests must pass before staging a runtime.
* Native startup must pass model/runtime identity, resource admission, memory
  allocation and checkpoint validation. Failed prefix calibration disables reuse.
* A deployment smoke test must return an actual nonempty answer.
* The coding integration check must complete read/edit tool calls and leave a
  correct AST in its disposable fixture, with no provider errors or retries.
* Test evidence must identify scope. No synthetic result certifies general model
  quality, long-running stability or another hardware platform.

Configuration and sensitive data
--------------------------------

The repository contains no bearer key. The local key belongs to the logged-in
user and must have mode 0600. The local state directory should have mode 0700.
The native runtime has its own random credential and private ephemeral port.
Its slot save directory is not writable and public slot save/restore operations
are not exposed by the gateway. Cache persistence is disabled.

The gateway accepts bounded text chat and one completion per request. Unsupported
images, oversize bodies, conflicting session identities, invalid token counts and
native override fields are rejected or prevented from reusing state. Remote
binding and a multi-user security boundary are not supported deployment modes.

Failure handling
----------------

HTTP 401 means the local credential is absent or wrong. HTTP 429 indicates the
bounded queue is full. HTTP 503 means startup, an unhealthy backend or an expired
queue wait. HTTP 502 indicates interrupted local inference. Partial streams are
not marked successful. The terminal client rejects missing completion markers,
unsupported finish reasons and empty answers.

When a model fails repeatedly, keep the last working snapshot, preserve the safe
failure report and inspect resource pressure. Do not enable quantization or
speculation to hide an unexplained correctness failure. Confirm the Ollama
fallback independently if it is needed.

Remaining production work
-------------------------

An unattended multi-day soak, broader coding evaluation, dependency version
lifecycle, fresh-machine install and rollback fault injection, long-context
quality evaluation, and CUDA/MLX portability remain outstanding. There is no
published general availability, quality-equivalence or universal speedup claim.

Output truncation recovery
--------------------------

The ALIO provider advertises 8192 output tokens and a 24576-token input budget
within the actual 32768-token context. Service generation has a 600-second
deadline. Configuration migration aligns global, managed and dashboard-selection
provider settings during installation, removing stale body-level token caps.
Reload OpenCode configuration and reselect the ALIO model or reopen the client
after migration. A long-response limit is finite; repeated or unbounded model
output can still exhaust it. Existing partially edited files are not repaired
automatically by changing token limits.

Independent usability audit
--------------------------

The launcher uses a private OpenCode server unless --server or --standalone was
explicitly supplied. This prevents a shared background server from ignoring the
selected configuration. Session storage remains OpenCode's own storage. The
inference backend remains the same bounded ALIO service; no extra model copy is
loaded merely by selecting a model or opening metadata catalogs.

Model selection snapshots are immutable, private and addressed by configuration
content. Concurrent choices cannot overwrite one another. Identical choices
reuse the same snapshot. These files contain configuration and key-file references,
not chat history or embedded bearer tokens. They remain available for native
configuration watchers. A new configuration version produces a new snapshot.

Migration validates all candidate configurations before changing any. If a later
write fails, earlier writes are restored. Installer preflight rejects malformed
source and unexpected LaunchAgent execution before replacing the runtime. Launcher,
manifest and LaunchAgent writes use atomic file replacement. This covers tested
validation and I/O failures; it is not a multi-file power-loss transaction.

Validated streaming prefix normalization
----------------------------------------

The pinned native chat stream does not expose every generated token ID. Before
reusing a streaming slot for changed input tokens, ALIO establishes a known prefix through a
single-token native completion of the previous prompt. It validates returned
token IDs, cache/processed counts and non-truncation, then checks the next actual
request against the known exact sequence. Failure disables reuse and clears the
unproven state. No sampled-token guessing, disk checkpoint, precision change or
new model copy is involved. All reported endpoint latency includes this step.

Startup calibration grows through about 2.6K, 7K and 14K prompt tokens. If a larger
case fails, only earlier successful cases remain eligible. A checkpoint-allocation
violation still disables reuse entirely. Larger prompts use fresh prefill.

For identical input token sequences from the same trusted owner, ALIO skips this
normalization probe within the calibrated bounds. Cache-counter validation and
owner isolation still apply. The status counters exact_replay_attempts and
prefix_restore_attempts identify the attempted paths; they count attempts rather
than successful cache hits. The diagnostic request header
x-alio-prefix-validation: full forces normalization for a matched baseline;
auto is the default. Other values and duplicate headers are rejected.

Run a bounded exact-repeat comparison while the service is idle::

    python3 -B -m alio replay-check --output evidence/exact-replay.json

This check primes one synthetic prompt, excludes one warm-up pair and alternates
eight full/auto measurement pairs. It rejects output differences, accounting
failures, interference and latency gains below five percent. Reported sampled
native RSS is a process measurement, not total unified-memory peak.

Exact-request tokenization reuse
--------------------------------

Within the calibrated range, identical complete request digests from the same
owner can reuse the input token IDs from the last successfully accounted request.
This avoids redundant template/tokenizer calls. The service retains one SHA-256
digest in memory, clears its eligibility during execution and does not persist
request text. Changed request fields, owner changes and interrupted inference
require native tokenization. Full prefix validation also forces tokenization.
The tokenization_replays status counter counts this path.

This behavior is scoped to the pinned GGUF, template and runtime. The inspected
template contains no time functions; templates or runtimes with dynamic rendering
require separate validation. The before/after eight-repeat fixture measured
66.4 to 62.6 ms first-text latency and 490.5 to 484.2 ms total latency. The runs
were sequential across a service restart, so this small gain is not evidence of
statistical significance or general task improvement. Reproduce with an idle
service by recording replay-check reports before and after the code change, then::

    python3 -B tests/verify_tokenization.py --before evidence/tokenization-before.json --after evidence/tokenization-after.json --output evidence/tokenization-comparison.json
