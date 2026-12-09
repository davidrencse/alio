ALIO: Adaptive Local Inference Optimization
==========================================

ALIO controls an installed llama.cpp runtime and provides an authenticated,
loopback-only inference service for local coding workflows. A terminal dashboard
selects local models and resumes OpenCode sessions. The optimization controller
uses measured evidence, exact token prefixes, resource admission and conservative
fallbacks. It does not need a second language model to select configurations.

Release status
--------------

This is a verified local preview, not a generally certified production release.
The tested deployment is an Apple Silicon host with 16 GiB unified memory, the
installed llama.cpp build recorded in evidence, and one pinned Qwen3.5-derived
abliterated Q4_K_M GGUF. The native runtime and model SHA are checked at startup.
Other Ollama models can be selected in the dashboard, but use Ollama's own runtime
and settings. They do not inherit the ALIO cache implementation.

The service uses a 32768-token context with Metal offload, Flash Attention and
f16 attention cache. The OpenCode fast provider explicitly disables thinking and
allows responses up to 8192 tokens, reserves 24576 tokens for input, and bounds
service requests at 600 seconds. Thinking mode has returned empty answers in
smoke tests and is not validated for this integration. No universal coding-quality
claim follows from the synthetic tasks used here.

Run the installed local deployment
----------------------------------

Type ``alio`` to open the dashboard. Arrow keys or j/k select an item. Tab switches
between models and recent sessions in the current project. Enter starts a model
or resumes the selected session. Press c to continue the most recent session,
F5 to refresh health and catalogs, ? for help, and q to exit.

The dashboard opens OpenCode for inference, tool use and persistent conversation
history. Type / in OpenCode for its command menu and /models to switch providers.
ALIO does not implement a second competing coding-agent tool loop.

Additional commands::

    alio open
    alio resume
    alio resume SESSION_ID
    alio new
    alio models
    alio status
    alio restart
    alio terminal
    alio terminal "Write a Python square function."

The ``new``, ``reset`` and ``clear`` launcher aliases open a fresh OpenCode session;
they do not delete stored sessions. ``alio terminal`` uses the minimal in-memory
chat client with thinking explicitly disabled. That client supports /new, /quit
and /exit. Ctrl-C cancels its current generation and closes the connection.

Installation and prerequisites
------------------------------

Python 3.11 or newer, a compatible local llama-server build, OpenCode and the
verified local GGUF are prerequisites. The dashboard uses Python's curses module.
No Python third-party packages are needed. No model or large dependency is
silently downloaded by this repository.

The installer currently updates the already-admitted macOS deployment. It requires
~/.local/state/alio/opencode-managed.json from a verified model/provider setup.
It deliberately fails on a fresh machine without that configuration rather than
inventing model compatibility. CUDA, Windows and generic fresh-machine installers
are not complete.

From the source checkout::

    make test
    python3 -B -m alio discover --output evidence/discovery.json
    make install
    alio restart

The installer stages a complete runtime snapshot outside Documents, keeps the
previous snapshot, installs ~/.local/bin/alio, and records file SHA-256 values
under ~/.local/state/alio. Ensure ~/.local/bin is on PATH. Its user LaunchAgent
is local.alio.opencode. The service binds to 127.0.0.1:8097 and authenticates with
a private file under ~/.local/state/alio. Never copy that file into a repository.

A macOS GUI-user LaunchAgent starts at login, not at system boot before login.
A service launched over SSH must run in the existing user's GUI launch domain.
This release does not install a privileged system daemon.

What is optimized
-----------------

The runtime owns tensors, attention and recurrent state. ALIO reuses exact prompt
prefixes only within a trusted session identity, with model/runtime pinning and
startup correctness calibration. Cache identity is not based on semantic
similarity. A session change erases the previous native slot state. Disk cache
persistence, shifted reuse, lossy active-context pruning and speculative decoding
are disabled in the daily service.

Prefix reuse begins at 2048 common tokens and stops at the maximum successful
startup calibration prompt, currently about 14014 tokens. Larger prompts still
fit within the configured context when resource admission permits, but use fresh
prefill. OpenCode tool definitions can exceed that optimized range. The previous 14K calibration transport failure was traced to an idle tokenizer
connection. Fresh tokenizer transports and a bounded native prefix restore now
pass the extended calibration and the actual streaming tool-turn check.

An earlier measured terminal fixture reduced median fresh/cached request latency from
about 4.01 to 0.46 seconds. That is a repeated synthetic coding fixture with
identical outputs, not a general decode-throughput improvement. Native prefill
fell from about 3604 to 52 ms. Do not extrapolate this to every coding-agent task.

Verification
------------

Run the unit suite without loading a model::

    make test

Run real inference checks only when the local service is healthy and idle::

    alio verify --output evidence/terminal-client.json
    python3 -B tests/verify_opencode.py

The terminal check excludes one warm-up, measures three fresh/replay pairs,
checks function ASTs without executing generated code, checks growing history,
cross-session isolation, cancellation and recovery. The OpenCode check creates
a disposable source file and verifies that actual read/edit tool calls produce
a correct square function. It can take several minutes on a constrained host.
It explicitly authorizes tools within that disposable test session.

Reports record model identity, configuration, timing and validation results.
ALIO reports do not persist prompts, credentials, repository contents or generated
answers. OpenCode retains its own session history according to its configuration.
Synthetic tests are not a substitute for broad coding quality or stability tests.

Operations and limits
---------------------

The service admits one active inference and at most two waiting requests. Waiting
is bounded at 60 seconds; overload returns HTTP 429 or 503. It reserves memory
before model admission, monitors native memory/pressure, checks checkpoint bounds
and refuses inference when its guard is unhealthy. It uses one unified memory
pool on Apple Silicon. Resource guards reduce risk but are not a claim that all
OS pressure or out-of-memory conditions can be eliminated.

Use ``alio status`` for prompt-free service telemetry. If unavailable, inspect
~/.local/state/alio/service.err.log, check the model/runtime identity, and use
``alio restart`` once inference is idle. Restart refuses while an active request
is visible. Background crash restart is throttled by the user LaunchAgent.
No unattended loop should keep restarting a resource-rejected model.

To stop the local service::

    launchctl bootout gui/$(id -u)/local.alio.opencode

To start the installed service again::

    launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.alio.opencode.plist

For rollback, restore the previous runtime snapshot under ~/.local/state/alio,
then restart the user service while idle. OpenCode configuration backups from the
integration are stored there too. Keep backups private. The original Ollama
provider remains independently usable.

Project state and history provenance
------------------------------------

Machine-readable requirements, contracts, capabilities, verification evidence,
limitations and the next executable task live under project/. Experimental reports
live under evidence/. The current implementation stage and unmet requirements
are authoritative in project/state.json; the presence of a feature is not a claim
that all production-hardening milestones are complete.

If the repository contains a September-to-December retrospective history, it is
an explicitly reconstructed history of this delivered source snapshot. Historical
Git dates model a development sequence; they are not dates of actual implementation,
benchmark execution, review or release. GitHub pull requests for reconstruction
are created when the repository is populated. Measurements retain their actual
recorded timestamps. See project/history-provenance.json.

Publishing the reconstructed source
-----------------------------------

The requested remote is https://github.com/davidrencse/kvi.git. The local history
uses the connected account's profile name and verified account-specific GitHub
noreply address for both author and committer. No additional attribution trailer
is added. Forty feature merges and their modeled pull-request metadata are
recorded in project/history-manifest.json. That file does not claim that actual
GitHub pull requests existed historically or have been created.

Command-line Git must be authenticated before publishing the exact local commit
objects. Once authentication is configured, run::

    python3 -B scripts/publish.py

The publishing script audits identity, repository URL and clean state, then pushes
main and the feature branches. It never force pushes and does not create GitHub
PR artifacts. The connected source-control API cannot override this release's
explicit commit author/date requirements, so it is not used as an upload fallback.

Long-prefix verification
-------------------------

The extended synthetic fixture measured a 13.95-second median fresh request and
a 0.55-second repeated request at about 10K prompt tokens. Measurements include
tokenization, the native prefix restore and visible generation. Identical coding
outputs, changed follow-up code, isolation and cancellation were verified. An
actual disposable OpenCode read/edit task also reused 19036 cached tokens across
two requests. These results do not imply a decode-throughput increase or a
universal speedup. See evidence/live-optimization.json.

Run the longer scoped checks while the local service is idle::

    alio verify --long-prefix --output evidence/long-prefix-coding.json
    python3 -B tests/verify_opencode.py --require-cache-reuse

Exact repeated inputs
----------------------

Two additional comparisons of the same approximately 10K-token coding fixture
measured about 0.55 seconds with native normalization and 0.49 seconds when
identical same-owner input tokens skip the redundant probe: about 11 percent
lower total endpoint latency. Each run used eight alternating measurement pairs
and one excluded warm-up pair, with identical correct outputs. Changed tool turns
retain normalization and passed the OpenCode read/edit reuse check. This is an
additional exact-repeat latency gain, not a raw decode-throughput improvement.
See evidence/exact-replay.json and evidence/exact-replay-repeat.json.
