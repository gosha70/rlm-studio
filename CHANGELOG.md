# Changelog

All notable changes to RLM Studio (formerly RLMKit) are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added — evidence-gated prompt refinement for profile supplements (#78)

- Settings → Profiles gets a **Refine RLM prompt** panel on custom profiles.
  It proposes a new RLM supplement from runs of that profile that failed or
  degraded, evaluates it against the current supplement on held-out
  `longdoc-v1` cases, and lets you accept, reject or later roll back. See
  `docs/rlm-prompt-tuning.md`, "Evidence-Gated Refinement".
- **Proposal:** one model call through the versioned
  `prompts/refine_supplement.yaml` over a redacted evidence digest, the
  current supplement and the base prompt. The server computes the diff and
  stores the exact digest sent.
- **Evaluation:** baseline and candidate run through the Compare matrix path
  at temperature 0 for 2–5 repetitions, with an optional judge. Cases whose
  document matches a source run are excluded by content hash. A provider
  failure leaves the evaluation incomplete instead of counting as a wrong
  answer.
- **Decisions:** nothing writes the profile except Accept and Rollback. Both
  run under the config lock, re-check that the supplement is unchanged since
  the proposal, and use a save that reports failure. A deterministic
  regression is flagged, makes Reject the default, and needs an explicit
  acknowledgement to accept. Rollback restores the exact prior RLM prompt
  state, including following the prompt group again.
- **Records and API:** a `refinements` table (telemetry migration 4, which
  also adds `runs.profile_id` and `runs.content_sha256`) keeps each
  proposal, evaluation, decision and rollback.
  `/api/profiles/{id}/refinements/…` routes cover source runs, holdout cases,
  create, list, get, evaluate, accept, reject, rollback and `export.jsonl`.
  Benchmark dataset location for installs without a checkout:
  `RLM_STUDIO_REFINEMENT_DATASET`.
- Known limits of this first version (single process, no retry, no cost
  estimate, a reported but unrepaired split-brain on a failed status write)
  are listed in the docs; hardening is tracked in #114.

### Fixed — profile edits keep custom prompts (#78)

- Saving a profile card no longer sends `system_prompts: {}`, which wiped any
  custom per-mode prompt on every unrelated edit. The card now has a custom
  RLM prompt field; clone and export keep the prompts.
- Profile edit and delete take the config lock and run off the event loop.

### Changed — LiteLLM timeouts and connection errors are provider failures (#78)

- `LiteLLMAdapter` raises `ProviderFailureError` (a `RuntimeError` subclass,
  so existing handlers still catch it) for timeout and connection errors,
  with the same message text as before. The result's `failure_kind` now says
  a provider failed, so callers can tell an outage from a model answer.

### Added — batched, controller-dispatched subcalls (#77 item 3)

- The v2 `subcall` action accepts `calls: [{prompt, query}, …]` as well as the
  original single `prompt`/`query` form. The controller runs the children
  itself with their own adapter and sandbox copies; a v2 subcall is never
  compiled to Python and never executed by the sandbox, so it also works with
  the subprocess sandbox.
- A new `SubcallLedger` pre-reserves an equal share of the parent's remaining
  cost, tokens and controller steps for each child and folds actual usage back
  in on completion, returning unused headroom for later batches. A child does
  not start a call whose estimated initial prompt cannot fit its share.
  Provider usage is known only after a response, so one in-flight call can
  overshoot; the overage is recorded, a shared stop flag prevents every
  still-queued child from starting, and the run stops with a budget warning
  instead of continuing. Wall-clock time is not divided: every child carries
  the parent's common absolute deadline. Concurrency is capped by provider
  kind — 2 for local Ollama, LM Studio and vLLM, 4 for cloud — and an action's
  requested `max_concurrency` can only lower that cap.
- Answers stay in input order and become one registered list result, readable
  with `read_result` and stubbable by compaction. The subcall execution row
  carries aggregate child input/output tokens and, when pricing is known,
  aggregate cost, so trace and persisted telemetry totals reconcile with the
  run totals. The step row persists `cost_known`, so a known zero survives
  and an unpriced token-bearing subcall remains "Unavailable" rather than a
  fabricated `$0.00`. A failed child becomes an error string in its slot
  instead of failing the batch.
- Prompt 2.3 documents the batched form and the `chunk()` map-reduce workflow.
  The legacy `RLM` REPL path runs batched actions serially through its existing
  `subcall()` binding.

### Added — lossless in-run compaction (#77 item 2)

- The RLM loop now estimates the exact pending prompt before every call
  (nudges and the last-step final nudge included) through
  `count_tokens(messages=...)`, with a `last_clamp_info` + chars/4 fallback
  for adapters that only count text. When it would leave less than
  `compaction_reserve_tokens` (default 4,096) below the model's context
  window, older execution previews are replaced with
  `[result rK: N chars; read_result('rK', ...)]` stubs and older assistant
  actions with their one-line action; the most recent
  `compaction_keep_last` (default 4) pairs stay verbatim. The full payloads
  remain in the result registry, so the transform is lossless and
  `read_result` still returns them byte-for-byte.
- A provider context-window exception now compacts (`overflow_retry`) and
  retries the same step once before the existing synthesis/limit-warning
  fallback; a second overflow on that step falls through with the step
  recorded.
- Compaction is a first-class canonical action: a raw `compaction` trace row
  (trigger, token estimates, stubbed ids), its own timeline colour, a
  `decision` replay step, and no promotion to `final`. New `execution:`
  settings `compaction_reserve_tokens` and `compaction_keep_last`.

### Fixed — per-step cost in execution traces (issue #94)

- Every step in a trace now carries its own `cost_usd`, priced from the
  step's model and token counts through the same LiteLLM cost map the run
  total uses (`infrastructure/llm/pricing.py`). A token-bearing step whose
  model is not in that map reports `null` — the UI's "Unavailable" — rather
  than a fabricated `$0.0000`; a row with no tokens of its own (subcall,
  runtime fingerprint) is a genuine `$0.00`. Both builders are covered:
  in-memory executions and telemetry-backed runs, the latter falling back to
  the run's model when a step row has none.
- Added a `StepDetail` story and component tests for the three cost states.

### Fixed — in-process cells no longer overlap an official engine run (issue #90)

- Studio's in-process sandboxes (`PyReplEnv` behind the local sandbox, and the
  restricted sandbox the server uses by default) and the official engine's
  in-process `local` REPL now share one process-state gate. Studio cells take
  the shared side and still run in parallel with each other; an official
  `local` run takes the exclusive side for the whole run, because `rlms` swaps
  `sys.stdout`/`sys.stderr` and changes the working directory inside the
  dependency, beyond the reach of Studio's thread-local capture. A Compare
  grid pairing an `rlm` slot with an `rlm_official` slot can therefore no
  longer run a Studio cell inside that window. Docker and subprocess sandboxes
  mutate nothing in this process and never take the gate.
- The official engine's "busy" message and local-environment note now name
  Studio's own cells as possible holders.

### Added — model-vs-account check and a startup probe (issue #95, scopes 2 and 4)

- Saving a provider now compares its configured model against the provider's
  live model list (bounded to five seconds) and records
  `model_check_status` (`available` / `unavailable` / `unknown`), up to five
  `model_check_alternatives`, and when the check ran. A missing model is
  flagged in the Settings row with the alternatives; a timeout, rejected key
  or malformed discovery response records `unknown` — it neither fails the
  save nor downgrades the provider's status. The check is refreshed whenever
  the model, endpoint or key changes (cleared before the new discovery so the
  old destination's result is never shown) and by manual and background
  probes.
- Every configured provider is tested once about three seconds after the
  server starts, so a stale key or retired model is visible on a fresh launch
  rather than only after a failed run. The recurring timer stays off by
  default; `RLM_STUDIO_STARTUP_PROBE=0` disables the one-shot. It shares the
  periodic thread's stop event and stale-result guard.
- The probe path no longer sends a process-environment API key to a provider
  with a custom endpoint: that destination must carry its own saved key, the
  same boundary discovery already enforced.

### Fixed — actionable provider failures (stale key, retired model)

- A failed run now answers with a card naming the cause and the fix instead
  of a provider SDK traceback — authentication, model not available, rate
  limit, connection, timeout. It is built once in
  `application/services/provider_failure.py`, so Direct, RLM, RAG and the
  Official engine all say the same thing. RLM previously returned an empty
  answer, which the Chat UI rendered as "Error: Execution failed"; the error
  branch now also falls back to `result.error` when a mode returns no answer.
- The provider row persists the classification of its last failed probe
  (`last_failure_kind` / `last_failure_cause` / `last_failure_fix`) from both
  manual Test Connection and the background cycle, and shows
  `Last failure: <cause> · <fix>` until a successful probe or a change to
  the probed configuration clears it.
- The release gate's customer-journey plan now requires deliberately bad
  keys and retired model ids to produce the cause-and-fix message.

### Added — `py.typed`: mypy now checks across module boundaries

- The package ships a `py.typed` marker (both wheel and sdist), so a
  consumer's mypy sees real types instead of `Any` for every `rlmstudio.*`
  import. `[tool.mypy]` sets `mypy_path = "src"` so the source tree and the
  installed distribution resolve to one module name.
- Turning the check on surfaced 20 latent cross-module findings, all fixed:
  the mode constants carry their exact literal types; the result-registry
  kwargs are a `TypedDict` rather than `dict[str, int]`; `ScriptedLLM`
  implements `LLMPort`'s async streaming members; the failure-category
  response literal is mapped explicitly; and the official-engine result box
  is typed.
- The two annotations added in #95 only to work around the missing marker are
  removed.

### Removed — retired model identifiers and a dead price table

- The packaged default config no longer carries a `pricing:` block. Nothing
  read it: `LLMConfig.pricing` had no consumers, and every cost path prices
  through `domain/model_catalog.py`. The field, `LLMConfig.get_pricing` and
  the `ModelPricing` export are removed — a pre-release API cleanup, since
  the package is still `1.0.0rc1` and nothing consumed them. An older config
  file that still contains the block loads unchanged and drops it on the next
  save.
- `ui/utils.PROVIDERS` — an unused table of retired OpenAI/Claude/local ids
  with its own prices — is deleted. `LLMConfigManager.VALID_MODELS` now
  derives from the domain catalog, so its offline validation accepts current
  models instead of rejecting them.
- Docstring examples name current models, and a guard test fails if the
  packaged default config names a retired model or reintroduces a pricing
  block.

### Fixed — LLM Provider configuration

- **The Model field no longer offers browser-history values.** It is a plain
  text input, so the browser surfaced every id ever typed into it
  (`Qwen/Qwen3-32B`, `llama2`, …) even when the configured endpoint served none
  of them. The field now opts out of autofill, states which endpoint its live
  list came from, and calls out a saved model the endpoint no longer serves
  instead of retaining it silently. Model examples that had already aged
  (`Qwen/Qwen2.5-7B-Instruct`, `mistral`, `neural-chat`) are replaced with
  provider-agnostic hints.
- **"Connected" is dated and is never shown without a test.** Rows show
  `Last tested YYYY-MM-DD HH:MM:SS` instead of "6m ago"; refreshing the model
  list no longer marks a provider connected; editing the model, endpoint or
  API key clears the previous result; clearing an endpoint override now
  actually removes it (JSON null was being treated as "field omitted"); and
  with scheduled testing enabled the list revalidates so background results
  appear without a reload.
- **Model discovery uses the key being configured, and says when it failed.**
  A new `POST /api/llm-providers/models` authenticates with the form's key
  (or the saved key in edit mode), returns `source: live|unavailable` with an
  error instead of substituting the static catalog, and is uncached so
  Refresh really re-reads the endpoint. A compatible gateway's model list is
  returned unfiltered; on the official endpoint only known non-chat families
  are dropped, so `chatgpt-*` and models released after this list was written
  stay selectable. An in-flight form test is discarded when the values change
  underneath it.
- **Credentials stay with their destination.** A saved key is only used for
  the endpoint it was saved with (changing the endpoint requires re-entering
  it); form requests must reference an existing provider whose backend
  matches, so one provider's secret cannot be borrowed under another
  backend; an environment key is never sent to a caller-supplied host; cloud
  model discovery queries a configured compatible gateway instead of the
  vendor's public API; and discovery errors are redacted before they reach
  the log as well as the response.
- **Connection-test failures name the cause and the fix.** The test routes now
  return the shared classifier's `failure_kind` / `failure_cause` /
  `failure_fix` instead of only the raw upstream detail.
- **The user guide documents how to add and test a provider**, and the v1.0.0
  frontend test plan carries the DGX Spark / local-vLLM walkthrough.

### RLM working state — result registry and `read_result` (PR 1 of #77)

- **Added:** every v2 `inspect` result is now kept in full on the controller
  side as `r1, r2, …` (the newest is also `last`) and the model receives a
  bounded preview (`result_preview_chars`, 10,000) that ends in a marker
  naming the id and the exact offset to continue from. A new inspect tool,
  `read_result(name, start, end, max_chars)`, returns any character range of
  a stored result; a readback is a step, never registers anything, and
  never changes `last`. Results above `spill_result_above_bytes` (16 MiB)
  are spilled to a per-run scratch directory (kept, not dropped) with
  character→byte checkpoints so offsets stay exact for non-ASCII content;
  the in-memory total is bounded by `max_registry_bytes` (64 MiB) and
  spilled results are evicted, oldest first and never `last`, only past
  `max_spill_bytes` (256 MiB). The scratch directory is removed when the
  run ends, including on failure. Settings live in the library config's
  `execution:` section (`rlm_studio_config.default.yaml`).
- **Changed:** v2 inspect actions (and the coverage guard's automatic
  `outline_file`) are executed by the controller against the content
  (`application/services/inspect_dispatcher.py`) instead of being compiled
  to Python for the sandbox; the trace still records the same display code.
  Only the v1 free-form code path runs in the sandbox, with its 10,000-char
  stdout cap unchanged. `chunk()` results are stored and previewed as JSON
  rather than a Python list repr. Execution trace rows carry `result_id` /
  `result_chars`, and `readback_of` on a `read_result` row; the runtime
  fingerprint records `prompt_version`.
- **Bounded by the controller, not the sandbox:** moving the pattern tools
  out of the sandbox also moved them out of its timeout, so a model-written
  pattern with a quantifier inside a quantified group could backtrack for
  hours (`re` holds the GIL while it does, so neither a signal nor a
  watchdog thread can stop it). `grep` / `grep_file` now take a `timeout`
  that bounds the regex engine across the whole call —
  `pattern_timeout_seconds`, default 5 s, the sandbox's old default — and a
  breach is reported as a step error telling the model to simplify the
  pattern. `read_result` clamps `max_chars` to `result_preview_chars`:
  without it, one call could write a whole stored result, up to 256 MiB,
  into the trace row that is saved with the execution and streamed to the
  UI. Adds `regex` as a direct dependency (already present via tiktoken);
  it is the only engine here that checks a deadline while matching.
- **Prompt:** `system_prompt_v2_0.yaml` is protocol revision 2.2: the
  `read_result` tool, one example, and a rule to continue a truncated
  preview rather than repeat the inspection.
- **Spec:** `specs/rlm-working-state/` (plan D1/D2); design document §4.5;
  limitation §9.9 retired.

### Official-engine interop (`rlm_official`)

- **Added:** a fourth execution mode, `rlm_official`, that runs the paper
  authors' implementation ([alexzhang13/rlm](https://github.com/alexzhang13/rlm),
  PyPI `rlms`) as an engine inside the Compare matrix and Chat — under the
  same budgets, traces, telemetry and ranking as Studio's own loop — so one
  run can benchmark Official-RLM vs Studio-RLM vs Direct vs RAG on the same
  document, provider and model. Optional: `pip install "rlm-studio[interop]"`
  (included in `[all]`). `GET /api/engines` reports availability; the UI
  disables the option with the reason while the package is absent, and a
  request naming the mode is rejected with the same reason before any
  session or telemetry side effect. Provider mapping: `openai` / `anthropic`
  use the engine's native clients; `ollama` / `lmstudio` / `vllm` go through
  its OpenAI-compatible client at the provider's endpoint. Studio's `docker`
  sandbox maps to the engine's Docker environment; any other sandbox runs the
  engine's in-process `local` REPL, which is not isolated and is flagged on
  every such run. Cells and traces carry an "official rlms x.y.z" badge.
- **Depth and concurrency semantics:** Studio counts levels of sub-RLM while
  the engine counts the depth at which a node degrades to a plain model call
  and its root already occupies one level, so the recursion budget is
  translated (N → N+1); a budget of 0 cannot be reproduced faithfully (the
  engine downgrades sub-calls instead of refusing them) and says so in the
  run's notes. Because the in-process `local` REPL redirects the whole
  process's output and working directory around every code cell, official
  runs and their batched sub-calls are serialised; a cell may spend up to a
  quarter of its timeout queueing, that time comes off its own budget, and a
  cell still waiting after it reports the engine as busy. The same gate keeps
  Studio's own in-process cells out of that window, so an official cell and an
  `rlm` cell in one grid can no longer overlap. The
  engine's deadline is also set just inside Studio's wall-clock guard so a run
  that runs out of time stops itself and reports its spend, leaving the guard
  as the backstop for a REPL stuck inside one iteration. The Docker sandbox
  has none of these restrictions.
- **Known limitations:** the engine does not stream (no TTFT / decode
  timings, no token events over WebSocket); it reports token usage per run,
  so step rows show 0 tokens while totals are exact; a run whose engine
  reports no price and for which Studio has none is flagged
  (`cost_known=false`) and ranks last on the cost metrics rather than
  counting as free, and a $0 answer from Studio's price table for a *cloud*
  model that did consume tokens counts as no price rather than as free, while a
  locally served model keeps $0 as its real price; a run the engine
  stopped for breaking a cap still reports the spend, steps and partial
  answer it had reached, and a token breach with no price attached is priced
  from the slot's own cost table while a cost-cap breach reports 0 tokens and
  says so and a timeout reports its cost as unknown rather than as $0;
  conversation memory is not delivered to the engine; the
  mode is UI / REST only — the Python client's `compare_matrix()` does not
  accept it in 1.0. A REPL execution that never returns is stopped by
  Studio's wall-clock guard (the engine only checks its timeout between
  iterations); with the `local` environment the abandoned thread lives on
  until the server restarts, and because the engine runs that code inside the
  server process, code that never finishes keeps the process's output
  redirected and its working directory moved and makes every later official
  run report the engine as busy. The Docker sandbox has none of that: the
  container owns the runaway code.
- **Architecture:** new `RLMEnginePort` (application layer) and
  `infrastructure/engines/rlms_adapter.py`; `RunRLMOfficialUseCase` enforces
  the wall-clock and post-run token / cost caps around the engine. Mode
  literals are now centralised as the `ExecutionMode` / `ChatMode` aliases
  next to the `MODE_*` constants.

### Reproducible benchmarks (`BENCHMARKS.md`)

- **Added:** `rlm-studio bench` — runs a YAML task set across providers ×
  engines through the same code path as the Compare page, scores every
  cell with a deterministic exact/contains match and the pointwise LLM
  judge (`judge_pointwise.yaml`, rubric hints per case, model + prompt
  version recorded), classifies failures and timeouts with the Dashboard's
  outcome classifier so they are counted rather than dropped, and writes
  `results.json` / `results.md` plus the results section of
  `BENCHMARKS.md` between its markers. `benchmarks/run_benchmark.py` is a
  thin wrapper.
- **Added:** `benchmarks/longdoc-v1.yaml` — 14 cases across ~5K / ~50K /
  ~150K tokens and four task types (needle, synthesis, aggregation,
  refusal). Documents are deterministic synthetic texts with planted facts
  (contamination-free), this repository's docs, and two public texts
  (RFC 9112 / 9110, Project Gutenberg #1342) fetched on demand and pinned
  by sha256; aggregation targets on the public texts are counted from the
  text, so they are contamination-free too. Licences are listed in the
  dataset's `sources:` block.
- **Added:** `BENCHMARKS.md` — methodology, how to reproduce, caveats, and
  an explicit "not the paper's benchmark" note; the results block is only
  ever regenerated by the runner.
- **Changed:** the public Python client's `compare_matrix()` now accepts
  `rlm_official`, and `rlmstudio.api.build_matrix_slots` /
  `build_llm_adapter` are public.
- **Measurement integrity:** an answer's number must appear as its own number
  to satisfy a counting case, so "172" no longer passes for an expected 72;
  counted phrases are matched across line breaks, so the hard-wrapped public
  texts no longer undercount ("MUST NOT" in RFC 9110 is 77, not 72); official
  cells run one at a time unless `--sandbox docker` is given, so a
  multi-provider grid no longer loses them to the engine's one-run-at-a-time
  REPL; a failed judge call costs one cell its score rather than the run; a run
  that stops part-way writes `results.partial.json`; and a corpus file that
  fails its digest is discarded so the next `--fetch` replaces it.
- **CI:** a `bench-smoke` step runs the whole pipeline on offline fakes
  (every engine through the real use cases, a failing provider, the judge
  path, page regeneration) on every push.

### Security

- Two regular expressions that run on uploaded document text took quadratic
  time on crafted input. The single-file `[File: name]` header pattern in
  `tools/content.py` (CodeQL `py/polynomial-redos`, high) took 1.4 s on a
  document starting `[File:` plus 20,000 spaces. The multi-file index
  pattern in `RunRLMUseCase._extract_attached_files`, which CodeQL did not
  flag, took 2.2 s on 20,000 blank lines and ran on the request path. Both
  are now linear (under 1 ms on the same inputs), and the index parser
  reads only the index block, so a line in a document that looks like an
  index entry is no longer read as one.
- `tornado` removed from the dependencies. CVE-2026-126347 /
  GHSA-5cjw-f85j-cv6r newly failed `pip-audit` on every branch: browsers
  treat a redirect target that starts with three or more slashes as
  protocol-relative and `urllib` does not, so the 6.6 fix for the
  `RedirectHandler` open redirect (CVE-2026-116578, below) was incomplete.
  Checking where the floor came from showed tornado was no longer needed.
  It was declared only to set a minimum version, commented "transitive via
  litellm", but litellm has never required it: it came in through
  `streamlit`, and removing the Streamlit prototype (below) left nothing
  that does. Nothing in `src/` imports it. Since then every install carried
  an unused package and its advisories. If a dependency pulls tornado in
  again, `pip-audit` will report any advisory against it.
- `pyasn1` 0.6.4 → 0.6.5 and `pypdf` 6.21.3 → 6.21.4 — seven advisories
  published after the 2026-10-30 sweep: CVE-2026-119194/119195/119196/119197
  in `pyasn1`, and CVE-2026-119203 plus two others in `pypdf`. `pyasn1` is
  transitive via `pyasn1-modules` ← `google-auth`, and `pyasn1-modules`
  already allows `<0.7.0`, so a declared floor is all that was needed.
  `pypdf` sits on the document-parsing path, so it was exercised by hand as
  well as by the suite: a text-bearing PDF uploaded through
  `/api/files/upload` round-trips its content byte-exact. Third fresh batch
  in four days — `pip-audit` must be re-run on the day of the cut, not
  earlier in the week.
- `tornado` 6.5.10 → 6.6 — CVE-2026-116577, CVE-2026-115927 and
  CVE-2026-116578, published after the 2026-10-27 sweep below and newly
  failing `pip-audit` on every branch. By then nothing but this floor
  required tornado (see its removal above); nothing constrains it upward,
  and 6.6 requires Python ≥3.11, which this project already does.
  `pip-audit` reports no known vulnerabilities again.
- Python half of the `Security Scan` failure: `pip-audit` reported 29
  advisories across 6 packages on 2026-10-27, and 0 after this change.
  Measured with the same `uv run pip-audit --skip-editable` the job runs.
  All six are transitive or dev-only; every floor below is a minimum, as
  elsewhere in this file, and `uv.lock` carries the versions named.
- `litellm>=1.103.1` (lock 1.103.10) — GHSA-g5ff-637f-6q2m, an authenticated
  proxy user reading any file the process can through an unblocked
  `vertex_ai_credentials` alias (1.95.0), and CVE-2026-114612, an
  `internal_user` forging a `proxy_admin` session token because one key
  sealed both secrets and sessions (1.103.1). Both are proxy-only; RLM
  Studio uses litellm as a library. The earlier note that the lock held
  litellm back from the 1.98+ line to keep `boto3` out no longer stands:
  every release without the Bedrock transport is vulnerable, so the lock
  now carries `boto3`, `botocore` and `pydantic-settings` as litellm
  dependencies. 1.103 is the newest line compatible with `filelock` 4.
  Verified: `litellm.cost_per_token` still returns the per-direction pair
  the adapter sums, and the server imports. A live Direct and RLM turn
  against a real provider was not possible from this environment (no
  provider key); it is the one check left before merge.
- `filelock>=4.2.1` (lock 4.2.4) — CVE-2026-112940, the SQLite-backed
  `ReadWriteLock` reopening its database through a `/proc/self/fd` path
  that SQLite resolves by name and follows symlinks, and CVE-2026-112913 /
  CVE-2026-112907, Windows journal side files and oplocks letting another
  local account hijack a lock. Transitive via huggingface-hub (tokenizers)
  and virtualenv.
- `certifi>=2026.10.19` (lock 2026.10.23) — PYSEC-2026-4320 /
  GHSA-6q48-6c7w-9gw2: the bundle still trusted `emSign ECC Root CA - G3`,
  eight of whose intermediates had compromised, revoked keys. This is the
  CA store every provider call verifies against, through requests and
  httpx.
- `msgpack>=1.2.3` (lock 1.2.4) — CVE-2026-114613, the C extension leaking
  the decoded map value each time `strict_map_key` rejects a key, so
  repeated malformed input grows the process without bound. Transitive via
  litellm.
- `pypdf>=6.21.2` (lock 6.21.3) — twelve advisories, all crafted-PDF
  denial of service: infinite loops on a file truncated inside the xref
  table and on outline-tree walks (CVE-2026-113794, -113792, -113793),
  memory blow-up through filter chains, large containers, long content
  streams and form fields (CVE-2026-113795, -113790, -113791, -113789),
  long runtimes on repeated missing objects, bad xref limits and malformed
  xref streams (CVE-2026-115572, -115580, -115585), and CVE-2026-113786,
  a `/DCTDecode` claim routing bytes to arbitrary Pillow image parsers.
  `[docs]` extra; PDF text extraction is the only use.
- `virtualenv>=21.14.9` (lock 21.15.1) — eleven advisories: an environment
  path or prompt that runs as shell code on activation under bash, zsh,
  fish and xonsh (CVE-2026-113776, -113732, -113726, -113725, -113723,
  -113718), the interpreter path reaching generated console launchers
  unquoted (CVE-2026-113722), seed wheels reused after a failed digest
  check or taken from the index unverified (CVE-2026-113714, -113717),
  `pyvenv.cfg` key injection through line breaks in the destination
  (CVE-2026-113715) and app-data copies that ignore the umask
  (CVE-2026-113720). `[dev]` extra, transitive via pre-commit; nothing
  user-facing.
- `next` 16.3.8 → 16.4.3 (frontend) — three advisories against the 16.0.0–16.4.0
  range, two of them unauthenticated RCE: image optimization with SVG input
  (GHSA-2464-fhr4-w9xw) and `use cache` functions returning typed arrays
  (GHSA-673q-mjm6-r5xr), plus a Server Actions denial of service in the App
  Router (GHSA-p3m5-59mp-jv5r). The fix is outside the previously declared
  range, so `npm audit fix` could not take it. This clears the **npm half** of
  the `Security Scan` failure on master: that job has been red since
  2026-10-23 on both of its audits, `pip-audit` failing alongside this
  critical npm advisory — 14 advisories across 3 packages in that run, and
  29 across 6 (certifi, filelock, litellm, msgpack, pypdf, virtualenv) when
  measured on 2026-10-27 — the Python half is cleared by the entry above.
  `npm audit --omit=dev` now reports zero.
  Verified past the audit: all 348 vitest cases pass, `build:bundle`
  emits the same 14 routes, and the bundled UI serves every route and its
  hashed chunks under `/studio`. 16.4 enables strict route matching and
  Turbopack export-name mangling by default; neither changed the route table
  or broke the export, and the repository uses no `unstable_` Next APIs.
- `sharp` 0.35.4 → 0.35.5 and `source-map-js` 1.2.1 → 1.2.2 (frontend) —
  CVE-2026-96889 in sharp's librsvg dependency, and an event-loop denial of
  service through indexed source-map section offsets (GHSA-68fv-2mgg-jv7q).
  Both transitive, both fixed inside their declared ranges.
- `postcss-selector-parser` is pinned to `^7.1.6` through `overrides`
  (frontend) — GHSA-rj75-hqrm-r3gf, quadratic complexity in flat selector
  parsing. `@tailwindcss/typography` still depends on 6.0.10 in its latest
  release, so npm's only offered fix was downgrading the plugin three years;
  the override takes the patched parser instead. Verified by build: the
  plugin still emits its `prose` rules.
- `multidict>=6.9.1` — CVE-2026-104874, a reference leak in the items-view
  union and subtraction operators that lets a remote client grow
  unreclaimable memory. Transitive via aiohttp and yarl.
- `fsspec>=2026.6.0` — CVE-2026-104851, `ReferenceFileSystem` rendering
  attacker-controlled Kerchunk JSON through un-sandboxed jinja2 templates.
  Transitive via huggingface-hub; RLM Studio never uses the `reference`
  filesystem, so the vulnerable path is unreachable from this project.
- `anyio>=4.14.2` — CVE-2026-63374 (TLSStream IDNA-2003 host-name encoding
  enables certificate spoofing; critical) and CVE-2026-64847 (transitive via
  httpx / anthropic / google-genai).
- `litellm>=1.89.7` — CVE-2026-84377. The floor is a minimum, as everywhere
  else in this file; at the time `uv.lock` held litellm at 1.89.7 rather than
  following the latest release, because 1.98.0 and later import
  `typing.NotRequired` at import time and pull in `boto3` (superseded by the
  1.103.1 floor above). A plain `pip install rlm-studio` resolves the newest
  litellm either way.
- `urllib3>=2.8.0` — CVE-2026-97687 (proxy and target TLS settings were not
  kept separate, so `proxy_ssl_context` could be ignored and the proxy's
  certificate-verification policy overridden), CVE-2026-97688 (infinite loop
  on a chunked Deflate response with trailing bytes) and CVE-2026-97689
  (unbounded buffering of a chunk-size line that never ends; transitive via
  requests).
- **CI:** the `Security Scan` job now runs `npm audit --omit=dev` alongside
  `pip-audit`, so an advisory in a package that ships in the frontend blocks a
  merge the way a Python one already does. Scoped to production dependencies:
  the dev toolchain's advisories are real but unreachable by a user, and
  gating on them would block unrelated work. Verified both ways — the step
  exits 1 on the lockfile that carried the `next/og` advisory below, and 0 on
  the fixed one. It reads the lockfile and installs nothing, and each scan in
  the job now runs even when an earlier one failed, so one run reports every
  advisory a branch has instead of revealing them one push at a time.
- `next` 16.3.5 → 16.3.8 (frontend) — GHSA-vcvr-r3jv-pc5j, remote code
  execution in `next/og`'s `ImageResponse`, critical, affecting
  `>=16.2.0 <16.3.6`. Nothing in `frontend/src` imports `next/og` or
  `ImageResponse`, so there is no reachable path, but the vulnerable code
  shipped in the bundle. The pin is exact, which is why Dependabot could not
  propose the fix itself; `npm audit --omit=dev` is clean after the bump.
- `virtualenv>=21.7.13` — PYSEC-2026-4011 (a downloaded seed wheel was never
  verified), PYSEC-2026-4012 (`pyvenv.cfg` injection via `--prompt`),
  PYSEC-2026-4013 (double-quoting in `activate` / `activate.fish` runs shell
  code from the virtual environment's own path) and PYSEC-2026-4014
  (`activate.bat` command injection via `--prompt`); transitive via
  pre-commit in the `dev` extra.

### Rebrand: RLMKit → RLM Studio

- **BREAKING:** the project is now **RLM Studio**. PyPI distribution
  `rlm-studio` (the `rlmkit` name on PyPI belongs to an unrelated
  project — there is no shim), import package `rlmstudio` (was
  `rlmkit`), console script `rlm-studio` (was `rlmkit`; subcommands
  `studio` / `version` unchanged), GitHub repository
  `gosha70/rlm-studio`.
  **Migration:** replace `import rlmkit` → `import rlmstudio`,
  `rlmkit studio` → `rlm-studio studio`, and install with
  `pip install "rlm-studio[all]"` (or `[studio]` for the API + UI only).
- **BREAKING (one-release compatibility):** environment variables use
  the `RLM_STUDIO_*` prefix; every `RLMKIT_*` name is still honoured with
  a one-time deprecation warning. State lives in `~/.rlm-studio/`
  (override `RLM_STUDIO_DIR`); on the first *server boot* after upgrading,
  an existing `~/.rlmkit/` is copied — never moved or deleted — to
  `~/.rlm-studio/`. The copy runs only from the FastAPI startup path
  (`rlm-studio studio`, `python -m rlmstudio.server`, uvicorn, Docker),
  never on import, in tests, or on `rlm-studio version`.
  Also: `./rlm_studio_config.{yaml,json}` searched before the legacy
  `./rlmkit_config.*`; OS-keyring service `rlm-studio` with read-fallback
  to `rlmkit` (keys are re-saved under the new name); Docker Compose
  volume `rlm-studio-data` (one-off copy recipe from `rlmkit-data` in the
  compose header); frontend `localStorage` keys `rlm_studio_*` migrated
  from `rlmkit_*` on first load; `NEXT_PUBLIC_RLM_STUDIO_PERF_UI` with
  the legacy `NEXT_PUBLIC_RLMKIT_PERF_UI` honoured; telemetry JSONL export
  extras keys renamed `rlmkit_*` → `rlm_studio_*`; default sandbox image
  `rlm-studio-sandbox`.
- **BREAKING:** the legacy Streamlit prototype (`ui` extra) is removed
  in favour of the Next.js Studio UI. `pip install "rlm-studio[all]"` no
  longer installs the dev toolchain. Extras are now `studio` (API + UI;
  `server` kept as an alias for one release), `providers` (direct
  provider SDKs — currently `anthropic`; `openai` is satisfied through
  the base `litellm` dependency, and the Ollama client uses `requests`,
  which is now an explicit base dependency), `eval`, `interop`
  (placeholder), `dev`; `all = studio + providers + eval + interop`.
- Product identity is centralised in `rlmstudio.branding` (Python) and
  `frontend/src/lib/branding.ts` (TypeScript).
- Docs: `docs/RLMKit_Design_Document.md` → `docs/RLM_Studio_Design_Document.md`
  (Learn slug `rlm-studio-design-document`), logo
  `docs/RLM_Studio_Logo.png`; README repositioned around the workbench
  ("does RLM beat Direct/RAG on your data, with your model?") with paper
  and official-repo attribution; `docs/OPERATIONS.md` §2.1a documents the
  upgrade path.
- **BREAKING:** minimum Python is now **3.11** (was 3.10). `litellm >= 1.98.0`
  — the adapter every LLM call goes through — imports `typing.NotRequired`
  at import time, which is 3.11+, while still advertising `requires_python
  >=3.10`; 1.99.0rc1 carries the same import, so it will not self-heal.
  Pinning 3.10 users below litellm 1.98 would freeze them under future
  litellm security fixes, and Python 3.10 reaches end-of-life in October
  2026. CI, classifiers and docs now target 3.11 / 3.12 / 3.13.
- Release plumbing: `release.yml` requires the tag and the `pyproject.toml`
  version to match exactly (normalising `v1.0.0-rc.1` → `1.0.0rc1`) and
  re-checks the built wheel's version, so a release-candidate run cannot
  upload — and permanently burn — the final release version on an index.
  `pyproject.toml` carries `1.0.0rc1` until the release PR sets `1.0.0`.
- Housekeeping: `debug_parsing.py` removed; `cryptography>=50.0.0`,
  `aiohttp>=3.14.3`, `pypdf>=6.15.0`, `gitpython>=3.1.58` floors
  (pip-audit clean); coverage omit list emptied.

### Prefill / decode telemetry

#### Approved deviations from spec v1.7

The `doc_internal/specs/prefill-decode-telemetry.md` spec is
gitignored, so approved deviations live here to travel with the PR:

- **AC-8**: spec wording asks for a wall-clock assertion ("first
  websocket `token` arrives within `prior_baseline_ttft_ms + 50` ms").
  Implemented as an order-based regression guard instead —
  `tests/test_websocket_streaming.py::test_first_post_connect_event_is_token_not_aggregate`
  asserts the first post-`connected` event is a `token`, not an
  aggregate. Catches the same class of bug (buffering regression
  that holds chunks until end-of-stream) without CI timing flake.
- **Three hot-path call sites → two**: spec §Prerequisite refactor
  names three `complete_stream_async` consumers. `git grep` finds
  only two (`run_rlm.py:1019`, `run_direct.py:198`). Both migrated.
- **Per-adapter test layout**: spec mentions
  `tests/infrastructure/llm/test_*_adapter.py`; this repo has a flat
  `tests/` layout. New tests added there rather than inventing a
  new directory.
- **Legacy adapters' `ttft_ms`**: `openai`/`anthropic`/`ollama`
  wrappers have no streaming backend, so `ttft_ms` is `None` on
  their terminal `StreamChunk.response`. `StreamChunk.response`
  itself is always non-None for successful calls.
- **`_rank` perf-aggregate computation**: the use-case-layer ranker
  computes aggregates from the raw-DTO trace keys directly rather
  than materializing via `server/routes/_helpers.py`, to respect
  the Clean-Architecture dependency rule
  (`application/` must not import from `server/`).
- **`RLMKIT_STREAMED_COMPLETE` scope**: the flag gates
  `complete()` / `complete_async()` only — `complete_stream_async`'s
  Protocol signature change is unconditional (Protocols cannot
  branch on env).
- **`judge_score` backend passthrough**: pre-existing drift —
  frontend `MatrixRankingMetric` included `judge_score` but backend
  rejected it. Widened the backend Literal and added a
  no-op passthrough branch in `_rank` (frontend re-ranks
  client-side) so the request doesn't 422.

- **Phase 6 — DGX Spark cookbook §4b (spec v1.7).** One paragraph added
  to `docs/hosts/dgx-spark.md` calling out that vLLM's
  `--enable-prefix-caching` flag is the single biggest knob for
  RLM-on-Spark wall-time. AC: 10.
- **Phase 5 — Compare perf fields, ranking widen, frontend tab, feature flag (spec v1.7).**
  `CompareMatrixSlotResponse` gains six per-slot perf aggregates
  (`total_prompt_tokens`, `total_completion_tokens`,
  `total_cached_tokens`, `total_decode_ms`, `median_ttft_ms`,
  `cache_hit_rate`), populated from each slot's trace at write time
  so frontend ranking doesn't need a second fetch. All three
  request payload classes (`CompareMatrixRequest`,
  `CompareMatrixRequestV2`, `CompareMatrixUnifiedRequest`) widen
  the `ranking_metric` Literal to include `"ttft"`,
  `"decode_tokens_per_sec"`, `"cache_hit_rate"`; the backend ranker
  in `RunMatrixComparisonUseCase._rank` handles the three new
  metrics (computed directly from the raw-DTO trace keys to respect
  the dependency rule). Frontend `MatrixRankingMetric` union and
  `CompareMatrixSlotResponse` interface mirror the additions; the
  Compare page's client-side ranker switch grows three new branches
  that read the new per-slot fields and sort null-telemetry slots
  last. A Traces "Performance" tab appears when
  `NEXT_PUBLIC_RLMKIT_PERF_UI=1`, rendering a per-step table of
  prompt/completion/cached tokens, TTFT, decode, and duration.
  ACs: 6, 16, 17, 18.
- **Phase 4 — classifier PREFILL_TIMEOUT + write-time persistence + route helpers (spec v1.7).**
  `OutcomeCategory` gains `PREFILL_TIMEOUT`;
  `classify_execution_outcome` accepts an optional `trace:
  ExecutionTrace | None` kwarg and promotes a timeout failure to
  PREFILL_TIMEOUT when ≥2 steps satisfy `ttft_ms / (duration_ms) >
  0.7` — two or more prefill-heavy steps is the signature of
  prefix-cache failure vs. a single cold-start. `TelemetryStore.
  record_run` gains an `outcome_category: str | None` kwarg; the
  store stays a dumb sink that writes verbatim. New route helper
  module `server/routes/_helpers.py` exposes
  `_translate_raw_trace_entry` (raw-DTO → `TraceStep`) and
  `_materialize_trace` (tolerant wrapper); both chat and
  compare_matrix materialize the trace, classify, and pass the
  persisted category through `record_run`. `_RunPoint` in
  `metrics.py` gains `outcome_category`; the dashboard's failure
  aggregator now prefers the persisted value and only re-derives
  for legacy `NULL` rows — legacy TIMEOUT rows are never
  retroactively promoted. New troubleshoot entry
  `prefill-timeout-enable-caching` surfaces on the Learn tab.
  Judge (`server/judge.py`) is unchanged per AC-28. ACs: 7, 13b,
  14, 15, 21, 24, 25, 26, 27, 28.
- **Phase 3 — use-case trace writers + REST/replay shape + CI guard (spec v1.7).**
  Every `TRACE_KEY_ROLE: "assistant"` dict in `application/use_cases/`
  now populates the four new telemetry keys (`ttft_ms`, `decode_ms`,
  `cached_tokens`, `cache_write_tokens`) from the returning
  `LLMResponseDTO`. Eleven assistant-role sites covered across
  `run_rlm.py` (8), `run_direct.py` (2 — sync + async branches), and
  the Phase-2 `run_rag.py` site. The server-side `TraceStep` Pydantic
  model, the `/api/traces/{id}` response builder, and the Learn-tab
  replay converter (`trace_to_replay.py`) mirror the six new fields;
  frontend `TraceStep` and `LearnReplayStepMetrics` interfaces get
  matching optional fields. A new CI guard test
  (`tests/test_trace_writers.py`) greps the use-case tree for every
  assistant dict and fails if any is missing the four keys — blocks
  future PRs that add a new assistant-role writer without attending
  to telemetry. ACs: 9, 29.
- **Phase 2 — data model + cache extraction + store migration + RAG two-step trace (spec v1.7).**
  `TraceStep` gains six fields (`prompt_tokens`, `completion_tokens`,
  `ttft_ms`, `decode_ms`, `cached_tokens`, `cache_write_tokens`) plus a
  `TraceStep.from_dict` classmethod (AC-23). `ExecutionTrace` gains four
  derived properties (`total_prompt_tokens`, `total_completion_tokens`,
  `cache_hit_rate` capped at 1.0, `median_ttft_ms`) — AC-4.
  `LiteLLMAdapter._extract_cache_tokens` handles Anthropic
  (`cache_read_input_tokens` + `cache_creation_input_tokens`) and OpenAI
  (`prompt_tokens_details.cached_tokens`) schemas; returns `(0, 0)` for
  unknown providers — AC-3. Cache counts are now populated on every
  streamed LiteLLM response. Telemetry store gains a migration harness
  keyed on `PRAGMA user_version`: `_SCHEMA_SQL` stays frozen at the v1
  baseline; `_MIGRATIONS` is the single source of truth for post-v1
  schema changes. The v2 block adds the six step columns +
  `runs.outcome_category` (the column is added now; writers wire up in
  Phase 4) — AC-5, AC-20, AC-22. `run_rag.py` now emits a two-entry
  trace: step 0 is `rag_retrieval` (retrieval-side metrics unchanged),
  step 1 is `assistant` with the four new telemetry keys populated from
  the LLM response DTO — AC-13a. Route-layer materialization (AC-13b)
  arrives in Phase 4.
- **Phase 1 — streaming-under-the-hood (spec v1.7).** `LLMPort.
  complete_stream_async` now yields `StreamChunk` events; the terminal
  chunk carries a populated `LLMResponseDTO` with four new fields
  (`ttft_ms`, `decode_ms`, `cached_tokens`, `cache_write_tokens`).
  `LiteLLMAdapter.complete()` and `.complete_async()` stream under
  the hood by default so TTFT and decode_ms are measured on every
  call. The legacy `openai` / `anthropic` / `ollama` / `mock`
  adapters migrate to the new `StreamChunk` signature; `ttft_ms` is
  `None` on the three wrappers because their underlying clients have
  no streaming backend. The two in-repo consumers (`run_rlm.py`,
  `run_direct.py`) read `chunk.response` on the final chunk and drop
  the previous approximate-token synthesis. Panic lever:
  `RLMKIT_STREAMED_COMPLETE=0` restores the pre-Phase-1
  non-streaming behavior for the two sync paths (`complete`,
  `complete_async`); the `complete_stream_async` signature change
  is unconditional because Protocol signatures cannot branch on
  env. Cache-token extraction, TraceStep changes, and store
  migration land in Phase 2.

Learn tab V2 — a self-contained surface that teaches the RLM loop
through a scrubbable, step-by-step replay. Shipped in three slices
(V1 → V2a → V2b) across PRs #20, #23, and #24.

### Added
- **Learn tab (V1, PR #20)**: new `/learn` surface with Concepts,
  Cookbook, and Troubleshooting sub-pages. Mode chooser, diagnostics
  strip, and markdown-backed guides for `rlm-concepts`, `rlm-prompt-tuning`,
  `rlm-studio-guide`, and `lessons-from-ai-copilots`.
- **Replay walkthrough widget (V2a, PR #23)**: 6-node SVG diagram,
  play / pause / step / reset controls at 1× / 1.5× / 2× speeds,
  three-pane layout (controls / diagram / step list + detail). Mounts
  on the Concepts page with a bundled demo replay. Advanced details
  tray is folded into the right pane and resets to collapsed on
  step change.
- **Trace-backed replay (V2b, PR #24)**: deep-link from any execution
  to its own walkthrough.
  - `GET /api/replays/{execution_id}` — pure-service converter
    (`src/rlmkit/application/services/trace_to_replay.py`) that turns
    a canonical `TraceResponse` into a `LearnReplay`. Returns a bare
    `LearnReplay` (no wrapper); 404 with the standard error envelope
    when the id is unknown. Omits null optional fields on the wire to
    match bundled replay JSON.
  - `/learn/replay/[executionId]` — SWR-based page that mirrors
    Concepts' loading / error / ready pattern; reuses the shared
    `ReplayWalkthrough` widget exactly (no second renderer).
    Surfaces a truncation banner when `metadata.truncated` fires.
  - Traces row CTA — small outline "Replay in Learn" button per row
    navigates to the new page; keyboard-safe (Enter/Space on the
    button no longer bubbles into the row's open-trace handler).
  - Shared canonical trace loader — fixes the live-execution path
    so both `/api/traces/{id}` and `/api/replays/{id}` see the same
    `inspect | subcall | final | error` action-type enum.
  - Contract refinement: code-less `inspect` steps (the RLM
    controller's "Runtime fingerprint" preamble) are dropped from
    trace-sourced replays rather than rendered as empty code cards.

### Tests
- +5 converter unit tests for the code-less-inspect refinement
  (real-trace fixture + whitespace-only / null / post-skip-subcall
  edges).
- +5 e2e tests for the replay route (unknown id → 404, telemetry
  round-trip, in-memory canonicalization regression guard, failed
  run with `metadata.failed` + folded error, null-omission wire
  shape, bare `LearnReplay` response).
- +34 unit tests for the `trace_to_replay` service across bookends,
  kind inference, metadata, failure handling, truncation, step
  bounds, ids/titles, and final-step folding.
- +8 frontend tests (5 for the page, 3 for the Traces CTA) covering
  loading / error / ready / truncated states and the keyboard /
  mouse stopPropagation contract.

### Fixed
- Failed-run replays now preserve the trace-side failing output in
  `answer.details.output` instead of duplicating the run-level
  error string from `summary`.
- Truncation banner copy now matches the metadata it cites
  ("The full replay would have had N steps" — `originalStepCount`
  is the pre-truncation replay length, not the raw trace step count).

---

Evaluation & Ops — a cluster of features landed in the same window
that together close the "is my RLMKit deployment healthy, and are
my results any good?" feedback loop. Grouped separately from the
Learn tab work because it ships independently.

### Added (Evaluation & Ops)
- **LLM Tuner / Compare matrix** — new `/compare` page backed by
  `POST /api/chat/compare-matrix`. Runs the same query across a
  Provider × Mode grid in parallel, ranks cells by cost, tokens,
  latency, `answer_per_cost`, or `judge_score`. Ephemeral Chat
  Providers are built on the fly from the picked combinations and
  don't persist to Settings. Synchronous endpoint — the UI renders
  once every cell has completed or errored.
- **LLM-as-judge rubric v2.0** — pointwise scoring across five
  dimensions (relevance, correctness, completeness, coherence,
  conciseness, each 1–5) plus a pairwise variant with an explicit
  `a`/`b`/`tie` winner. `overall_score` is the mean of dimensions,
  rounded to 2 decimals, clamped to [1.0, 5.0]. Rubric prompts live
  in `src/rlmkit/prompts/judge_pointwise.yaml` and
  `judge_pairwise.yaml`. Judge provider is configured app-wide via
  `judge_chat_provider_id`. Non-usable outcomes auto-score without
  calling the judge: 1.0 for `budget_exhausted` with ≥50 chars of
  answer, 0.0 for all other failures — keeps `judge_score` sortable
  across a mix of successes and failures without wasting judge
  tokens.
- **Outcome classifier + failure metrics** — every execution is
  classified into one of `success`, `timeout`, `budget_exhausted`,
  `context_overflow`, `general_error`. Non-success outcomes are
  excluded from cost / latency / token aggregations across the
  Dashboard. New endpoint `GET /api/metrics/failures/{session_id}`
  returns failure rate plus breakdowns by category, provider, and
  mode. Dashboard gains a failure chart.
- **Scheduled connection testing** — new global setting
  `connection_test_interval_minutes` (0–1440, 0 disables). A
  background daemon re-tests up to 5 providers in parallel with a
  10-second per-test timeout. A provider flips to `offline` only
  after 2 consecutive failures (flap avoidance); a single manual
  `Test Connection` success flips it back to connected immediately.
  Per-provider audit fields: `last_tested_at`, `last_tested_by`
  (`manual` | `background`), `consecutive_failures`. Settings UI
  surfaces all three.
- **Conversation memory toggle** — `conversation_memory_enabled`
  flag on `ChatProviderConfig`. RLM / RAG / Auto modes bind prior
  turns as a Python variable `history` inside the sandbox REPL
  (byte-capped, model reads on demand — zero token cost when
  unused). Direct / Compare modes deliver history as an in-prompt
  "Previous conversation:" prefix, token-budgeted (default 30% of
  context window). Flip the toggle off for stateless benchmarking.
- **Trace bulk delete** — Gmail-style selection on the Traces page,
  plus single-row delete with confirm dialog. Backend endpoints:
  `DELETE /api/executions/{id}` for single and
  `DELETE /api/executions` to clear a session.
- **LLM-provider UX polish** — Test Connection in the edit form
  (not just the list row), provider logo in the sidebar, fix for
  the model-dropdown not refreshing after a Test Connection that
  invalidated the previous model list.

### Fixed (Evaluation & Ops)
- Stall breaker now accepts plain-text answers once all uploaded
  files have been inspected, even if the model hasn't emitted an
  explicit final-answer JSON action.
- JSON action parser tolerates trailing braces, prose after the
  JSON block, and `<think>…</think>` wrappers — matches how
  reasoning-tuned models actually emit tool calls.
- PDFs ≥ 50 MB no longer fail with a truncation error during
  upload; the size cap was lifted and chunking handles large files
  incrementally.
- Anthropic requests guard against `temperature` + `top_p` being
  sent together (the Anthropic API rejects this combination with
  an empty response). When a profile sets a custom temperature,
  `top_p` is cleared automatically.
- Timeout warnings surface in the UI before the wall-clock cap
  fires, so users see a warning banner rather than silent
  truncation.

## [1.0.0] - 2026-03-28

Cycle 3 (Quality, DevOps & Release) + Cool-down 3.

### Changed
- **BREAKING:** `ExecutionConfig.default_safe_mode` now defaults to `True` — sandbox restrictions (blocked modules, restricted builtins via RestrictedPython) are active by default. Pass `safe_mode=False` explicitly to opt into unrestricted execution.
- **BREAKING:** `RecursiveController.max_depth` now defaults to `1` (aligned with the RLM paper's evaluated regime). Deeper recursion remains fully supported — pass `max_depth=N` explicitly. Previous default was `5`.

### Added
- CI pipeline: Codecov coverage upload, pip-audit vulnerability scan, Docker sandbox build + smoke-test job
- Coverage gate raised to 80%; omit list scoped to Streamlit-bound files only — pure-Python `ui/data/` and `ui/services/` remain measured
- Pre-commit mypy hook (`uv run mypy src/rlmkit/ --ignore-missing-imports`); ruff scope expanded to all of `src/rlmkit/`
- `execute_async()` on all three sandbox adapters (`LocalSandboxAdapter`, `RestrictedSandboxAdapter`, `DockerSandboxAdapter`) — satisfies `SandboxPort` protocol
- `complete_async()` and `complete_stream_async()` on all legacy LLM adapters (`MockLLMAdapter`, `OpenAIAdapter`, `AnthropicAdapter`, `OllamaAdapter`) — satisfies `LLMPort` protocol; streaming wrappers delegate to `complete_async` via `asyncio.to_thread` to remain non-blocking
- Async API variants: `interact_async()`, `complete_async()` with `api_base` and `timeout` parameters
- Storybook 10 with 27 component stories across 7 components
- Frontend test suite: 175 passing + 21 skipped tests (vitest, Node ≥ 22)
- D1: Unified `interact()` / `interact_async()` API consolidation
- D2: Dashboard charts polished (chart types, color palette, tooltips)
- D3: Frontend cleanup — dead chat components removed, dead API functions removed, error toasts added (`sonner`), Dashboard→Traces deep-link, Traces "Load more" pagination

### Fixed
- Security (CodeQL `py/clear-text-storage-sensitive-data`): replaced bespoke `_update_env_file()` with `SecretStore` dispatch — OS keyring when available, JSON file (`~/.rlmkit/api_keys.json`, chmod 600) as fallback; startup `_reload_stored_api_keys()` restores persisted keys with correct precedence (real env > SecretStore > legacy `.env`)
- `_create_llm_adapter()` return type narrowed from `object` to `LLMPort`; branch-local variable names fixed to prevent mypy incompatible-assignment errors
- `ExecutionSlot.mode` cast to `Literal["rlm","direct","rag"]` in configuration panel
- Anthropic default model updated to `claude-sonnet-4-6` across `api.py` and `RLMKitClient`
- Local providers (`ollama`, `lmstudio`) now require an explicit `model=` argument; no silent default (avoids "model not found" errors on deployments with different models pulled)
- ESLint `globalIgnores` includes `storybook-static/`

### Known Limitations
- **No timeout enforcement in non-main threads (e.g., Streamlit):** When the REPL environment runs outside the main thread, signal-based timeouts are unavailable and process-based timeouts would break variable persistence. Code execution proceeds without a timeout guard in these contexts. A warning is now logged when this path is taken. Out-of-process sandbox execution is planned for v1.1.0.

## [0.2.0-alpha.3] - 2026-02-11

### Added
- WCAG 2.1 AA accessibility: 32 issues fixed across 20 files (ARIA labels, keyboard navigation, focus management, color contrast, reduced motion support)
- End-to-end WebSocket streaming with `ExecutionEventEmitter` protocol
- Token-by-token response streaming in chat UI
- Live step progress during RLM execution
- `execute_async()` on all use cases with event emitter support

## [0.2.0-alpha.2] - 2026-02-10

### Added
- Next.js 16 frontend with 4 pages: Chat, Dashboard, Traces, Settings
- 38 custom React components built on shadcn/ui and Radix UI
- Dark/light theme with system preference detection via next-themes
- SWR-based data fetching with real-time dashboard refresh
- WebSocket reconnection with exponential backoff

### Fixed
- 8 of 9 server code review findings resolved (error format, validation, race conditions)

## [0.2.0-alpha.1] - 2026-02-10

### Added
- FastAPI backend with 12 REST + 1 WebSocket endpoint
- 30+ Pydantic v2 request/response models
- AppState singleton with dependency injection
- Docker Sandbox Adapter implementing `SandboxPort`
- Async port methods: `complete_async()`, `complete_stream_async()`, `execute_async()`
- Two-model switching in `RunRLMUseCase` (root + recursive model)

## [0.1.0] - 2026-02-09

Initial release after Cycle 1: Foundation & Core Alignment.

### Added
- Clean Architecture: domain, application, infrastructure, and public API layers
- `interact()` and `complete()` as main programmatic entry points
- Three execution modes: Direct, RAG, RLM with Auto selection
- LiteLLM integration for 100+ LLM providers through a single adapter
- Two-model cost optimization (root model + recursive model)
- Deep recursion support with configurable `max_depth`
- RestrictedPython sandbox for safe code execution
- Budget controls: token limits, cost caps, step limits, timeouts
- Execution tracing with per-step metrics
- `RLMKitClient` public client with backward compatibility
- 814+ test functions across unit, integration, and E2E suites
- CI/CD pipeline with GitHub Actions (lint, typecheck, test, security)
- Pre-commit hooks (ruff, trailing whitespace, YAML/JSON validation)
