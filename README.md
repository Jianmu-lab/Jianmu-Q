# Jianmu-Q

Jianmu-Q is a multi-agent workflow that turns natural-language descriptions of
quantum field theories into executable quantum simulations. Starting from a
model, parameters, external states and an observable, it constructs a lattice
theory, maps it to qubits, designs state preparation and measurement circuits,
generates Qiskit programs, and compares noiseless results with independent
SciPy and Julia/ITensor references. IBM Quantum validation is optional.

![Jianmu-Q workflow overview](jianmu_q_fig1.png)

## Repository layout

```text
workflow/                  Reusable agents, controller and numerical runtimes
  A2_library/              Local discretization literature inputs
  A4_library/              Local circuit-design literature inputs
benchmarks/                Main benchmark snapshots and token-usage supplements
  njl/                     1+1D NJL matrix-element subtraction
  schwinger/               1+1D Schwinger transition matrix element
  z2/                      2+1D Z2 gauge-theory energy gap
  token_usage/             Three supplementary GPT-6 Sol resource-usage runs
tests/                     Offline regression tests
local_data/                Local experience database, generated on demand
assets/                    Project overview image
```

Manuscript sources, paper-figure scripts, legacy agent variants, local databases
and historical runs outside the documented archives are excluded. Workflow-generated analysis figures and
academic reports remain supported by the runtime. New runs are written to
`workflow/runs/`; published benchmark snapshots live separately.

## Installation

Use Python 3.12:

```bash
git clone https://github.com/Jianmu-lab/Jianmu-Q.git
cd Jianmu-Q
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r workflow/requirements.txt
```

The ITensor reference stage also requires Julia:

```bash
julia -e 'using Pkg; Pkg.add(["ITensors", "ITensorMPS", "JSON3"])'
```

Pandoc is required for final-report conversion; XeLaTeX or pdfLaTeX enables PDF
output. These tools are unnecessary for inspecting saved benchmark JSON files.

Set `OPENAI_API_KEY` in your environment. In Bash or Zsh, hidden input can be
read with:

```bash
read -s OPENAI_API_KEY
export OPENAI_API_KEY
```

The English UI includes an **LLM provider** selector. OpenAI presets include
`gpt-6-sol` (the default for new UI inputs), `gpt-6-astra`, `gpt-6-luna`, and the
existing GPT-5.6 choices. Gemini presets include `gemini-3.8-flash` and
`gemini-3.1-pro-preview`. Both providers accept custom API model IDs; Gemini IDs
must start with `gemini-`. Saved configurations keep their selected model.
Availability depends on your API account.

For Gemini, set its own key before launching the UI:

```bash
read -s GEMINI_API_KEY
export GEMINI_API_KEY
```

All agent stages use the provider selected by the `llm` model ID. Gemini runs
use Google's OpenAI-compatible endpoint and `GEMINI_API_KEY`; OpenAI runs use
`OPENAI_API_KEY`. Optional `GEMINI_BASE_URL` and `OPENAI_BASE_URL` overrides are
provider-specific. API keys are never saved in workflow JSON. The UI checks the
selected provider's credentials, including when continuing a clarification run.

See the [official GPT-6 model documentation](https://developers.openai.com/api/docs/models/gpt-6-sol)
and [Google's compatibility documentation](https://ai.google.dev/gemini-api/docs/openai).
The historical examples retain their original model identifiers. Agent calls
consume API resources; offline validation does not.

For literature-backed generation, place readable reference `.tex` or `.txt`
files in `workflow/A2_library/` and `workflow/A4_library/`. Their README files
list the original source identifiers. Full third-party papers are not bundled.
Empty libraries are accepted, but agents must label independently derived
designs as proposals and must not invent source attribution.

## Run a new workflow

```bash
cd workflow
python -m streamlit run pipeline_ui.py
```

The UI collects scientific inputs, displays stage status, accepts physical
clarifications and supports explicit approval of reusable generated programs.

The same controller can run from the command line:

```bash
python pipeline_runtime.py run --config ../benchmarks/schwinger/config.json
```

Each benchmark includes a `config.json` for a **new generation run**, with
hardware validation disabled. The original input and execution settings are
preserved in `inputs/run_spec.json`. New LLM-generated designs and numerical
results can differ from the historical snapshots.

For a shorter run through adapter generation:

```bash
python pipeline_runtime.py run \
  --config ../benchmarks/schwinger/config.json --through agent5_observable
```

Core inputs are `model`, `parameters`, `observable`, `llm`, and either `bra`/`ket`
or a named `states` collection. A sector eigenstate specifies its quantum
numbers and zero-based `level_index`. Multiple matrix elements are combined
using the explicit coefficients in `observable.matrix_elements`. Operator
positions, ordering, transporters and sampling grids are preserved throughout
the workflow.

## Workflow and outputs

| Component | Responsibility |
|---|---|
| Agent1 | Continuous theory, physical conventions and target definitions |
| Agent2 | Discretization, boundaries, gauge treatment and parameter contract |
| Agent3 | Exact qubit/Pauli mapping and physical-sector construction |
| Agent4.1 / Agent4.2 | State-preparation / observable-measurement design |
| Agent5 | Thin model-specific Qiskit adapters |
| VQE / measurement runtimes | Deterministic optimization, noiseless scans and circuit export |
| Agent6 / Agent7 | Independent SciPy / Julia-ITensor reference programs |
| Cross-check runtime | Deterministic numerical comparisons and acceptance checks |
| Agent8 | Scientific review of the recorded cross-check results |
| Hardware runtime | Optional backend planning, transpilation, resource evidence, submission, retrieval and configured error mitigation |
| Agent9 | Reviews hardware feasibility and decides whether and which circuit/backend pairs to submit; does not submit jobs itself |
| Agent10 | Evidence-based academic report |

Every new run has a `pipeline_manifest.json`, scientific `contracts/`, generated
`adapters/`, numerical `runtime/`, classical `references/`, `analysis/`,
`circuits/`, human-readable `reports/` and `audit/` records. Contracts are the
machine interfaces; prose reports are audit views.

### Expression-based observable input

The UI derives positioned operators and Wilson-line endpoints from the observable
expression. For example,
`\bar{\psi}(zn) W(zn,0) \gamma^- \psi(0), n^\mu=(1,1)`
requires only values for `z`, such as `-2:2`. The origin is fixed automatically.
For `O(x_1)O(x_2)O(0)`, enter values for `x_1` and `x_2`; a coordinate vector
grid can be written as `[[0,0],[1,1]]`. Different coordinate grids form a Cartesian
product. Operator IDs and `W(target, source)` endpoint references are generated
locally, without an additional model call. The complete expression, including
gamma definitions, remains authoritative for downstream agents.

Wilson lines default to straight continuum segments with an explicitly ordered
nearest-neighbor lattice staircase specified during discretization. This default
is a path choice, not an assertion that all Wilson lines are straight. Use
**Advanced operator and Wilson-line editing** for custom paths, ambiguous
endpoints, integrated operators, or unsupported notation. The UI blocks ambiguous
automatic parsing rather than guessing. **Detected observable structure** shows
the inferred input. New program log messages are in English; historical logs and
user-supplied text are preserved.

### Consolidated review and correction

Scientific reviewers inspect the complete artifact and report issues together,
including exact field paths or entry indices and affected dependent entries.
A shared structural preflight collects independent interface errors across
sections and list entries before the existing scientific validators run. It
never changes Pauli labels, physical definitions or numerical evidence to make
an invalid candidate pass. These checks complement scientific review; they do
not guarantee that an LLM will discover every scientific error.

Agent1/2 partial corrections recursively merge dictionary fields within each
identified entry, preserving omitted fields and nested siblings. Explicit list
values replace that list; immutable user inputs are rebound by the controller.
Ambiguous Agent2 identifiers fail explicitly instead of modifying the first
matching entry. Batch preflight also checks duplicate IDs, recipe order,
component/reconstruction consistency, state-reference coverage and sector rules.

Agent1 review/validation failures feed all known findings and the failed response
into the next review, within its two-review limit. Its validated draft and raw
review responses are cached, so resume replays the same attempts without new API
calls. Agent2/3 corrections address the combined findings. If a correction still
fails validation, all known remaining findings feed the next permitted correction,
within the existing two-correction budget; failed attempts remain in the audit
trail and count across resumptions. Agent4's two design branches now also make
up to two consolidated correction calls when their generated contract is
invalid. Valid designs require no extra call. Agent4 saves correction responses
beside its original raw output as `.repair1.txt` / `.repair2.txt`, with a
`.repair_status.json` record; resume reuses those responses. Agent8/9 retain
their evidence-review roles and do not rewrite measured results or thresholds.

Agent5 uses one repair entry for both state and observable adapters. Syntax,
static-interface and physical build-test failures share a maximum of two repair
calls; a valid first response needs no repair call. Raw generation/repair output
and `.repair_status.json` records live in `audit/Agent5_*_GeneratorRaw_*` files.
Resume reuses those responses, including failed attempts, and reruns validation
and the build test against current source. Reused adapters and transport failures
without a completed model response do not trigger paid repair. Repairs preserve
the approved design and re-inject authoritative contract constants.

Run the offline regression suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

### Classical reference execution and repair

Full runs execute the requested SciPy and Julia/ITensor references before the
measurement scan, so implementation failures are detected earlier. Public stage
IDs and `--through` limits remain unchanged: a short run through `measurement`
does not generate or execute unrequested classical references. Completed VQE,
measurement and reference stages are skipped when resuming.

`reference_runtime.py` wraps both classical programs. On a syntax/API/runtime
error or invalid result JSON, it asks the original reference agent for a targeted
implementation repair, then reruns the same stage with the current parameters.
Each reference has at most two repair calls across resumptions. Generation and
repair responses, original/attempted sources, complete execution logs, dependency
versions and repair status remain in
`audit/reference_execution/scipy/` or `audit/reference_execution/itensor/`.
Interrupted saved responses can be replayed without another paid call. Repair
LLM usage is attributed to Agent6/7; the reference stage's wall time includes
those repair calls as well as program execution.

Repair prompts contain only the lattice contract, parameter contract, observable,
continuum conventions, the program's own source/error and environment details.
They receive no VQE, measurement, hardware, cross-check or other-reference result.
Repairs must preserve physical definitions, numerical methods, ordering and
checks/tolerances. Outputs are validated using the existing reference interface,
finite-number rules and the exact requested sampling grid before publication.
A valid `convergence.passed=false` result stays false and is assessed by the
cross-check; it does not trigger a request to manufacture convergence. Missing
interpreters or required installed packages fail with diagnostics instead of
spending model calls. After the repair budget is exhausted, the run stops with
all earlier completed artifacts preserved.

### Original user input length

Each new run snapshots the submitted scientific fields in
`inputs/original_user_input.json` before controller expansion. The UI, resource
summary and final report show **original user input tokens (local estimate)**
separately from provider-reported LLM usage. Counts use a fixed `tiktoken`
`o200k_base` encoding on compact, key-sorted Unicode JSON, making them comparable
across selected models/providers. The serialized field names, punctuation and
submitted UI selections/defaults are included; literal keystrokes and JSON
indentation are not measured.

Included fields are the model, parameters, external states, observable and supplied
continuum conventions. Model selection, execution/hardware settings, duplicated
parameter groups, system prompts, agent outputs, repeated context and generated
clarification questions are excluded. Clarification **answers** have a separate
`clarification_answer_tokens` count and do not change the original input count.
This is an input-length indicator, not a measure of scientific complexity or API
billing. It is never added to the workflow's actual token-consumption totals.

`audit/original_user_input_metrics.json` records the count, tokenizer/version,
serialization method and content hash. `audit/resource_usage.json` exposes
`original_user_input_tokens` and the detailed `user_input_metrics` object.
Resuming/retrying uses the saved snapshot, so repeated model requests do not
inflate this metric. Historical runs without that snapshot use their saved
RunSpec with an explicit `run_spec_fallback` label; normalized fields may be
longer than the original submission. An unavailable tokenizer produces `N/A`
rather than a guessed count.

### Timing and token accounting

New controller runs automatically record resource consumption without additional
configuration. `audit/resource_events.jsonl` stores individual LLM calls and stage
attempts; `audit/resource_usage.json` stores the cumulative summary, linked by
`resource_usage_path` in the pipeline manifest. Resume, retries, VQE budget
extensions, ansatz redesigns and report regeneration retain earlier measurements.
Completed or reused stages do not incur new LLM usage unless called again.

The final report includes a program-generated resource table for each agent stage
(including Agent10), VQE, measurement, SciPy/ITensor references, cross-check and
optional hardware stages. The table includes stage wall time, LLM request time,
call counts, input/output/total tokens, reasoning tokens and cached input tokens
when returned by the provider. Agent stages include their internal review and
repair calls. Failed calls and failed stage attempts remain in the audit trail.

LLM request time measures network wait plus response generation; it cannot isolate
internal reasoning time. Stage time includes LLM time, so these durations must not
be added together. Hardware stage time can include remote queue waiting. Token
usage is provider-reported rather than estimated: missing usage is marked `N/A`,
with incomplete-usage call counts, and totals sum only reported values. Reasoning
tokens are already included in output tokens; cached tokens are part of input.
Historical runs and reused programs have no retroactively inferred measurements.
SDK-internal automatic retries are included in request time; usage is available
only for responses actually returned by the provider. Offline accounting tests
can be run from the repository root with `python3 -m unittest discover -s tests -v`.

The report takes its resource snapshot after Agent10 finishes generating text,
before LaTeX/PDF conversion; it includes Agent10's LLM tokens and request time.
The completed final-report stage duration (including conversion) is available in
`audit/resource_usage.json` once the controller finishes that stage. Summed stage
times represent recorded execution, excluding human pauses between resumptions.

Use the manifest printed by the controller to inspect or resume a new run:

```bash
python pipeline_runtime.py status --manifest runs/<RUN_ID>/pipeline_manifest.json
python pipeline_runtime.py resume --manifest runs/<RUN_ID>/pipeline_manifest.json --through crosscheck
python pipeline_runtime.py resume --manifest runs/<RUN_ID>/pipeline_manifest.json --through final_report
```

Human-approved program reuse skips repeated derivation and code generation for
the same physical target. It recomputes numerical results with the current
parameters; unsupported sizes or method domains fail explicitly. Approval is
available in the UI or through `pipeline_runtime.py approve-reuse --help`.

Hardware execution requires configured IBM credentials and explicit
`hardware_validation: true`. Planning alone is available through
`pipeline_runtime.py plan-hardware`. Hardware results are compared with the
identical shallow noiseless circuit, separately from convergence toward
classical references. No-evolution observables use the runtime sentinel `N_T=0`.

## Published benchmarks

| Benchmark | Source run | Observable | Hardware evidence |
|---|---|---|---|
| [NJL](benchmarks/njl/) | `20260929T024841Z_b286d0a8` | Five-site, vacuum-subtracted light-cone bilocal | Saved hardware results |
| [Schwinger](benchmarks/schwinger/) | `20260928T035738Z_5c1e78fc` | Five-site, off-diagonal light-cone matrix element | Resource screening; no submitted hardware result |
| [Z2 gauge theory](benchmarks/z2/) | `20260920T073518Z_799c77bd` | Charge-free 4×4-vertex energy gap | Shallow `ibm_kawasaki` demonstration |

These are the runs used by the final manuscript figures. All three original
deterministic cross-check verdicts are **`not_approved`**: the snapshots retain
the measured discrepancies, convergence limitations and hardware uncertainty.
They demonstrate the workflow and its diagnostics rather than universal
numerical acceptance. See [benchmark documentation](benchmarks/README.md).

### Supplementary resource-usage records

The [token-usage archive](benchmarks/token_usage/README.md) contains three separate
`gpt-6-sol` runs used to measure input length, LLM consumption and execution time.
These are supplementary resource measurements, distinct from the main
`gpt-5.6-sol` benchmark runs above. Directories contain `token_usage` in their
names; supplementary final-report filenames contain `TokenUsage`.

| Supplementary task | Source run | Original input tokens | Clarification tokens | LLM calls | Total LLM tokens |
|---|---|---:|---:|---:|---:|
| NJL | `20261025T171529Z_2c7c3494` | 374 | 0 | 21 | 710,144 |
| Schwinger | `20261026T052115Z_7ce571e4` | 316 | 0 | 17 | 504,439 |
| Z2 | `20261027T072159Z_0adb4dce` | 181 | 16 | 16 | 301,899 |

Each supplementary archive includes final reports, scientific inputs and results,
`audit/resource_events.jsonl` for individual recorded calls/attempts,
`audit/resource_usage.json` for stage totals, and original-input token metrics.
Collection summaries are available as
[CSV](benchmarks/token_usage/token_usage_summary.csv) and
[JSON](benchmarks/token_usage/token_usage_summary.json).
Original-input length uses a fixed `o200k_base` tokenizer; the NJL count was
reconstructed from its saved configuration. Cumulative LLM usage is
provider-reported and includes recorded retries. These two token measures are
distinct; original-input length is not added to API token consumption.

### Archive coverage

The main benchmark snapshots include the available hardware records listed in
the table above; not every benchmark has a submitted hardware job. The separate
earlier Schwinger diagnostic discussed in the manuscript's failed-cross-check
appendix is **not archived here**. Neither the main Schwinger snapshot nor its
token-usage supplement should be treated as that diagnostic run. The
resource-usage appendix is supported by the supplementary records linked above.

## Snapshot integrity and prompts

From the repository root, verify snapshot integrity without API calls:

```bash
python benchmarks/verify.py
```

Offline regression tests are included in `tests/` and can be run with
`python -m unittest discover -s tests -v`. Runtime experience data are created in
`local_data/simulation_knowledge.sqlite3`, outside `workflow/`, and are excluded
from Git. The database support module remains part of the execution chain.

Active prompts remain next to their agent implementations. The audit below
records resolved contradictions and historical benchmark differences.

## Runtime files

Agent 4 has two branches with separate responsibilities:

- **Agent4.1** (`agent4_1_state_preparation.py`) designs state preparation.
- **Agent4.2** (`agent4_2_observable.py`) designs observable measurement.

These are separate design steps rather than competing versions. Internal stage
IDs (`agent4_state` and `agent4_observable`) remain stable for manifests and
resume commands. Filenames use underscores so they remain valid Python module
names.

| Files | Use |
|---|---|
| `pipeline_runtime.py` | Main controller and CLI. |
| `pipeline_ui.py` | Optional Streamlit interface. |
| `agent1_formulation.py`, `agent2_Discretization.py`, `agent3_translator.py` | Theory, lattice definition and qubit mapping. |
| `agent4_1_state_preparation.py`, `agent4_2_observable.py` | Circuit-design branches. |
| `agent5_test_slim_qiskit.py` | Production adapter generator; its historical `test` filename does not make it a unit test. |
| `vqe_runtime.py`, `measurement_runtime.py` | State optimization and noiseless measurement. |
| `agent678_test_crosscheck.py`, `reference_runtime.py`, `crosscheck_runtime.py` | Classical-reference generation, bounded execution repair, numerical comparisons and review. |
| `hardware_runtime.py`, `Agent9_hardware.py` | Optional IBM hardware branch. |
| `agent10_final_report.py` | Final-report stage and workflow-result plots; optional when stopping at cross-check. |

The remaining modules are imported support: `audit_report_support.py`,
`circuit_design_support.py`, `machine_contracts.py`, `manifest_artifact.py`,
`model_output_ingestion.py`, `observable_specification.py`, `parameter_contract.py`,
`pipeline_support.py`, `review_protocol.py`, `run_spec.py`, `validation_policy.py`,
`llm_support.py` (model presets and provider credentials),
`resource_metrics.py` (timing and token accounting), `user_input_metrics.py`
(original input length), `batch_validation.py`
(consolidated interface findings) and `vqe_experience_store.py`.

All top-level Python modules are current entry points or their
imported dependencies. Not all execute in every run: UI, hardware and report
features are optional.

The literature directories `A2_library/` and `A4_library/` provide local text
retrieval inputs. New numerical outputs go to `workflow/runs/` and experience
data go to `local_data/`; neither is part of the public source distribution.
No preexisting database is needed. Historical test sources, standalone plotting tools and
manuscript scripts are excluded. The new resource-accounting tests are available
in `tests/`.

<details>
<summary>Prompt audit and historical-method compatibility</summary>

This audit covers the active agents shipped in `workflow/`, including generation,
review, correction and adapter-repair prompts. Historical scripts such as
`Agent5_COBYLA.py` and earlier agents outside AI4QCS are excluded. Prompts remain
next to their stage implementations so their schemas and executable interfaces
can be reviewed together.

## Corrections made

| Location | Conflict or ambiguity | Resolution |
|---|---|---|
| Agent2 parameter selection | One paragraph allowed null required values; another forbade them in executable contracts. | Preserve supplied physics; derive direct consequences; choose only justified stage-owned controls; stop when required physical input cannot be resolved. |
| Agent2 literature toolbox and strategy alignment | “ONLY use” the toolbox and mandatory agreement with strategic advice conflicted with physical-input precedence and applicability checks. | Literature and strategy are evidence. Reject inapplicable suggestions; derive missing constructions explicitly without invented attribution. |
| Agent2 output format | A leftover “Copy every Parameter” fragment preceded an instruction against copying parameter facts into the lattice contract. | Remove the unfinished fragment. |
| Agent3 mapping → Agent5 size reuse | Fully expanded fixed-width Pauli terms were required, while downstream adapters were asked to work at different lattice sizes. | Keep the expanded current-size list; additionally record an exact indexed mapping in the existing `circuit_definitions` list when supported. Agent5 must reproduce the current mapping and must not infer a larger Hamiltonian from fixed-size strings alone. Fixed-size implementations fail explicitly on unsupported sizes. |
| Agent4.2 finite-step symmetry | “Target sector must remain exact” could be read as projecting charge-changing insertions back into the external-state sector. | Evolution preserves conserved charges and physical constraints; ordered insertions retain every intermediate sector required upstream. |
| Agent6/7 reusable programs | “Abort only” on a changed physical target contradicted the earlier instruction to reject unsupported operations. | Also reject invalid method domains and explicitly unsupported sizes; never substitute old values. |
| Agent4.1/4.2 introductions | References to rules inherited from a “former Agent4” made the current prompts depend on absent historical context. | Use standalone stage requirement wording. |
| Agent4.1 retry policy | The search introduction duplicated detailed candidate selection and plateau-expansion rules. | Keep attempt context in the introduction; consolidate success transfer, cost comparison and expansion policy in rule 3. |

## Stage ownership

| Stage | Authoritative responsibility |
|---|---|
| Agent1 | Continuous theory, physical targets, resolved notation and physical clarifications. Explicit user formulas take precedence over conventional model names. |
| Agent2 | Finite lattice definition, boundary conditions, field treatment, truncation and compatible parameter domains. |
| Agent3 | Exact qubit mapping, Pauli conventions and physical-sector construction. |
| Agent4.1 | Unitary state-preparation design and exact requested-sector preservation. |
| Agent4.2 | Ordered observable, evolution approximation, executable measurement recipes and reconstruction. |
| Agent5 | Faithful Qiskit translation and code repair, without changing the scientific design. |
| Deterministic runtimes | Optimization, convergence policy, measurement execution, numerical comparisons and hardware resource checks. |
| Agent6/7 | Independent classical programs from the lattice definition, without quantum-result inputs. |
| Agent8/9/10 | Scientific interpretation, hardware-plan review and evidence-based reporting. |

Contracts carry scientific definitions; audit prose is not a second machine
interface. An upstream absence of a Trotter choice does not forbid Agent4.2 from
selecting a convergent approximation of the same operator. Optional hardware
results are compared with the identical shallow noiseless circuit. `N_T=0`
means no time evolution; it is not a one-step approximation.

## Redundancy retained deliberately

User-state labels, matrix-element coefficients, source precedence, and exact
sector preservation recur across stages because each call has a different
context. These repetitions are interface checks, not competing authorities.
Agent4.1's plateau and candidate-selection policy is now stated in rule 3;
the introduction supplies only the current attempt context. The remaining detailed gate, sign, symmetry
and readout rules address distinct scientific failure modes and are retained.

## Historical benchmark compatibility

The snapshots are evidence from their original runs. Their adapters, reference
programs and numerical results are preserved; edited prompts have not been used
to regenerate them. In particular, the archived Z2 run uses variational
deflation, while current sector-level designs request weighted SSVQE. The old
Z2 input writes `Gauss's law: 0` for zero charge; its actual lattice contracts
enforce the charge-free `G_v=+1` physical sector. The new example spells out that
eigenvalue. Do not silently reinterpret or modernize archived contracts.

All three stored cross-check verdicts are `not_approved`. A successful workflow
execution, a published illustration, or a hardware measurement is not evidence
that every numerical tolerance passed. Schwinger figure phase alignment is a
presentation convention and does not replace the stored raw-data verdict.

Offline regression tests were run before packaging to check executable interfaces
and controller behavior; their sources are excluded from the minimal runtime.
They do not establish that every future LLM response follows these prompts or
that a new run reproduces historical numbers.

</details>
