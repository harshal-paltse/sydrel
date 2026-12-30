# Automatic ML workflow verification

Sydrel's bounded local verification interfaces complement its existing
reliability gate. Discovery and planning are static; actual evidence must be
provided and explicitly approved by the caller. This guide targets the source
revision containing the verification feature. Published package versions may
not yet expose these interfaces.

## Discover and plan without executing the project

From an environment with this source revision and the existing CLI dependencies:

```console
sydrel verify --help
sydrel verify discover --project .
sydrel verify plan --project .
```

The directory is explicit. Both commands inspect bounded Python source hints
without importing project code, loading the discovered datasets or models, or
training a model. Discovery can miss dynamic imports, generated code, notebooks,
external services and other unrecognized workflows. A report is not proof of
complete project semantics. Skipped links and incomplete or unsupported
recognized coverage are inconclusive.

Commands produce structured JSON for successful, inconclusive and operational
inspection results. Usage errors may instead be reported by the CLI parser.

| CLI exit code | Interpretation |
| --- | --- |
| 0 | Static discovery completed or proposal ready; not project acceptance |
| 1 | Inconclusive discovery or coverage |
| 2 | Invalid usage or inspection error |

The planner lists mandatory checks, evidence requirements and coverage blockers.
Its `execution_authorized` field remains false.

## Run the reproducible examples

Run from the repository root using the environment that contains this source
revision. With a source checkout and existing dependencies, Windows PowerShell
users can set `$env:PYTHONPATH = (Join-Path (Get-Location).Path "src")`;
on a POSIX shell use `export PYTHONPATH="$PWD/src"`. No database, server,
downloaded model, credentials or external dataset is needed.

```console
python -B examples/automatic-verification/run_demo.py --mode pandas
python -B examples/automatic-verification/run_demo.py --mode pandas --approve
python -B examples/automatic-verification/run_demo.py --mode pandas --scenario missing-values --approve
python -B examples/automatic-verification/run_demo.py --mode model --approve
python -B examples/automatic-verification/run_demo.py --mode model --scenario overlap --approve
python -B examples/automatic-verification/run_demo.py --mode model --scenario regression --approve
```

The first command returns a proposal without collecting evidence or training.
It exits 1 because approval was not granted. Healthy approved examples are
expected to exit 0. Fault examples deliberately return a nonzero exit code;
that is a successful demonstration of rejection, not an implementation error.

The `model` mode demonstrates the scikit-learn planning contract using
explicit synthetic identities, labels and predictions; it does **not** train
or load a scikit-learn model. For a real training demonstration, use the
optional mode below only if scikit-learn is already installed and its required
estimators can be imported under the existing operating system policy. An
installed but blocked or broken import is reported as unavailable. In that case
the optional training test is explicitly skipped, all mandatory synthetic
tests still run, and an approved sklearn demo exits 2 without training or
falling back to synthetic predictions. No security policy, DLL, or dependency
is changed by this demo:

```console
python -B examples/automatic-verification/run_demo.py --mode sklearn --approve
python -B examples/automatic-verification/run_demo.py --mode sklearn --scenario regression --approve
```

The latter mode trains small deterministic classifiers on synthetic data after
explicit approval. It is not a benchmark of useful predictive performance.
Synthetic fixtures and temporary static source hints are created locally and
removed at the end. The demo does not read the hinted CSV or execute the
discovered source. Output contains report metadata and aggregate evidence,
not raw dataset rows, labels, predictions or model artifacts. The demo is not
a way to approve an arbitrary user project.

## Public Python SDK

The SDK separates inspection, request preparation and approved collection:

```python
from sydrel.verification import discover_project, propose_verification

discovery = discover_project(".")
proposal = propose_verification(discovery)
print(proposal.to_dict())
```

For an actual candidate, the caller must supply an explicit policy, reference
profile, selected in-memory candidate and dataset roles. For a pandas-only
workflow, the following illustrates the integration after those inputs and
the static hints have been independently reviewed:

```python
from sydrel.verification import (
    DatasetSelection,
    UnifiedVerificationAuthorization,
    prepare_unified_verification,
    verify_approved_project,
)

# Inputs supplied and reviewed by your own application:
# discovery, proposal, policy, reference_profile, candidate_dataframe
request = prepare_unified_verification(
    ".",
    discovery,
    proposal,
    confirmed_frameworks=discovery.frameworks,
    policy=policy,
    reference=reference_profile,
    candidate=candidate_dataframe,
    selection=DatasetSelection(
        "approved-reference", "approved-candidate",
        "reference_profile", "candidate_dataset", "in_memory",
    ),
)

blocked = verify_approved_project(request)
assert not blocked.collection_started
assert not blocked.accepted

# Construct this authorization only after actual human/application approval
# of the exact prepared request, its policy, scope, and evidence roles.
authorization = UnifiedVerificationAuthorization(
    request,
    approved=True,
    discovery_confirmed=True,
    scope_approved=True,
    policy_approved=True,
    datasets_approved=True,
    schema_approved=True,
    reference_approved=True,
    tabular_approved=True,
)

report = verify_approved_project(request, authorization=authorization)
print(report.to_dict())
if not report.accepted:
    raise SystemExit(1)
```

The variables in this integration excerpt are intentionally caller-supplied;
the executable synthetic example is linked below. The flags are local
request-bound approvals, not signatures, credentials or access-control
mechanisms. Do not automatically set them based on discovery alone.

## Coverage and acceptance

| Scope | Checks |
| --- | --- |
| Project | Discovery, coverage, policy approval, dataset selection |
| Tabular | Schema, data quality, drift |
| Model (when planned) | Exact split identity overlap, performance regression |

The bounded integrated model scope recognizes pandas and scikit-learn, with
NumPy treated as a utility framework. Other recognized unsupported frameworks
can block coverage, and missing evidence remains inconclusive. The supported
model metrics are binary accuracy and F1, and regression MAE and RMSE. Model
evidence requires explicit training and evaluation identities, common labeled
evaluation data, ordered baseline and candidate predictions, model identifiers,
and directional thresholds. The ordered evaluation identity must match the
approved candidate index; the candidate model ID must match the reference
profile's model version. Model verification additionally requires the
row-binding, split and performance approvals. See the executable example
for their construction.

Use the unified report's `accepted` field as the bounded decision, not
the discovery exit code, a planning result, or an individual component check.
Acceptance requires all mandatory checks, resolved requirements and the
aggregate gate to pass. Warning, failure, error and inconclusive outcomes are
not accepted. The demonstration exits 0 only for an accepted report, 1 for
unaccepted or unapproved runs and 2 for usage or operational errors.

This feature does not prove dataset provenance, detect every form of leakage,
establish production safety or fairness, perform arbitrary project execution,
or authorize automatic production changes. It does not load untrusted model
artifacts. It complements rather than replaces independent model validation,
security reviews and operational monitoring.

[Executable example](../examples/automatic-verification/run_demo.py)
