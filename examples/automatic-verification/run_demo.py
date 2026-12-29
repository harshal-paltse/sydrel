"""Reproducible, local verification example using only synthetic inputs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from sydrel import Monitor, ReliabilityPolicy
from sydrel.verification import (
    DatasetSelection,
    LabeledEvaluation,
    MetricThreshold,
    PerformanceEvidence,
    PredictionEvidence,
    RowIdentityContract,
    SplitEvidence,
    UnifiedVerificationAuthorization,
    VerificationOutcome,
    discover_project,
    prepare_unified_verification,
    propose_verification,
    verify_approved_project,
)

SCENARIOS = {
    "pandas": ("healthy", "missing-values"),
    "model": ("healthy", "overlap", "regression"),
    "sklearn": ("healthy", "overlap", "regression"),
}

NAME = "verification-demo"
VERSION = "candidate-v1"


def sklearn_capability():
    """Probe the exact optional estimator imports; do not train or change policy."""
    import importlib.util

    if importlib.util.find_spec("sklearn") is None:
        return "NOT_INSTALLED"

    try:
        from sklearn.dummy import DummyClassifier
        from sklearn.tree import DecisionTreeClassifier
    except (ImportError, OSError):
        return "IMPORT_UNAVAILABLE"

    if not callable(DummyClassifier) or not callable(DecisionTreeClassifier):
        return "IMPORT_UNAVAILABLE"

    return "AVAILABLE"


def synthetic_data(rows):
    return pd.DataFrame({
        "income": [50000 + i % 10 * 1000 for i in range(rows)],
        "age": [25 + i % 20 for i in range(rows)],
    })


def _write_fixture(root, mode):
    # Source hints are intentionally never executed. The CSV does not exist.
    (root / "workflow.py").write_text(
        "import pandas as pd\n"
        + ("import sklearn\n" if mode != "pandas" else "")
        + "pd.read_csv('synthetic-input.csv')\n"
        + "raise RuntimeError('static hint only; never execute')\n",
        encoding="utf-8",
    )


def prepare_request(root, discovery, planning, mode, scenario):
    reference_data = synthetic_data(200)
    candidate = synthetic_data(120)

    rows = tuple(candidate.index.tolist())
    labels = tuple(i % 2 for i in rows)

    if scenario == "missing-values":
        candidate["income"] = float("nan")

    reference = Monitor(
        reference_data,
        model_name=NAME,
        model_version=VERSION,
    ).reference

    options = {
        "confirmed_frameworks": discovery.frameworks,
        "policy": ReliabilityPolicy(model_name=NAME),
        "reference": reference,
        "candidate": candidate,
        "selection": DatasetSelection(
            "synthetic-reference",
            "synthetic-candidate",
            "reference_profile",
            "candidate_dataset",
            "in_memory",
        ),
        "confidences": (0.91,) * len(rows),
    }

    if mode == "pandas":
        options.update(
            tabular_labels=labels,
            tabular_predictions=labels,
        )

    else:
        identity = RowIdentityContract(
            "synthetic-row-id",
            "integer",
        )

        training_ids = tuple(range(1000, 1200))

        if scenario == "overlap":
            training_ids = (rows[0],) + training_ids[1:]

        baseline_predictions = labels

        candidate_predictions = (
            (0,) * len(rows)
            if scenario == "regression"
            else labels
        )

        if mode == "sklearn":
            # Optional dependency; only reached during an explicitly approved run.
            from sklearn.dummy import DummyClassifier
            from sklearn.tree import DecisionTreeClassifier

            train = reference_data.copy(deep=True)
            train.index = training_ids

            train_labels = [
                i % 2 for i in range(len(train))
            ]

            baseline = DecisionTreeClassifier(
                random_state=0
            ).fit(train, train_labels)

            candidate_model = (
                DummyClassifier(strategy="constant", constant=0)
                if scenario == "regression"
                else DecisionTreeClassifier(random_state=0)
            ).fit(train, train_labels)

            baseline_predictions = tuple(
                int(v) for v in baseline.predict(candidate)
            )

            candidate_predictions = tuple(
                int(v) for v in candidate_model.predict(candidate)
            )

            options["confidences"] = tuple(
                float(max(row))
                for row in candidate_model.predict_proba(candidate)
            )

        split = SplitEvidence(
            identity,
            training_ids,
            rows,
        )

        evaluation = LabeledEvaluation(
            identity,
            "synthetic-evaluation",
            "binary_classification",
            rows,
            labels,
        )

        performance = PerformanceEvidence(
            evaluation,
            PredictionEvidence(
                "baseline-v0",
                evaluation.protocol_id,
                rows,
                baseline_predictions,
            ),
            PredictionEvidence(
                VERSION,
                evaluation.protocol_id,
                rows,
                candidate_predictions,
            ),
            (
                MetricThreshold("accuracy", 0),
                MetricThreshold("f1", 0),
            ),
        )

        options.update(
            split=split,
            performance=performance,
            candidate_identity=identity,
        )

    return prepare_unified_verification(
        root,
        discovery,
        planning,
        **options,
    )


def approve_request(request, model_scope):
    """Approve this one synthetic demo request, not an arbitrary user project."""

    return UnifiedVerificationAuthorization(
        request,
        approved=True,
        discovery_confirmed=True,
        scope_approved=True,
        policy_approved=True,
        datasets_approved=True,
        schema_approved=True,
        reference_approved=True,
        tabular_approved=True,
        row_binding_approved=model_scope,
        split_approved=model_scope,
        performance_approved=model_scope,
    )


def run_demo(mode="pandas", scenario="healthy", *, approve=False):

    if mode not in SCENARIOS or scenario not in SCENARIOS[mode]:
        raise ValueError("Unsupported demo mode or scenario.")

    if type(approve) is not bool:
        raise TypeError("Expected explicit boolean approval.")

    with TemporaryDirectory(prefix="sydrel-verification-demo-") as tmp:

        root = Path(tmp)

        _write_fixture(root, mode)

        discovery = discover_project(root)
        proposal = propose_verification(discovery)

        payload = {
            "schema_version": 1,
            "demo": "synthetic-local-verification",
            "mode": mode,
            "scenario": scenario,
            "training_performed": False,
            "execution_authorized": False,
            "project_acceptance_assessed": False,
            "accepted": False,
            "outcome": "inconclusive",
            "status": "approval_required",
            "planning": proposal.to_dict(),
        }

        if not approve:
            return payload, 1

        if not discovery.complete or proposal.coverage_blockers:
            payload["status"] = "coverage_blocked"
            return payload, 1

        if mode == "sklearn":
            capability = sklearn_capability()

            if capability != "AVAILABLE":
                payload.update(
                    status="error",
                    outcome="error",
                    reason_code="optional_sklearn_runtime_unavailable",
                    optional_sklearn=capability,
                )
                return payload, 2

        request = prepare_request(
            root,
            discovery,
            proposal,
            mode,
            scenario,
        )

        authorization = approve_request(
            request,
            mode != "pandas",
        )

        result = verify_approved_project(
            request,
            authorization=authorization,
        )

        payload.update(
            training_performed=mode == "sklearn",
            execution_authorized=True,
            project_acceptance_assessed=result.collection_started,
            accepted=result.accepted,
            outcome=result.outcome.value,
            status="accepted" if result.accepted else "not_accepted",
            report=result.to_dict(),
        )

        code = 0 if result.accepted else (
            2 if result.outcome is VerificationOutcome.ERROR else 1
        )

        return payload, code


def main(argv=None):

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--mode",
        choices=tuple(SCENARIOS),
        default="pandas",
    )

    parser.add_argument(
        "--scenario",
        choices=("healthy", "missing-values", "overlap", "regression"),
        default="healthy",
    )

    parser.add_argument(
        "--approve",
        action="store_true",
        help="Approve this synthetic run.",
    )

    args = parser.parse_args(argv)

    if args.scenario not in SCENARIOS[args.mode]:
        parser.error("scenario is not supported for this mode")

    try:
        payload, code = run_demo(
            args.mode,
            args.scenario,
            approve=args.approve,
        )

    except ImportError:
        payload = {
            "status": "error",
            "reason_code": "optional_or_required_dependency_unavailable",
            "accepted": False,
            "outcome": "error",
        }

        code = 2

    except Exception:
        payload = {
            "status": "error",
            "reason_code": "demo_execution_error",
            "accepted": False,
            "outcome": "error",
        }

        code = 2

    print(
        json.dumps(
            payload,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )

    return code


if __name__ == "__main__":
    raise SystemExit(main())
