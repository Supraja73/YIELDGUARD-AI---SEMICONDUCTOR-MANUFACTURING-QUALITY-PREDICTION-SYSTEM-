"""Render the saved evaluation artifacts as Markdown. Every number is read from JSON written by the training run."""
from __future__ import annotations

from pathlib import Path

from .artifacts import (
    list_versions,
    model_dir,
    read_json,
    read_manifest,
    read_registry,
    status_of,
)
from .config import artifact_dir


def _f(v, d=3):
    return "n/a" if v is None else f"{v:.{d}f}"


def _ci(ci, k):
    x = (ci or {}).get(k)
    return "n/a" if not x else f"{x[0]:.3f} to {x[1]:.3f}"


def render(root: Path | None = None) -> str:
    root = root or artifact_dir()
    versions = list_versions(root)
    if not versions:
        raise FileNotFoundError("No trained models found. Run `python -m yieldguard_ml train` first.")
    manifests = {v: read_manifest(v, root) for v in versions}
    run_id = next(m["runId"] for m in manifests.values() if m["selectedFinal"])
    run = read_json(root / "runs" / run_id / "run_report.json")
    reg = read_registry(root)
    sel = run["selectedVersion"]
    ev = {v: read_json(model_dir(v, root) / "evaluation.json") for v in versions}
    eda, split = run["eda"], run["split"]
    L: list[str] = []
    a = L.append
    a(f"# Measured results: run `{run_id}`\n")
    a(f"Generated from `artifacts/` by `python -m yieldguard_ml report-md`. Created {run['createdAt']}. Seed {run['config']['seed']}. Environment: {run['environment']}.\n")
    a("## Data\n")
    prov = run.get("provenance") or {}
    a(f"- Source of the files used: **{prov.get('source', 'not recorded')}**. {prov.get('note', '')}")
    a(f"- Data fingerprint (sha256 over both raw files): `{run['dataFingerprint']}`")
    a(f"- {eda['rows']} samples, {eda['features']} features, {eda['class_counts']['fail']} failures ({eda['failure_prevalence']:.1%}), time span {eda['time_span']['first']} to {eda['time_span']['last']}")
    a(f"- Missing values: {eda['missing']['cells']:,} cells ({eda['missing']['fraction']:.1%}); {eda['missing']['columns_over_50pct_missing']} columns over 50% missing; {eda['constant_columns']} constant columns")
    a(f"- Duplicate feature rows: {eda['duplicate_feature_rows']} (conflicting labels: {eda['duplicate_rows_with_conflicting_labels']})\n")
    c = split["counts"]
    a("## Split\n")
    a(f"Stratified random hold-out, seed {split['seed']}. Train {c['train']['pass'] + c['train']['fail']} ({c['train']['fail']} failures); test {c['test']['pass'] + c['test']['fail']} ({c['test']['fail']} failures). The test set was evaluated once, after model, calibration and threshold decisions were fixed.\n")
    a("## Cross-validation on the training portion (model comparison)\n")
    a(f"{run['config']['cv_splits']}-fold x {run['config']['cv_repeats']} repeats, identical folds for every candidate. Mean ± standard deviation across folds.\n")
    a("| Candidate | Family | Avg. precision (PR-AUC) | ROC-AUC |\n|---|---|---|---|")
    for r in sorted(run["crossValidation"], key=lambda r: -r["apMean"]):
        mark = " **(selected)**" if r["name"] == run["selection"]["chosenCandidate"] else ""
        a(f"| `{r['name']}`{mark} | {r['family']} | {r['apMean']:.3f} ± {r['apStd']:.3f} | {r['aucMean']:.3f} ± {r['aucStd']:.3f} |")
    s = run["selection"]
    a(f"\nSelection rule (fixed before the test set was used): {s['rule']}. Best family by mean AP: `{s['bestFamilyByMeanAP']}`; eligible within one standard error ({_f(s['standardError'], 4)}): {', '.join(s['eligibleFamilies'])}; chosen: **{s['chosenFamily']}**.")
    a(f"\nValidation gate (cross-validation only): **{'passed' if run['validationGate']['passed'] else 'failed'}**. {run['validationGate']['reason']}\n")
    cal = run["calibration"]
    a("## Calibration (out-of-fold, selected model)\n")
    a(f"| | Brier | Brier skill | ECE |\n|---|---|---|---|\n| raw | {_f(cal['rawOutOfFold']['brier'], 4)} | {_f(cal['rawOutOfFold']['brierSkill'])} | {_f(cal['rawOutOfFold']['ece'])} |\n| sigmoid | {_f(cal['sigmoidOutOfFold']['brier'], 4)} | {_f(cal['sigmoidOutOfFold']['brierSkill'])} | {_f(cal['sigmoidOutOfFold']['ece'])} |")
    a(f"\n{cal['rule']}. Sigmoid calibration applied: **{cal['usedSigmoidCalibration']}**. Scores declared calibrated: **{cal['scoresDeclaredCalibrated']}**.\n")
    a("## Hold-out test results (each model at its own cross-validated threshold)\n")
    a(f"No-skill PR-AUC on the test set equals its failure rate, {ev[sel].get('noSkillPrAuc', 0):.3f}.\n")
    a("| Version | Status | Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | Bal. acc. | Accuracy | TN | FP | FN | TP |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    order = sorted(versions, key=lambda v: (v != sel, v))
    for v in order:
        e, m = ev[v], ev[v]["metrics"]
        cm = e["confusion"]
        a(f"| `{v}` | {status_of(manifests[v], reg)} | {e['threshold']:.4f} | {_f(m['precision'])} | {_f(m['recall'])} | {_f(m['f1'])} | {_f(m['prAuc'])} | {_f(m['rocAuc'])} | {_f(m['balancedAccuracy'])} | {_f(e['accuracy'])} | {cm['tn']} | {cm['fp']} | {cm['fn']} | {cm['tp']} |")
    ci = ev[sel]["confidenceIntervals95"]
    a(f"\n### Uncertainty for the selected model `{sel}`\n")
    a(f"The test set has only {ev[sel]['failureCount']} failures, so estimates are imprecise. 95% stratified-bootstrap intervals over the test set:\n")
    a("| Metric | Estimate | 95% interval |\n|---|---|---|")
    for k, label in [("prAuc", "PR-AUC"), ("precision", "Failure precision"), ("recall", "Failure recall"), ("f1", "F1"), ("rocAuc", "ROC-AUC"), ("balancedAccuracy", "Balanced accuracy"), ("accuracy", "Accuracy")]:
        val = ev[sel]["accuracy"] if k == "accuracy" else ev[sel]["metrics"][k]
        a(f"| {label} | {_f(val)} | {_ci(ci, k)} |")
    tp = ev[sel]["thresholdPolicy"]
    a(f"\n### Threshold policy\n\n`{tp['policy']}` on {tp['selectedOn']}; missed failure = {tp['costFalseNegative']} units, false alarm = {tp['costFalsePositive']} unit. {tp['assumption']} On training folds it flagged {tp['oofFlaggedFraction']:.1%} of samples with recall {_f(tp['oofRecall'])} and precision {_f(tp['oofPrecision'])}.\n")
    a("## Reading these results\n")
    a("These numbers describe one random hold-out split of one dataset from one fab period. They do not establish performance on future production data.")
    return "\n".join(L) + "\n"
