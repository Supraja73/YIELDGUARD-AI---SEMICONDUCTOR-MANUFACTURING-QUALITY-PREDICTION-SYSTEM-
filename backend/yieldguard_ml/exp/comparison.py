"""Task T5: Uncertainty quantification and paired comparison table vs legacy model."""
from __future__ import annotations

import json

from .analysis import corrected_paired_test, paired_bootstrap_ap, summarize
from .config import ExpConfig, exp_dir
from .devdata import load_dev
from .runner import load_result
from .stages import all_rows, legacy, stage_e, summaries


def run_comparison(cfg: ExpConfig | None = None) -> dict:
    if cfg is None:
        cfg = ExpConfig()
    dev = load_dev()
    y = dev.y

    leg_cand = legacy()
    leg_res = load_result(leg_cand.name)
    if not leg_res:
        raise RuntimeError(f"Missing cached result for legacy model: {leg_cand.name}")
    leg_summary = summarize(leg_res, y, cfg)

    # Gather candidate pool: Stage E ensembles + top family representatives
    stage_e_cands = stage_e(y, cfg)
    all_cands = [leg_cand] + stage_e_cands
    all_sums = summaries(all_cands, y, cfg)

    # Select top candidates (excluding error and legacy itself)
    candidates_to_compare = []
    seen = set()
    for s in all_sums:
        name = s["name"]
        if name != leg_cand.name and "error" not in s and name not in seen:
            seen.add(name)
            res = load_result(name)
            if res:
                candidates_to_compare.append((name, s, res))

    # Also make sure top single models from Stage A/B/C are included
    all_stage_rows = all_rows(y, cfg)
    for r in all_stage_rows:
        name = r["name"]
        if name != leg_cand.name and "error" not in r and name not in seen:
            seen.add(name)
            res = load_result(name)
            if res:
                candidates_to_compare.append((name, r, res))

    # Sort candidates by apMean descending
    candidates_to_compare.sort(key=lambda x: x[1]["apMean"], reverse=True)

    comparisons = []
    for name, s, res in candidates_to_compare:
        nb = corrected_paired_test(res, leg_res, y, cfg)
        boot = paired_bootstrap_ap(res, leg_res, y, cfg.bootstrap_resamples, cfg.seed)
        row = {
            "name": name,
            "model": s.get("model", ""),
            "recipe": s.get("recipe", ""),
            "imbalance": s.get("imbalance", ""),
            "hp": s.get("hp", {}),
            "apMean": s["apMean"],
            "apStd": s["apStd"],
            "aucMean": s["aucMean"],
            "aucStd": s["aucStd"],
            "oofAp": s["oofAp"],
            "oofAuc": s["oofAuc"],
            "meanDiffAp": nb["meanDiffAp"],
            "correctedSe": nb["correctedSe"],
            "tStat": nb["t"],
            "pOneSided": nb["pOneSided"],
            "foldsWon": nb["foldsWon"],
            "foldsTotal": nb["folds"],
            "bootstrapMeanDiff": boot["meanDiff"],
            "bootstrapCi95": boot["ci95"],
            "probBeatsLegacy": boot["probAbetter"],
            "replacesLegacy": nb["pOneSided"] < cfg.replace_alpha,
        }
        comparisons.append(row)

    out = {
        "legacy": {
            "name": leg_cand.name,
            "apMean": leg_summary["apMean"],
            "apStd": leg_summary["apStd"],
            "aucMean": leg_summary["aucMean"],
            "aucStd": leg_summary["aucStd"],
            "oofAp": leg_summary["oofAp"],
            "oofAuc": leg_summary["oofAuc"],
        },
        "thresholdAlpha": cfg.replace_alpha,
        "comparisons": comparisons,
    }

    out_file = exp_dir() / "results" / "comparison.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=2))
    return out
