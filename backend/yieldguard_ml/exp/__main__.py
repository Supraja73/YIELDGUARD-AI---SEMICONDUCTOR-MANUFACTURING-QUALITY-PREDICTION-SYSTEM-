"""python -m yieldguard_ml.exp <command> ...   (run from backend/)"""
from __future__ import annotations

import argparse

import numpy as np

from .config import ExpConfig, exp_dir
from .devdata import load_dev
from .persist import snapshot
from .runner import make_folds, run_stage
from .stages import all_rows, legacy, stage_a, stage_b, stage_c, stage_e, summaries


def table(rows, n=25):
    print(f"{'model|recipe|imbalance|hp':<84}{'AP':>6}{'+/-sd':>6}{'AUC':>6}{'feat':>5}  F2-threshold: recall / precision / FP")
    for r in rows[:n]:
        f = r["f2"]
        print(f"{r['name'][:83]:<84}{r['apMean']:6.3f}{r['apStd']:6.3f}{r['aucMean']:6.3f}{r['nFeatures']:5d}  {f['recall']:.2f} / {(f['precision'] or 0):.2f} / {f['fp']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="exp"); ap.add_argument("cmd"); ap.add_argument("arg", nargs="?"); ap.add_argument("--n", type=int, default=25)
    a = ap.parse_args(argv); cfg = ExpConfig()
    if a.cmd == "snapshot":
        print("saved", snapshot()); return 0
    dev = load_dev(); X, y = dev.X.to_numpy(), dev.y; folds = make_folds(X, y, cfg)
    sa = lambda: stage_a()
    sb = lambda: stage_b(summaries(stage_a(), y, cfg), cfg)
    sc = lambda: stage_c(summaries(sb(), y, cfg), cfg)
    se = lambda: stage_e(y, cfg)
    stagefn = {"A": sa, "B": sb, "C": sc, "E": se}
    if a.cmd == "run":
        cands = [legacy()] + stagefn[a.arg]()
        left = run_stage(cands, X, y, folds, cfg)
        print(f"stage {a.arg}: {len(cands)} candidates, {left} remaining")
        if not left:
            snapshot()
        return 3 if left else 0
    if a.cmd == "rank":
        rows = summaries([legacy()] + stagefn[a.arg](), y, cfg); table(rows, a.n)
        print(f"({len(rows)} candidates; corrected SE of a CV-mean difference ~ {np.sqrt(1/15+1/3)*np.mean([r['apStd'] for r in rows]):.3f})")
    if a.cmd == "nested":
        import json

        from .ensembles import family_best
        from .nested import nested_selection, summarize_nested
        from .space import make
        rows = all_rows(y, cfg)
        fb = family_best(rows)
        ensembles = stage_e(y, cfg)
        top_fams = ["et", "rf", "xgb", "lgbm", "svm"]
        shortlist = [make(fb[f]["model"], fb[f]["recipe"], fb[f]["imbalance"], fb[f]["hp"], "nested") for f in top_fams if f in fb]
        for ens in ensembles:
            if ens.model in ("rank_avg", "stacking"):
                shortlist.append(ens)
        fixed = [legacy()]
        print(f"Running nested CV with {len(shortlist)} shortlisted candidates and 1 fixed reference:")
        for c in shortlist:
            print(f"  candidate: {c.name[:80]}")
        print(f"  fixed reference: {fixed[0].name[:80]}")
        res, complete = nested_selection(shortlist, fixed, X, y, cfg)
        if not complete:
            print(f"nested CV in progress: {len(res)} / {cfg.nested_outer_splits} outer folds completed")
            return 3
        summary = summarize_nested(res, fixed[0].name)
        out_path = exp_dir() / "results" / "nested_result.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2))
        print("\n--- Nested CV Results ---")
        print(f"Procedure AP: {summary['procedureApMean']:.3f} (outer folds: {[round(x, 3) for x in summary['procedureAp']]})")
        print(f"Legacy AP:    {summary['legacyApMean']:.3f} (outer folds: {[round(x, 3) for x in summary['legacyAp']]})")
        print(f"Inner Best AP Mean: {summary['innerBestApMean']:.3f}")
        print(f"Selection Optimism: {summary['selectionOptimism']:+.3f}")
        print(f"Procedure AUC: {summary['procedureAucMean']:.3f} vs Legacy AUC: {summary['legacyAucMean']:.3f}")
        print("\nPooled Operating Metrics at F2 threshold:")
        print(f"  Procedure: recall {summary['procedure_f2']['recall']:.3f}, precision {summary['procedure_f2']['precision']:.3f}, F2 {summary['procedure_f2']['f2']:.3f}, FP {summary['procedure_f2']['fp']}")
        print(f"  Legacy:    recall {summary['legacy_f2']['recall']:.3f}, precision {summary['legacy_f2']['precision']:.3f}, F2 {summary['legacy_f2']['f2']:.3f}, FP {summary['legacy_f2']['fp']}")
        print("\nPooled Operating Metrics at Cost threshold:")
        pc_cost = summary['procedure_cost']['fn'] * cfg.cost_fn + summary['procedure_cost']['fp'] * cfg.cost_fp
        lc_cost = summary['legacy_cost']['fn'] * cfg.cost_fn + summary['legacy_cost']['fp'] * cfg.cost_fp
        print(f"  Procedure: recall {summary['procedure_cost']['recall']:.3f}, precision {summary['procedure_cost']['precision']:.3f}, Cost {pc_cost:.1f}, FP {summary['procedure_cost']['fp']}")
        print(f"  Legacy:    recall {summary['legacy_cost']['recall']:.3f}, precision {summary['legacy_cost']['precision']:.3f}, Cost {lc_cost:.1f}, FP {summary['legacy_cost']['fp']}")
        print(f"Wrote {out_path}")
        snapshot()
        return 0
    if a.cmd == "temporal":
        from .temporal import run_temporal
        print("Running temporal robustness evaluation (70/30 split and 3-step forward chaining)...")
        res = run_temporal(cfg)
        print("\n--- 70/30 Temporal Split (Earliest 70% Train, Latest 30% Test) ---")
        for name, m in res["split_70_30"]["models"].items():
            print(f"  {name[:65]:<66} AP: {m['ap']:.3f} (CV: {m['cvAp']:.3f}, delta: {m['deltaAp']:+.3f})  AUC: {m['auc']:.3f}")
        print("\n--- 3-Step Forward Chaining Expanding Window ---")
        for name, m in res["forward_chaining"]["models"].items():
            print(f"  {name[:65]:<66} Mean AP: {m['meanAp']:.3f} (CV: {m['cvAp']:.3f}, delta: {m['deltaAp']:+.3f})  Mean AUC: {m['meanAuc']:.3f}")
        print(f"Saved temporal evaluation to {exp_dir() / 'results' / 'temporal.json'}")
        snapshot()
        return 0
    if a.cmd == "compare":
        from .comparison import run_comparison
        print("Running uncertainty quantification and paired comparison vs legacy model...")
        comp = run_comparison(cfg)
        leg = comp["legacy"]
        print(f"\nLegacy baseline ({leg['name'][:60]}): AP {leg['apMean']:.3f} +/- {leg['apStd']:.3f}, AUC {leg['aucMean']:.3f}")
        print(f"\n{'Candidate':<62}{'AP':>6}{'diff':>7}{'NB-SE':>7}{'t':>6}{'p-val':>7}{'boot95% CI':>18}{'P(>leg)':>8}{'replace?':>9}")
        print("-" * 130)
        for r in comp["comparisons"][:20]:
            ci_str = f"[{r['bootstrapCi95'][0]:+.3f}, {r['bootstrapCi95'][1]:+.3f}]"
            rep_str = "YES" if r["replacesLegacy"] else "NO"
            print(f"{r['name'][:61]:<62}{r['apMean']:6.3f}{r['meanDiffAp']:+7.3f}{r['correctedSe']:7.3f}{r['tStat']:6.2f}{r['pOneSided']:7.3f}{ci_str:>18}{r['probBeatsLegacy']:8.2f}{rep_str:>9}")
        print(f"\nWrote comparison to {exp_dir() / 'results' / 'comparison.json'}")
        snapshot()
        return 0
    if a.cmd == "policies":
        from .policies import run_threshold_policies
        print("Evaluating threshold policies across operating points and fold stability...")
        pols = run_threshold_policies(cfg)
        for mname, mpol in pols.items():
            print(f"\nModel: {mname[:80]}")
            print(f"  {'Policy':<18}{'Thresh':>8}{'Recall':>8}{'Prec':>8}{'F1':>6}{'F2':>6}{'Cost':>7}{'FP':>5}{'Flag%':>7}{'RecSd':>7}{'PrecSd':>7}")
            for pname, pdata in mpol.items():
                print(f"  {pname:<18}{pdata['threshold']:8.4f}{pdata['recall'] or 0:8.3f}{pdata['precision'] or 0:8.3f}{pdata['f1'] or 0:6.3f}{pdata['f2'] or 0:6.3f}{pdata['cost']:7.1f}{pdata['fp']:5d}{pdata['flaggedFraction']*100:6.1f}%{pdata['recallFoldSd']:7.3f}{pdata['precisionFoldSd']:7.3f}")
        print(f"\nWrote threshold policies to {exp_dir() / 'results' / 'threshold_policy.json'}")
        snapshot()
        return 0
    if a.cmd == "freeze":
        from .decision import freeze_decision
        print("Evaluating decision rules and freezing selection...")
        frozen = freeze_decision(cfg)
        print("\n--- Model Selection Frozen ---")
        print(f"Selected Model:   {frozen['selectedModel']}")
        print(f"Replaces Legacy:  {frozen['replacesLegacy']}")
        print(f"Decision Reason:  {frozen['decisionReason']}")
        print(f"Operating Thresh: {frozen['threshold']:.4f} (Policy: {frozen['thresholdPolicy']})")
        print(f"Hold-out Hash:    {frozen['holdoutRowsSha256']}")
        print(f"Wrote {exp_dir() / 'frozen.json'}")
        snapshot()
        return 0
    if a.cmd == "final":
        from .decision import run_final_evaluation
        print("Unlocking hold-out set for single final evaluation...")
        res = run_final_evaluation(cfg)
        hm = res["holdoutMetrics"]
        ci = res["bootstrap95Ci"]
        print("\n--- Final Hold-out Evaluation Results (314 rows, 21 failures) ---")
        print(f"Model: {res['model']}")
        print(f"PR-AUC (AP): {hm['ap']:.3f} (95% CI: [{ci['ap'][0]:.3f}, {ci['ap'][1]:.3f}])")
        print(f"ROC-AUC:     {hm['auc']:.3f} (95% CI: [{ci['auc'][0]:.3f}, {ci['auc'][1]:.3f}])")
        print(f"Threshold:   {res['threshold']:.4f} ({res['thresholdPolicy']})")
        print(f"Recall:      {hm['recall']:.3f} (95% CI: [{ci['recall'][0]:.3f}, {ci['recall'][1]:.3f}])")
        print(f"Precision:   {hm['precision']:.3f} (95% CI: [{ci['precision'][0]:.3f}, {ci['precision'][1]:.3f}])")
        print(f"F2 score:    {hm['f2']:.3f} (95% CI: [{ci['f2'][0]:.3f}, {ci['f2'][1]:.3f}])")
        print(f"Confusion:   TP={hm['tp']}, FP={hm['fp']}, FN={hm['fn']}, TN={hm['tn']}")
        print(f"Cost:        {hm['cost']:.1f} (assumed 10:1 ratio)")
        if "topCandidateHoldout" in res:
            tch = res["topCandidateHoldout"]
            print(f"\nTop Candidate Paired Holdout ({tch['name'][:60]}):")
            print(f"  PR-AUC: {tch['ap']:.3f}, ROC-AUC: {tch['auc']:.3f}, Recall: {tch['recall']:.3f}, Prec: {tch['precision']:.3f}, Cost: {tch['cost']:.1f}")
        print(f"Hold-out results saved to {exp_dir() / 'holdout_result.json'}")
        snapshot()
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
