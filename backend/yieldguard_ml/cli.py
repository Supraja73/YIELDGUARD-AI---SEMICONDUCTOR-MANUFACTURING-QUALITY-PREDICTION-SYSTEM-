"""Command line: python -m yieldguard_ml <command>"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .artifacts import (
    ArtifactError,
    list_versions,
    model_dir,
    promote,
    read_json,
    read_manifest,
    read_registry,
    status_of,
)
from .config import ExperimentConfig, data_dir
from .data import DataValidationError, download, export_csv, load_secom
from .splits import make_holdout_split

PROVENANCE_FILE = "provenance.json"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="yieldguard_ml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("data", help="dataset commands")
    ds = d.add_subparsers(dest="sub", required=True)
    dl = ds.add_parser("download"); dl.add_argument("--allow-mirror", action="store_true")
    ds.add_parser("status")
    ex = ds.add_parser("export-csv"); ex.add_argument("--out", required=True); ex.add_argument("--split", choices=["all", "train", "test"], default="all")

    t = sub.add_parser("train"); t.add_argument("--seed", type=int, default=42); t.add_argument("--promote", action="store_true")
    sub.add_parser("list")
    r = sub.add_parser("report"); r.add_argument("version")
    rm = sub.add_parser("report-md"); rm.add_argument("--out", default=None)
    p = sub.add_parser("promote"); p.add_argument("version"); p.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    try:
        if a.cmd == "data" and a.sub == "download":
            info = download(allow_mirror=a.allow_mirror)
            (data_dir()).mkdir(parents=True, exist_ok=True)
            (data_dir() / PROVENANCE_FILE).write_text(json.dumps(info, indent=2))
            print(json.dumps(info, indent=2))
        elif a.cmd == "data" and a.sub == "status":
            d_ = load_secom()
            print(json.dumps({"rows": len(d_.y), "features": d_.X.shape[1], "failures": int(d_.y.sum()), "sha256": d_.fingerprint}, indent=2))
        elif a.cmd == "data" and a.sub == "export-csv":
            d_ = load_secom()
            cfg = ExperimentConfig()
            tr, te = make_holdout_split(d_.y, cfg.test_size, cfg.seed)
            rows = {"all": None, "train": tr, "test": te}[a.split]
            print(f"Wrote {export_csv(d_, Path(a.out), rows)} rows to {a.out}")
        elif a.cmd == "train":
            from .train import run_training
            d_ = load_secom()
            prov_path = data_dir() / PROVENANCE_FILE
            prov = json.loads(prov_path.read_text()) if prov_path.exists() else {"source": "unrecorded (files placed manually)"}
            report = run_training(d_, ExperimentConfig(seed=a.seed), provenance=prov)
            if a.promote:
                promote(report["selectedVersion"])
                print(f"Promoted {report['selectedVersion']}")
        elif a.cmd == "list":
            reg = read_registry()
            for v in list_versions():
                m = read_manifest(v)
                print(f"{v:<30} {status_of(m, reg):<10} threshold={m['threshold']:.4f} calibrated={m['probabilityCalibrated']} explain={m['explanationSupported']}")
        elif a.cmd == "report":
            print(json.dumps(read_json(model_dir(a.version) / "evaluation.json"), indent=2))
        elif a.cmd == "report-md":
            from .reportmd import render
            text = render()
            if a.out:
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                Path(a.out).write_text(text)
                print(f"Wrote {a.out}")
            else:
                print(text)
        elif a.cmd == "promote":
            print(json.dumps(promote(a.version, force=a.force), indent=2))
    except (ArtifactError, DataValidationError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
