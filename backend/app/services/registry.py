"""Model registry: reads versioned artifacts from the trusted artifact directory, verifies checksums, caches loaded models."""
from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session
from yieldguard_ml import artifacts as art
from yieldguard_ml.explain import Explainer

from ..orm import EvaluationRun, ModelVersionRecord

log = logging.getLogger("yieldguard.registry")


class ModelNotFound(LookupError):
    pass


@dataclass
class LoadedModel:
    manifest: dict
    model: object
    explainer: Explainer | None
    status: str


class ModelRegistry:
    def __init__(self, root: Path | str):
        self.root = Path(root) if isinstance(root, str) else root
        self._cache: dict[str, LoadedModel] = {}
        self._lock = threading.Lock()

    # -- metadata (no model deserialisation) --------------------------------------------------------------------
    _EXP_ORDER = {
        "secom-mlp-dev-33d883a4": 0,
        "secom-mlp-orig-dev-33d883a4": 1,
        "secom-mlp-anova60-dev-33d883a4": 2,
    }

    def versions(self) -> list[str]:
        return art.list_versions(self.root)

    def _experiments_root(self) -> Path:
        return self.root / "experiments" / "mlp"

    def _experiment_dir(self, version: str) -> Path | None:
        if not art.VERSION_RE.match(version):
            return None
        d = self._experiments_root() / version
        return d if d.is_dir() else None

    def is_experiment(self, version: str) -> bool:
        return version not in self.versions() and version in self.experiment_versions()

    def experiment_versions(self) -> list[str]:
        exp_root = self._experiments_root()
        if not exp_root.is_dir():
            return []
        found: list[str] = []
        for d in exp_root.iterdir():
            if not d.is_dir() or not art.VERSION_RE.match(d.name):
                continue
            mpath, epath, skpath = d / "manifest.json", d / "evaluation.json", d / "model.skops"
            if not (mpath.is_file() and epath.is_file() and skpath.is_file()):
                continue
            try:
                m = art.read_json(mpath)
                ev = art.read_json(epath)
                if m.get("version") != d.name:
                    continue
                if m.get("holdoutAccessed") is not False or ev.get("holdoutAccessed") is not False:
                    continue
                if art.sha256_file(skpath) != m.get("modelSha256"):
                    log.warning("skipping experimental artifact with checksum mismatch", extra={"model_version": d.name})
                    continue
                found.append(d.name)
            except Exception:
                log.warning("skipping unreadable experimental artifact", extra={"model_version": d.name})
                continue
        found.sort(key=lambda v: (self._EXP_ORDER.get(v, 99), v))
        return found

    def all_versions(self) -> list[str]:
        return [*self.versions(), *self.experiment_versions()]

    def _model_dir(self, version: str) -> Path:
        if version in self.versions():
            return art.model_dir(version, self.root)
        exp_d = self._experiment_dir(version)
        if exp_d is not None and (exp_d / "manifest.json").is_file():
            return exp_d
        raise ModelNotFound(version)

    def active(self) -> str | None:
        v = art.read_registry(self.root).get("active")
        return v if v in self.versions() else None

    def manifest(self, version: str) -> dict:
        if version in self.versions():
            try:
                return art.read_manifest(version, self.root)
            except (art.ArtifactError, FileNotFoundError) as exc:
                raise ModelNotFound(version) from exc
        exp_d = self._experiment_dir(version)
        if exp_d is not None and (exp_d / "manifest.json").is_file():
            m = art.read_json(exp_d / "manifest.json")
            if m.get("holdoutAccessed") is False and m.get("version") == version:
                return m
        raise ModelNotFound(version)

    def status(self, manifest: dict) -> str:
        version = manifest.get("version")
        if version and version not in self.versions() and self._experiment_dir(version) is not None:
            return "experimental"
        return art.status_of(manifest, art.read_registry(self.root))

    def evaluation(self, version: str) -> dict:
        self.manifest(version)
        ev = art.read_json(self._model_dir(version) / "evaluation.json")
        if self.is_experiment(version) and ev.get("holdoutAccessed") is not False:
            raise ModelNotFound(version)
        return ev

    def reference(self, version: str) -> dict:
        m = self.manifest(version)
        return art.read_json(self.root / "runs" / m["runId"] / "reference.json")

    def run_report(self, version: str) -> dict:
        m = self.manifest(version)
        return art.read_json(self.root / "runs" / m["runId"] / "run_report.json")

    # -- loading ------------------------------------------------------------------------------------------------
    def load(self, version: str) -> LoadedModel:
        with self._lock:
            hit = self._cache.get(version)
            if hit:
                hit.status = self.status(hit.manifest)
                return hit
        manifest = self.manifest(version)
        model = art.load_model(self._model_dir(version) / "model.skops", manifest["modelSha256"])
        explainer = Explainer.check(model, manifest["features"], np.zeros((1, len(manifest["features"])))) if manifest.get("explanationSupported") else None
        loaded = LoadedModel(manifest=manifest, model=model, explainer=explainer, status=self.status(manifest))
        with self._lock:
            self._cache[version] = loaded
        log.info("model loaded", extra={"model_version": version})
        return loaded

    # -- database mirror ----------------------------------------------------------------------------------------
    def sync_to_db(self, session: Session) -> int:
        """Upsert model metadata and evaluation reports so predictions can reference them. Idempotent."""
        n = 0
        for v in self.all_versions():
            m = self.manifest(v)
            ev = self.evaluation(v)
            rec = session.get(ModelVersionRecord, v) or ModelVersionRecord(version=v)
            rec.family, rec.label, rec.status = m["family"], m["label"], self.status(m)
            rec.selected_final, rec.threshold = m["selectedFinal"], m["threshold"]
            rec.probability_calibrated, rec.explanation_supported = m["probabilityCalibrated"], m["explanationSupported"]
            rec.artifact_sha256, rec.run_id, rec.manifest = m["modelSha256"], m["runId"], {k: x for k, x in m.items() if k != "features"}
            from datetime import datetime
            rec.trained_at = datetime.fromisoformat(m["trainedAt"])
            session.merge(rec)
            session.flush()
            if session.scalar(select(EvaluationRun.id).where(EvaluationRun.report_sha256 == m["evaluationSha256"])) is None:
                session.add(EvaluationRun(id=str(uuid.uuid4()), model_version=v, dataset_id=ev["datasetId"], split_strategy=ev["splitStrategy"],
                                          evaluated_at=datetime.fromisoformat(ev["evaluatedAt"]), report_sha256=m["evaluationSha256"], metrics=ev["metrics"], report=ev))
            n += 1
        session.commit()
        return n

    def evaluation_run_id(self, session: Session, version: str) -> str | None:
        return session.scalar(select(EvaluationRun.id).where(EvaluationRun.report_sha256 == self.manifest(version)["evaluationSha256"]))
