import { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ArrowRight, Boxes, CheckCircle2, Cpu, Database, FlaskConical, Layers, LineChart, ScanSearch, ShieldCheck } from 'lucide-react';
import { Badge, Button } from '@/components/ui';
import { WaferViewport } from '@/components/scene/WaferViewport';
import { PhotoLayer } from '@/components/visual/PhotoLayer';
import { useApiHealth } from '@/hooks/useApiHealth';
import { useModels, useSelectedModel } from '@/hooks/useModels';
import { listBatchRuns, getBatchByDataset } from '@/api/ml';
import { useDataset } from '@/features/dataset/DatasetContext';
import type { BatchRunListItem } from '@/types/ml';
import styles from './OverviewPage.module.css';

export default function OverviewPage() {
  const navigate = useNavigate();
  const { state: apiHealth } = useApiHealth();
  const { state: modelsState } = useModels();
  const { model } = useSelectedModel(modelsState.status === 'ready' ? modelsState.data : null);
  const { setBatchResult } = useDataset();

  const [batches, setBatches] = useState<BatchRunListItem[]>([]);
  const [loadingBatches, setLoadingBatches] = useState(true);

  useEffect(() => {
    let active = true;
    listBatchRuns()
      .then((data) => {
        if (active) setBatches(data);
      })
      .catch(() => {
        if (active) setBatches([]);
      })
      .finally(() => {
        if (active) setLoadingBatches(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const totalSamples = batches.reduce((sum, b) => sum + b.sampleCount, 0);
  const totalFailures = batches.reduce((sum, b) => sum + b.failCount, 0);
  const isHealthy = apiHealth.kind === 'online';
  const dbStatus = apiHealth.kind === 'online' ? apiHealth.health.database : null;
  const failureShare = totalSamples > 0 ? `${((totalFailures / totalSamples) * 100).toFixed(1)}%` : null;
  const lastEvaluated = model?.evaluatedAt ? new Date(model.evaluatedAt).toLocaleDateString() : null;
  const sensorCount = model?.features.length ?? null;

  const explore = () => {
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    document.getElementById('platform')?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
  };

  const handleOpenBatch = async (batch: BatchRunListItem) => {
    try {
      const res = await getBatchByDataset(batch.datasetName, batch.modelVersion);
      setBatchResult(res);
      navigate('/results');
    } catch {
      navigate('/history');
    }
  };

  return (
    <div className={styles.root}>
      <section className={styles.hero} aria-labelledby="overview-title">
        <PhotoLayer id="die-closeup" position="50% 40%" variant="hero" eager />
        <div className={styles.heroGrid} aria-hidden="true" />
        <div className={styles.waferStage} aria-label="Interactive 3D reference wafer">
          <WaferViewport />
        </div>
        <div className={styles.heroCopy}>
          <div className={styles.eyebrow}>
            <span className={styles.rule} aria-hidden="true" />
            <span>YieldGuard AI</span>
            <Badge variant={isHealthy ? 'ok' : apiHealth.kind === 'offline' ? 'crit' : 'idle'}>
              {isHealthy ? 'API online' : apiHealth.kind === 'offline' ? 'API offline' : 'Checking API'}
            </Badge>
          </div>
          <h1 id="overview-title" className={styles.title}>Predict semiconductor failures before they impact production.</h1>
          <p className={styles.lead}>
            An intelligent semiconductor analytics platform that transforms manufacturing sensor data into actionable failure-risk insights.
          </p>
          <div className={styles.actions}>
            <Link to="/analyze" className={styles.primaryBtn}>
              Open Workspace
              <ArrowRight size={15} aria-hidden="true" />
            </Link>
            <button type="button" className={styles.secondaryBtn} onClick={explore}>
              Explore Platform
            </button>
          </div>
        </div>
      </section>

      <section className={`${styles.status} yg-glass`} aria-label="Operational status">
        <div className={styles.statusItem}>
          <span className={styles.statusLabel}><ShieldCheck size={14} aria-hidden="true" /> System</span>
          <strong className={styles.statusValue}>{isHealthy ? 'Connected' : apiHealth.kind === 'offline' ? 'Offline' : 'Checking'}</strong>
          <span className={styles.statusNote}>{dbStatus ? `Database ${dbStatus}` : 'Database status unavailable'}</span>
        </div>
        <div className={styles.statusItem}>
          <span className={styles.statusLabel}><Cpu size={14} aria-hidden="true" /> Selected model</span>
          <strong className={styles.statusValue}>{model ? model.label.replace(' (selected)', '') : '—'}</strong>
          <span className={`${styles.statusNote} mono`}>
            {model ? `Threshold ${model.threshold.toFixed(4)}${sensorCount ? ` · ${sensorCount} features` : ''}` : 'No model registered'}
          </span>
        </div>
        <div className={styles.statusItem}>
          <span className={styles.statusLabel}><Database size={14} aria-hidden="true" /> Samples scored</span>
          <strong className={`${styles.statusValue} mono`}>{loadingBatches ? '—' : totalSamples.toLocaleString()}</strong>
          <span className={styles.statusNote}>
            {loadingBatches ? 'Loading' : `${batches.length} ${batches.length === 1 ? 'analysis' : 'analyses'}${failureShare ? ` · ${totalFailures} flagged (${failureShare})` : ''}`}
          </span>
        </div>
        <div className={styles.statusItem}>
          <span className={styles.statusLabel}><FlaskConical size={14} aria-hidden="true" /> Latest evaluation</span>
          <strong className={`${styles.statusValue} mono`}>{lastEvaluated ?? '—'}</strong>
          <span className={styles.statusNote}>{model?.metrics ? 'Metrics on Model Performance' : 'Not recorded for this model'}</span>
        </div>
      </section>

      <section className={styles.section} aria-labelledby="recent-title">
        <div className={styles.sectionHead}>
          <h2 id="recent-title" className={styles.sectionTitle}><Layers size={16} aria-hidden="true" /> Recent analyses</h2>
          {batches.length > 0 && <Link to="/history" className={styles.textLink}>View all history →</Link>}
        </div>
        <div className={styles.tableWrap}>
          {loadingBatches ? (
            <div className={styles.emptyState} role="status">Loading analysis records…</div>
          ) : batches.length === 0 ? (
            <div className={styles.emptyState}>
              <CheckCircle2 size={28} aria-hidden="true" />
              <strong>No analyses recorded yet</strong>
              <p>Upload a sensor dataset on the Analyze page to score samples and review failure risk.</p>
              <Link to="/analyze" className={styles.primaryBtn}>Analyze a dataset</Link>
            </div>
          ) : (
            <table className={styles.table}>
              <thead>
                <tr>
                  <th scope="col">Dataset</th>
                  <th scope="col">Analyzed</th>
                  <th scope="col">Model</th>
                  <th scope="col" className={styles.num}>Samples</th>
                  <th scope="col">Predicted failures</th>
                  <th scope="col">High risk</th>
                  <th scope="col"><span className="visually-hidden">Action</span></th>
                </tr>
              </thead>
              <tbody>
                {batches.slice(0, 5).map((b, idx) => (
                  <tr key={`${b.datasetName}-${idx}`}>
                    <td className={`${styles.strong} mono`}>{b.datasetName}</td>
                    <td className={`${styles.muted} mono`}>{new Date(b.createdAt).toLocaleString()}</td>
                    <td className="mono">{b.modelVersion}</td>
                    <td className={`${styles.num} mono`}>{b.sampleCount}</td>
                    <td><Badge variant={b.failCount > 0 ? 'crit' : 'ok'}>{b.failCount}</Badge></td>
                    <td><Badge variant={b.highRiskCount > 0 ? 'warn' : 'idle'}>{b.highRiskCount}</Badge></td>
                    <td><Button variant="ghost" onClick={() => handleOpenBatch(b)}>Open results →</Button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>

      <section id="platform" className={styles.section} aria-labelledby="platform-title" tabIndex={-1}>
        <div className={styles.sectionHead}>
          <h2 id="platform-title" className={styles.sectionTitle}><Boxes size={16} aria-hidden="true" /> Platform</h2>
        </div>
        <div className={styles.platform}>
          <Link to="/analyze" className={styles.tile}>
            <PhotoLayer id="die-closeup" position="30% 40%" variant="ambient" />
            <ScanSearch size={18} aria-hidden="true" />
            <h3>Dataset analysis</h3>
            <p>Upload a sensor CSV, validate it against the model schema and score every sample.</p>
          </Link>
          <Link to="/results" className={styles.tile}>
            <PhotoLayer id="wafer-inspection" position="55% 55%" variant="ambient" />
            <LineChart size={18} aria-hidden="true" />
            <h3>Failure prediction</h3>
            <p>Per-sample risk scores, risk distribution and the sensors driving each prediction.</p>
          </Link>
          <Link to="/performance" className={styles.tile}>
            <PhotoLayer id="die-closeup" position="80% 65%" variant="ambient" />
            <Cpu size={18} aria-hidden="true" />
            <h3>Model evaluation</h3>
            <p>Hold-out metrics, confusion matrix and curves, compared across registered models.</p>
          </Link>
        </div>
      </section>
    </div>
  );
}
