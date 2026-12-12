import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Archive,
  Database,
  Download,
  Layers,
  Search,
  X,
} from 'lucide-react';
import { Badge, Button } from '@/components/ui';
import { useDataset } from '@/features/dataset/DatasetContext';
import { getBatchByDataset, listBatchRuns, listPredictions } from '@/api/ml';
import type { BatchRunListItem, PredictionRecord } from '@/types/ml';
import styles from './HistoryPage.module.css';

export default function HistoryPage() {
  const navigate = useNavigate();
  const { setBatchResult } = useDataset();
  const [tab, setTab] = useState<'batches' | 'samples'>('batches');

  // Batches state
  const [batches, setBatches] = useState<BatchRunListItem[]>([]);
  const [loadingBatches, setLoadingBatches] = useState(true);

  // Samples state
  const [samples, setSamples] = useState<PredictionRecord[]>([]);
  const [samplesTotal, setSamplesTotal] = useState(0);
  const [samplesPage, setSamplesPage] = useState(1);
  const [loadingSamples, setLoadingSamples] = useState(false);
  const [search, setSearch] = useState('');
  const [outcomeFilter, setOutcomeFilter] = useState<'all' | 'fail' | 'pass'>('all');

  // Fetch batches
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

  // Fetch samples
  useEffect(() => {
    if (tab !== 'samples') return;
    let active = true;
    setLoadingSamples(true);
    listPredictions({
      q: search,
      outcome: outcomeFilter,
      model: 'all',
      from: '',
      to: '',
      page: samplesPage,
      pageSize: 15,
    })
      .then((res) => {
        if (active) {
          setSamples(res.items);
          setSamplesTotal(res.total);
        }
      })
      .catch(() => {
        if (active) {
          setSamples([]);
          setSamplesTotal(0);
        }
      })
      .finally(() => {
        if (active) setLoadingSamples(false);
      });
    return () => {
      active = false;
    };
  }, [tab, samplesPage, search, outcomeFilter]);

  const handleOpenBatch = async (b: BatchRunListItem) => {
    try {
      const res = await getBatchByDataset(b.datasetName, b.modelVersion);
      setBatchResult(res);
      navigate('/results');
    } catch {
      // Stay on page
    }
  };

  const exportBatchesCSV = () => {
    if (!batches.length) return;
    const headers = ['Dataset Name', 'Analyzed At', 'Model Version', 'Total Samples', 'Failures Flagged', 'Pass Count', 'High Risk Count'];
    const rows = batches.map((b) => [
      b.datasetName,
      b.createdAt,
      b.modelVersion,
      b.sampleCount,
      b.failCount,
      b.passCount,
      b.highRiskCount,
    ]);
    const csvContent = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', 'yieldguard_batch_history.csv');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const filteredBatches = batches.filter((b) =>
    !search || b.datasetName.toLowerCase().includes(search.toLowerCase()) || b.modelVersion.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className={styles.root}>
      {/* Header */}
      <header className={styles.header}>
        <div className={styles.titleArea}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--yg-space-2)' }}>
            <Badge variant="ok">PERSISTENCE ACTIVE</Badge>
            <span style={{ color: 'var(--yg-text-muted)', fontSize: 'var(--yg-text-xs)', fontFamily: 'var(--yg-font-mono)' }}>
              POSTGRESQL / SQLITE AUDIT TRAIL
            </span>
          </div>
          <h1 className={styles.title}>Manufacturing Analysis History</h1>
          <p className={styles.subtitle}>
            Historical record of all manufacturing datasets, batches, and predictions evaluated by YieldGuard AI.
          </p>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--yg-space-3)' }}>
          <Button variant="secondary" onClick={exportBatchesCSV}>
            <Download size={15} />
            Export History CSV
          </Button>
        </div>
      </header>

      {/* Tab Navigation */}
      <div className={styles.tabBar}>
        <button
          type="button"
          className={`${styles.tabBtn} ${tab === 'batches' ? styles.tabBtnActive : ''}`}
          onClick={() => { setTab('batches'); setSearch(''); }}
        >
          <Layers size={15} />
          Batch Analyses ({batches.length})
        </button>
        <button
          type="button"
          className={`${styles.tabBtn} ${tab === 'samples' ? styles.tabBtnActive : ''}`}
          onClick={() => { setTab('samples'); setSearch(''); }}
        >
          <Archive size={15} />
          Sample Predictions Log
        </button>
      </div>

      {/* Main Content Area */}
      <section className={styles.card}>
        {/* Filter Bar */}
        <div className={styles.filterBar}>
          <div className={styles.searchBox}>
            <Search size={14} color="var(--yg-text-muted)" />
            <input
              type="text"
              placeholder={tab === 'batches' ? 'Search dataset or model...' : 'Search sample ID or dataset...'}
              className={styles.searchInput}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            {search && (
              <button
                type="button"
                onClick={() => setSearch('')}
                style={{ background: 'transparent', border: 0, color: 'var(--yg-text-muted)', cursor: 'pointer' }}
              >
                <X size={12} />
              </button>
            )}
          </div>

          {tab === 'samples' && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--yg-space-2)' }}>
              <span style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)' }}>Outcome:</span>
              <button
                type="button"
                className={`${styles.tabBtn} ${outcomeFilter === 'all' ? styles.tabBtnActive : ''}`}
                style={{ padding: '0.25rem 0.6rem', fontSize: 'var(--yg-text-xs)' }}
                onClick={() => setOutcomeFilter('all')}
              >
                All
              </button>
              <button
                type="button"
                className={`${styles.tabBtn} ${outcomeFilter === 'fail' ? styles.tabBtnActive : ''}`}
                style={{ padding: '0.25rem 0.6rem', fontSize: 'var(--yg-text-xs)' }}
                onClick={() => setOutcomeFilter('fail')}
              >
                Failures
              </button>
              <button
                type="button"
                className={`${styles.tabBtn} ${outcomeFilter === 'pass' ? styles.tabBtnActive : ''}`}
                style={{ padding: '0.25rem 0.6rem', fontSize: 'var(--yg-text-xs)' }}
                onClick={() => setOutcomeFilter('pass')}
              >
                Passes
              </button>
            </div>
          )}
        </div>

        {/* Tab 1: Batch Analyses */}
        {tab === 'batches' && (
          <div className={styles.tableWrap}>
            {loadingBatches ? (
              <div className={styles.emptyState}>Loading batch history...</div>
            ) : filteredBatches.length === 0 ? (
              <div className={styles.emptyState}>
                <Database size={32} color="var(--yg-text-faint)" />
                <div style={{ fontWeight: 600, color: 'var(--yg-text)' }}>No batch analyses found</div>
                <p style={{ margin: 0, fontSize: 'var(--yg-text-sm)', maxWidth: '42ch' }}>
                  Analyze a dataset on the Analyze page to store and inspect historical runs here.
                </p>
                <Button variant="primary" onClick={() => navigate('/analyze')} style={{ marginTop: 'var(--yg-space-2)' }}>
                  Analyze New Dataset
                </Button>
              </div>
            ) : (
              <table className={styles.table}>
                <thead>
                  <tr>
                    <th>Dataset Name</th>
                    <th>Analysis Date</th>
                    <th>Model Version</th>
                    <th>Samples Analyzed</th>
                    <th>Predicted Failures</th>
                    <th>High Risk Count</th>
                    <th>Yield Rate</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredBatches.map((b, idx) => {
                    const yieldRate = b.sampleCount > 0 ? ((b.passCount / b.sampleCount) * 100).toFixed(1) : '100.0';
                    return (
                      <tr key={`${b.datasetName}-${idx}`}>
                        <td style={{ fontWeight: 600, fontFamily: 'var(--yg-font-mono)' }}>{b.datasetName}</td>
                        <td style={{ color: 'var(--yg-text-muted)' }}>{new Date(b.createdAt).toLocaleString()}</td>
                        <td style={{ fontFamily: 'var(--yg-font-mono)', fontSize: 'var(--yg-text-xs)' }}>{b.modelVersion}</td>
                        <td style={{ fontFamily: 'var(--yg-font-mono)' }}>{b.sampleCount.toLocaleString()}</td>
                        <td>
                          <Badge variant={b.failCount > 0 ? 'crit' : 'ok'}>
                            {b.failCount} {b.failCount === 1 ? 'failure' : 'failures'}
                          </Badge>
                        </td>
                        <td>
                          <Badge variant={b.highRiskCount > 0 ? 'warn' : 'idle'}>
                            {b.highRiskCount} high risk
                          </Badge>
                        </td>
                        <td style={{ fontFamily: 'var(--yg-font-mono)', color: 'var(--yg-ok)', fontWeight: 600 }}>
                          {yieldRate}%
                        </td>
                        <td>
                          <Button
                            variant="primary"
                            onClick={() => handleOpenBatch(b)}
                            style={{ fontSize: 'var(--yg-text-xs)', padding: '0.35rem 0.8rem' }}
                          >
                            Reopen Results →
                          </Button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        )}

        {/* Tab 2: Sample Predictions Log */}
        {tab === 'samples' && (
          <div className={styles.tableWrap}>
            {loadingSamples ? (
              <div className={styles.emptyState}>Loading sample predictions...</div>
            ) : samples.length === 0 ? (
              <div className={styles.emptyState}>
                <div style={{ fontWeight: 600, color: 'var(--yg-text)' }}>No sample predictions found</div>
              </div>
            ) : (
              <>
                <table className={styles.table}>
                  <thead>
                    <tr>
                      <th>Sample ID</th>
                      <th>Dataset</th>
                      <th>Analyzed At</th>
                      <th>Predicted Outcome</th>
                      <th>Model Score</th>
                      <th>Threshold</th>
                      <th>Missing Count</th>
                    </tr>
                  </thead>
                  <tbody>
                    {samples.map((s) => (
                      <tr key={s.id}>
                        <td style={{ fontWeight: 600, fontFamily: 'var(--yg-font-mono)' }}>{s.sampleId}</td>
                        <td style={{ color: 'var(--yg-text-muted)' }}>{s.datasetName}</td>
                        <td style={{ color: 'var(--yg-text-muted)', fontSize: 'var(--yg-text-xs)' }}>
                          {new Date(s.createdAt).toLocaleString()}
                        </td>
                        <td>
                          <Badge variant={s.predictedClass === 'fail' ? 'crit' : 'ok'}>
                            {s.predictedClass.toUpperCase()}
                          </Badge>
                        </td>
                        <td style={{ fontFamily: 'var(--yg-font-mono)', fontWeight: 600 }}>
                          {s.probability !== null ? s.probability.toFixed(4) : 'N/A'}
                        </td>
                        <td style={{ fontFamily: 'var(--yg-font-mono)', color: 'var(--yg-text-muted)' }}>
                          {s.threshold.toFixed(4)}
                        </td>
                        <td style={{ fontFamily: 'var(--yg-font-mono)', color: 'var(--yg-text-faint)' }}>
                          {s.missingCount ?? 0}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>

                {/* Pagination */}
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: 'var(--yg-space-3) var(--yg-space-4)', background: 'var(--yg-raised)', borderTop: 'var(--yg-border)' }}>
                  <span style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)', fontFamily: 'var(--yg-font-mono)' }}>
                    Total {samplesTotal} predictions recorded
                  </span>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--yg-space-2)' }}>
                    <Button
                      variant="secondary"
                      disabled={samplesPage <= 1}
                      onClick={() => setSamplesPage(samplesPage - 1)}
                      style={{ fontSize: 'var(--yg-text-xs)', padding: '0.25rem 0.6rem' }}
                    >
                      Previous
                    </Button>
                    <span style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)' }}>
                      Page {samplesPage} of {Math.max(1, Math.ceil(samplesTotal / 15))}
                    </span>
                    <Button
                      variant="secondary"
                      disabled={samplesPage >= Math.ceil(samplesTotal / 15)}
                      onClick={() => setSamplesPage(samplesPage + 1)}
                      style={{ fontSize: 'var(--yg-text-xs)', padding: '0.25rem 0.6rem' }}
                    >
                      Next
                    </Button>
                  </div>
                </div>
              </>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
