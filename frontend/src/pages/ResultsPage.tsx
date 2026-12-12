import { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowUpDown,
  CheckCircle2,
  Download,
  Filter,
  Printer,
  Search,
  X,
} from 'lucide-react';
import { Badge, Button } from '@/components/ui';
import { ModelStatusBadge } from '@/components/ml/ModelStatusBadge';
import { useDataset } from '@/features/dataset/DatasetContext';
import { getBatchByDataset, listBatchRuns } from '@/api/ml';
import type { PredictionRecord } from '@/types/ml';
import styles from './ResultsPage.module.css';

export default function ResultsPage() {
  const { batchResult, setBatchResult } = useDataset();
  const [loading, setLoading] = useState(!batchResult);
  const [selectedSample, setSelectedSample] = useState<PredictionRecord | null>(null);

  // Filters & sorting
  const [search, setSearch] = useState('');
  const [outcomeFilter, setOutcomeFilter] = useState<'all' | 'fail' | 'pass'>('all');
  const [riskFilter, setRiskFilter] = useState<'all' | 'high_risk'>('all');
  const [sortField, setSortField] = useState<'sampleId' | 'probability'>('probability');
  const [sortAsc, setSortAsc] = useState(false);
  const [page, setPage] = useState(1);
  const pageSize = 15;

  // Auto-load most recent batch if none in context
  useEffect(() => {
    if (batchResult) {
      setLoading(false);
      return;
    }
    let active = true;
    listBatchRuns()
      .then(async (runs) => {
        if (!active || runs.length === 0) return;
        const latest = runs[0]!;
        const res = await getBatchByDataset(latest.datasetName, latest.modelVersion);
        if (active) setBatchResult(res);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [batchResult, setBatchResult]);

  const predictions = batchResult?.predictions ?? [];
  const summary = batchResult?.summary;
  const batchModelStatus = predictions[0]?.modelStatus ?? null;

  // Filtered & sorted predictions
  const filtered = useMemo(() => {
    return predictions.filter((p) => {
      if (search && !p.sampleId.toLowerCase().includes(search.toLowerCase())) return false;
      if (outcomeFilter !== 'all' && p.predictedClass !== outcomeFilter) return false;
      if (riskFilter === 'high_risk') {
        const r = p.riskLevel || '';
        if (r !== 'high' && r !== 'critical' && r !== 'elevated') return false;
      }
      return true;
    });
  }, [predictions, search, outcomeFilter, riskFilter]);

  const sorted = useMemo(() => {
    return [...filtered].sort((a, b) => {
      if (sortField === 'probability') {
        const pa = a.probability ?? 0;
        const pb = b.probability ?? 0;
        return sortAsc ? pa - pb : pb - pa;
      }
      return sortAsc
        ? a.sampleId.localeCompare(b.sampleId)
        : b.sampleId.localeCompare(a.sampleId);
    });
  }, [filtered, sortField, sortAsc]);

  const totalPages = Math.max(1, Math.ceil(sorted.length / pageSize));
  const paginated = sorted.slice((page - 1) * pageSize, page * pageSize);

  const toggleSort = (field: 'sampleId' | 'probability') => {
    if (sortField === field) setSortAsc(!sortAsc);
    else {
      setSortField(field);
      setSortAsc(false);
    }
    setPage(1);
  };

  const exportCSV = () => {
    if (!predictions.length) return;
    const headers = ['Sample ID', 'Predicted Outcome', 'Risk Level', 'Model Score', 'Threshold', 'Dataset', 'Analyzed At'];
    const rows = predictions.map((p) => [
      p.sampleId,
      p.predictedClass.toUpperCase(),
      p.riskLevel || 'N/A',
      p.probability !== null ? p.probability.toFixed(6) : '',
      p.threshold.toFixed(6),
      p.datasetName,
      p.createdAt,
    ]);
    const csvContent = [headers.join(','), ...rows.map((r) => r.join(','))].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `${summary?.datasetName || 'yieldguard'}_analysis_results.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  if (loading) {
    return (
      <div className={styles.root}>
        <div className={styles.emptyState}>Loading batch predictions...</div>
      </div>
    );
  }

  if (!batchResult) {
    return (
      <div className={styles.root}>
        <div className={styles.emptyState}>
          <AlertTriangle size={36} color="var(--yg-warn)" />
          <h2 style={{ color: 'var(--yg-text)', margin: 0 }}>No Analysis Results Available</h2>
          <p style={{ maxWidth: '44ch', fontSize: 'var(--yg-text-sm)' }}>
            Upload and analyze a manufacturing dataset to generate batch failure predictions and inspect wafer risk.
          </p>
          <Link to="/analyze" style={{ textDecoration: 'none' }}>
            <Button variant="primary">Analyze Manufacturing Data</Button>
          </Link>
        </div>
      </div>
    );
  }

  const failRate = summary && summary.processedSamples > 0
    ? (summary.failCount / summary.processedSamples) * 100
    : 0;

  return (
    <div className={styles.root}>
      {/* Header */}
      <header className={styles.header}>
        <div className={styles.titleArea}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--yg-space-2)', flexWrap: 'wrap' }}>
            <Badge variant="ok">BATCH COMPLETED</Badge>
            {batchModelStatus ? <ModelStatusBadge status={batchModelStatus} /> : null}
            <span style={{ color: 'var(--yg-text-muted)', fontSize: 'var(--yg-text-xs)', fontFamily: 'var(--yg-font-mono)' }}>
              {summary?.datasetName} • MODEL {summary?.modelVersion}
            </span>
          </div>
          <h1 className={styles.title}>Manufacturing Prediction Results</h1>
          <p className={styles.subtitle}>
            Evaluated {summary?.processedSamples} manufacturing samples. Click any row to examine influential sensor factors and inspection recommendations.
          </p>
        </div>

        <div className={styles.headerActions}>
          <Button variant="secondary" onClick={() => window.print()} title="Print or export PDF report">
            <Printer size={15} />
            Print Report
          </Button>
          <Button variant="primary" onClick={exportCSV}>
            <Download size={15} />
            Export Results CSV
          </Button>
        </div>
      </header>

      {/* Summary KPI Cards */}
      <section className={styles.summaryGrid}>
        <div className={styles.summaryCard}>
          <span className={styles.summaryLabel}>Total Analyzed</span>
          <span className={styles.summaryValue}>{summary?.processedSamples.toLocaleString()}</span>
          <span className={styles.summarySub}>100% evaluated</span>
        </div>

        <div className={styles.summaryCard}>
          <span className={styles.summaryLabel}>Predicted PASS</span>
          <span className={styles.summaryValue} style={{ color: 'var(--yg-ok)' }}>
            {summary?.passCount.toLocaleString()}
          </span>
          <span className={styles.summarySub}>
            {summary ? ((summary.passCount / summary.processedSamples) * 100).toFixed(1) : 0}% yield rate
          </span>
        </div>

        <div className={styles.summaryCard}>
          <span className={styles.summaryLabel}>Predicted FAIL</span>
          <span className={styles.summaryValue} style={{ color: summary?.failCount ? 'var(--yg-crit)' : 'var(--yg-ok)' }}>
            {summary?.failCount.toLocaleString()}
          </span>
          <span className={styles.summarySub}>{failRate.toFixed(1)}% anomaly rate</span>
        </div>

        <div className={styles.summaryCard}>
          <span className={styles.summaryLabel}>High Risk Samples</span>
          <span className={styles.summaryValue} style={{ color: 'var(--yg-warn)' }}>
            {summary?.highRiskCount.toLocaleString()}
          </span>
          <span className={styles.summarySub}>Elevated / critical</span>
        </div>

        <div className={styles.summaryCard}>
          <span className={styles.summaryLabel}>Operating Threshold</span>
          <span className={styles.summaryValue} style={{ fontSize: 'var(--yg-text-lg)' }}>
            {summary?.threshold.toFixed(4)}
          </span>
          <span className={styles.summarySub}>Cost-optimal boundary</span>
        </div>
      </section>

      {/* Results Table Section */}
      <section className={styles.tableSection}>
        {/* Filter Bar */}
        <div className={styles.filterBar}>
          <div className={styles.searchBox}>
            <Search size={14} color="var(--yg-text-muted)" />
            <input
              type="text"
              placeholder="Search sample ID..."
              className={styles.searchInput}
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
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

          <div className={styles.filterGroup}>
            <span style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)', display: 'flex', alignItems: 'center', gap: 4 }}>
              <Filter size={12} /> Outcome:
            </span>
            <button
              type="button"
              className={`${styles.filterBtn} ${outcomeFilter === 'all' ? styles.filterBtnActive : ''}`}
              onClick={() => { setOutcomeFilter('all'); setPage(1); }}
            >
              All ({predictions.length})
            </button>
            <button
              type="button"
              className={`${styles.filterBtn} ${outcomeFilter === 'fail' ? styles.filterBtnActive : ''}`}
              onClick={() => { setOutcomeFilter('fail'); setPage(1); }}
            >
              Fail ({summary?.failCount})
            </button>
            <button
              type="button"
              className={`${styles.filterBtn} ${outcomeFilter === 'pass' ? styles.filterBtnActive : ''}`}
              onClick={() => { setOutcomeFilter('pass'); setPage(1); }}
            >
              Pass ({summary?.passCount})
            </button>

            <span style={{ width: 1, height: 16, background: 'var(--yg-line-strong)', margin: '0 4px' }} />

            <button
              type="button"
              className={`${styles.filterBtn} ${riskFilter === 'high_risk' ? styles.filterBtnActive : ''}`}
              onClick={() => { setRiskFilter(riskFilter === 'high_risk' ? 'all' : 'high_risk'); setPage(1); }}
            >
              High Risk Only ({summary?.highRiskCount})
            </button>
          </div>
        </div>

        {/* Table */}
        <div className={styles.tableWrap}>
          <table className={styles.table}>
            <thead>
              <tr>
                <th className={styles.sortable} onClick={() => toggleSort('sampleId')}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                    Sample ID <ArrowUpDown size={12} />
                  </div>
                </th>
                <th>Predicted Outcome</th>
                <th>Risk Category</th>
                <th className={styles.sortable} onClick={() => toggleSort('probability')}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                    Model Score <ArrowUpDown size={12} />
                  </div>
                </th>
                <th>Threshold</th>
                <th>Analysis Status</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {paginated.length === 0 ? (
                <tr>
                  <td colSpan={7} style={{ textAlign: 'center', padding: 'var(--yg-space-6)', color: 'var(--yg-text-muted)' }}>
                    No samples matched the filter criteria.
                  </td>
                </tr>
              ) : (
                paginated.map((sample) => {
                  const isFail = sample.predictedClass === 'fail';
                  const isSelected = selectedSample?.id === sample.id;
                  const risk = sample.riskLevel || (isFail ? 'high' : 'low');

                  return (
                    <tr
                      key={sample.id}
                      className={`${styles.rowClickable} ${isSelected ? styles.rowSelected : ''}`}
                      onClick={() => setSelectedSample(sample)}
                    >
                      <td style={{ fontWeight: 600, fontFamily: 'var(--yg-font-mono)' }}>
                        {sample.sampleId}
                      </td>
                      <td>
                        <Badge variant={isFail ? 'crit' : 'ok'}>
                          {isFail ? 'FAIL' : 'PASS'}
                        </Badge>
                      </td>
                      <td>
                        <Badge
                          variant={
                            risk === 'critical'
                              ? 'crit'
                              : risk === 'high'
                              ? 'warn'
                              : risk === 'elevated'
                              ? 'info'
                              : 'idle'
                          }
                        >
                          {risk.toUpperCase()}
                        </Badge>
                      </td>
                      <td style={{ fontFamily: 'var(--yg-font-mono)', fontWeight: 600 }}>
                        {sample.probability !== null ? sample.probability.toFixed(4) : 'N/A'}
                      </td>
                      <td style={{ fontFamily: 'var(--yg-font-mono)', color: 'var(--yg-text-muted)' }}>
                        {sample.threshold.toFixed(4)}
                      </td>
                      <td>
                        <span style={{ color: 'var(--yg-ok)', fontSize: 'var(--yg-text-xs)', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                          <CheckCircle2 size={13} /> Evaluated
                        </span>
                      </td>
                      <td>
                        <Button
                          variant="ghost"
                          onClick={(e) => {
                            e.stopPropagation();
                            setSelectedSample(sample);
                          }}
                          style={{ fontSize: 'var(--yg-text-xs)' }}
                        >
                          Inspect Details →
                        </Button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: 'var(--yg-space-3) var(--yg-space-4)', background: 'var(--yg-raised)', borderTop: 'var(--yg-border)' }}>
          <span style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)', fontFamily: 'var(--yg-font-mono)' }}>
            Showing {Math.min(sorted.length, (page - 1) * pageSize + 1)}–{Math.min(sorted.length, page * pageSize)} of {sorted.length} samples
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--yg-space-2)' }}>
            <Button
              variant="secondary"
              disabled={page <= 1}
              onClick={() => setPage(page - 1)}
              style={{ fontSize: 'var(--yg-text-xs)', padding: '0.25rem 0.6rem' }}
            >
              Previous
            </Button>
            <span style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)' }}>
              Page {page} of {totalPages}
            </span>
            <Button
              variant="secondary"
              disabled={page >= totalPages}
              onClick={() => setPage(page + 1)}
              style={{ fontSize: 'var(--yg-text-xs)', padding: '0.25rem 0.6rem' }}
            >
              Next
            </Button>
          </div>
        </div>
      </section>

      {/* Sample Detail Drawer */}
      {selectedSample && (
        <div className={styles.drawerOverlay} onClick={() => setSelectedSample(null)}>
          <div className={styles.drawer} onClick={(e) => e.stopPropagation()}>
            <div className={styles.drawerHeader}>
              <div>
                <span style={{ color: 'var(--yg-text-muted)', fontSize: 'var(--yg-text-xs)', textTransform: 'uppercase' }}>
                  SAMPLE DETAIL INSPECTION
                </span>
                <h2 className={styles.drawerTitle}>{selectedSample.sampleId}</h2>
              </div>
              <Button variant="ghost" onClick={() => setSelectedSample(null)}>
                <X size={18} />
              </Button>
            </div>

            {/* Prediction Status Card */}
            <div className={styles.drawerSection}>
              <h3 className={styles.drawerSectionTitle}>Classification & Risk</h3>
              <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--yg-space-3)', flexWrap: 'wrap' }}>
                <Badge variant={selectedSample.predictedClass === 'fail' ? 'crit' : 'ok'}>
                  PREDICTED {selectedSample.predictedClass.toUpperCase()}
                </Badge>
                {selectedSample.modelStatus ? <ModelStatusBadge status={selectedSample.modelStatus} /> : null}
                <Badge
                  variant={
                    selectedSample.riskLevel === 'critical'
                      ? 'crit'
                      : selectedSample.riskLevel === 'high'
                      ? 'warn'
                      : selectedSample.riskLevel === 'elevated'
                      ? 'info'
                      : 'idle'
                  }
                >
                  RISK: {(selectedSample.riskLevel || 'LOW').toUpperCase()}
                </Badge>
              </div>
            </div>

            {/* Score vs Threshold Gauge */}
            <div className={styles.drawerSection}>
              <h3 className={styles.drawerSectionTitle}>Model Score vs Decision Threshold</h3>
              <div className={styles.scoreGauge}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 'var(--yg-text-xs)', fontFamily: 'var(--yg-font-mono)' }}>
                  <span>Score: {selectedSample.probability?.toFixed(4) ?? '0.0000'}</span>
                  <span>Threshold: {selectedSample.threshold.toFixed(4)}</span>
                </div>
                <div className={styles.gaugeBar}>
                  <div
                    className={styles.gaugeFill}
                    style={{
                      width: `${Math.min(100, ((selectedSample.probability ?? 0) / (selectedSample.threshold * 2)) * 100)}%`,
                      background: selectedSample.predictedClass === 'fail' ? 'var(--yg-crit)' : 'var(--yg-ok)',
                    }}
                  />
                  <div className={styles.gaugeMarker} style={{ left: '50%' }} title="Decision Threshold" />
                </div>
                <span style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-faint)' }}>
                  Scores at or above threshold ({selectedSample.threshold.toFixed(4)}) trigger failure alarms.
                </span>
              </div>
            </div>

            {/* Suggested Action */}
            <div className={styles.drawerSection}>
              <h3 className={styles.drawerSectionTitle}>Suggested Inspection Action</h3>
              <div className={styles.actionRecommendation}>
                {selectedSample.predictedClass === 'fail' ? (
                  <>
                    <strong>High Priority Metrology Review:</strong> This sample exceeds the failure threshold.
                    Isolate wafer for physical acoustic microscopy and cross-sectional defect metrology before proceeding to lithography.
                  </>
                ) : selectedSample.riskLevel === 'elevated' ? (
                  <>
                    <strong>Elevated Drift Advisory:</strong> Sensor channel values approach the threshold line.
                    Flag wafer for inline electrical test monitoring and verify sensor cluster calibration.
                  </>
                ) : (
                  <>
                    <strong>Normal Clearance:</strong> Readings fall well within acceptable tolerance bands.
                    Release sample to standard manufacturing progression.
                  </>
                )}
              </div>
            </div>

            {/* Top Influencing Features (SHAP) */}
            <div className={styles.drawerSection}>
              <h3 className={styles.drawerSectionTitle}>
                Key Influential Sensor Factors {selectedSample.contributions?.length ? `(Top ${selectedSample.contributions.length})` : ''}
              </h3>
              {selectedSample.contributions && selectedSample.contributions.length > 0 ? (
                <div className={styles.contributionsList}>
                  {selectedSample.contributions.map((c, idx) => (
                    <div key={idx} className={styles.contributionItem}>
                      <div>
                        <strong style={{ color: 'var(--yg-text)' }}>{c.feature}</strong>
                        <div style={{ color: 'var(--yg-text-muted)', fontSize: '0.7rem' }}>
                          Sensor value: {c.value !== null ? c.value.toFixed(4) : 'NaN'}
                        </div>
                      </div>
                      <span
                        style={{
                          color: c.contribution > 0 ? 'var(--yg-crit)' : 'var(--yg-ok)',
                          fontWeight: 600,
                        }}
                      >
                        {c.contribution > 0 ? `+${c.contribution.toFixed(4)} (Push to Fail)` : `${c.contribution.toFixed(4)} (Push to Pass)`}
                      </span>
                    </div>
                  ))}
                </div>
              ) : selectedSample.modelStatus === 'experimental' || selectedSample.explanationNote?.toLowerCase().includes('unavailable') ? (
                <div style={{ color: 'var(--yg-text-muted)', fontSize: 'var(--yg-text-xs)' }}>
                  Feature-level explanations are unavailable for this experimental model.
                </div>
              ) : (
                <div style={{ color: 'var(--yg-text-muted)', fontSize: 'var(--yg-text-xs)' }}>
                  No feature-level contributions were recorded for this sample.
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
