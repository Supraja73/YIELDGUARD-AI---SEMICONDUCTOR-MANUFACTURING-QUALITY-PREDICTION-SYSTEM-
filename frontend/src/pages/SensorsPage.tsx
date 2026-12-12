import { useMemo, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip as RTooltip, XAxis, YAxis } from 'recharts';
import { getReference } from '@/api/ml';
import { ApiError } from '@/api/client';
import { PageHeader } from '@/components/layout';
import wf from '@/components/ml/Workflow.module.css';
import { AccessibleChart, Badge, ButtonLink, Callout, ChartPanel, EmptyState, FilterControls, Metric, Pagination } from '@/components/ui';
import { AXIS_PROPS, CHART, ChartTooltip } from '@/components/ui/chartTheme';
import { getRoute } from '@/config/routes';
import { useDemoMode } from '@/demo/demoMode';
import { useDataset } from '@/features/dataset/DatasetContext';
import { binIndex, histogram, histogramOnEdges, pearson, percentileRank } from '@/features/dataset/stats';
import { useApiResource } from '@/hooks/useApiResource';
import { useModels, useSelectedModel } from '@/hooks/useModels';
import { formatPercent, formatSig } from '@/utils/format';
import styles from './SensorsPage.module.css';

const PAGE = 10;
const FILTERS = [
  { value: 'all', label: 'All sensors' }, { value: 'missing', label: 'Has missing values' }, { value: 'mostly', label: 'More than 50% missing' },
  { value: 'constant', label: 'Constant (zero variance)' }, { value: 'complete', label: 'Complete' },
];
const SORTS = [{ value: 'order', label: 'File order' }, { value: 'name', label: 'Name' }, { value: 'missing', label: 'Most missing' }, { value: 'variance', label: 'Highest variance' }];

export default function SensorsPage() {
  const route = getRoute('sensors');
  const demo = useDemoMode();
  const { dataset: ds, stats, selectedRow, mappingFor } = useDataset();
  const { state: models } = useModels();
  const { model } = useSelectedModel(models.status === 'ready' ? models.data : null);

  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState('all');
  const [sort, setSort] = useState('order');
  const [page, setPage] = useState(1);
  const [pickedCol, setPickedCol] = useState<number | null>(null);
  const [partner, setPartner] = useState<number | null>(null);

  const header = <PageHeader title={route.title} summary={route.summary} />;
  const col = pickedCol ?? ds?.sensorIdx[0] ?? null;
  const colName = ds && col !== null ? ds.columns[col]!.name : null;
  const map = mappingFor(model);
  const mappedFeature = model && colName ? model.features.find((f) => map[f] === colName) : undefined;
  const { state: ref } = useApiResource(
    (s) => (model && mappedFeature ? getReference(mappedFeature, model.version, s) : Promise.reject(new ApiError('No mapped feature.', 404))),
    [model?.version, mappedFeature, demo],
  );

  const rows = useMemo(() => {
    if (!ds || !stats) return [];
    const needle = search.trim().toLowerCase();
    let r = ds.sensorIdx.map((i) => ({ idx: i, name: ds.columns[i]!.name, s: stats.get(i)! }));
    if (needle) r = r.filter((x) => x.name.toLowerCase().includes(needle));
    r = r.filter((x) => filter === 'all' || (filter === 'missing' && x.s.missing > 0) || (filter === 'mostly' && x.s.missingFraction > 0.5) || (filter === 'constant' && x.s.constant) || (filter === 'complete' && x.s.missing === 0));
    if (sort === 'name') r = [...r].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    if (sort === 'missing') r = [...r].sort((a, b) => b.s.missingFraction - a.s.missingFraction);
    if (sort === 'variance') r = [...r].sort((a, b) => (b.s.variance ?? -1) - (a.s.variance ?? -1));
    return r;
  }, [ds, stats, search, filter, sort]);

  const missingBins = useMemo(() => {
    if (!stats) return [];
    const labels = ['0%', '≤10%', '≤20%', '≤30%', '≤40%', '≤50%', '≤60%', '≤70%', '≤80%', '≤90%', '≤100%'];
    const counts = new Array<number>(11).fill(0);
    stats.forEach((s) => { counts[s.missing === 0 ? 0 : Math.min(10, Math.ceil(s.missingFraction * 10))]!++; });
    return labels.map((label, i) => ({ label, sensors: counts[i]! }));
  }, [stats]);

  const detail = useMemo(() => {
    if (!ds || col === null) return null;
    const v = ds.values[col]!;
    const refData = ref.status === 'ready' ? ref.data : null;
    const own = histogram(v, 24);
    const edges = refData ? refData.edges : own?.edges ?? [];
    if (edges.length < 2) return null;
    const counts = histogramOnEdges(v, edges);
    const nOwn = counts.reduce((a, b) => a + b, 0) || 1;
    const nRef = refData ? refData.counts.reduce((a, b) => a + b, 0) || 1 : 1;
    const data = counts.map((c, i) => ({ label: formatSig(((edges[i] ?? 0) + (edges[i + 1] ?? 0)) / 2), uploaded: c / nOwn, reference: refData ? (refData.counts[i] ?? 0) / nRef : undefined }));
    const sample = selectedRow !== null ? v[selectedRow]! : NaN;
    const sampleBin = !Number.isNaN(sample) ? data[binIndex(edges, sample)]?.label ?? null : null;
    return { data, sample, sampleBin, pct: !Number.isNaN(sample) ? percentileRank(v, sample) : null, refData };
  }, [ds, col, ref, selectedRow]);

  const correlations = useMemo(() => {
    if (!ds || col === null) return [];
    const a = ds.values[col]!;
    const out: Array<{ idx: number; name: string; r: number; n: number }> = [];
    for (const j of ds.sensorIdx) {
      if (j === col) continue;
      const p = pearson(a, ds.values[j]!);
      if (p && p.n >= 10) out.push({ idx: j, name: ds.columns[j]!.name, r: p.r, n: p.n });
    }
    return out.sort((x, y) => Math.abs(y.r) - Math.abs(x.r)).slice(0, 10);
  }, [ds, col]);

  const scatter = useMemo(() => {
    if (!ds || col === null) return [];
    const pIdx = partner ?? correlations[0]?.idx ?? null;
    if (pIdx === null) return [];
    const a = ds.values[col]!, b = ds.values[pIdx]!;
    const pts: Array<{ x: number; y: number }> = [];
    const step = Math.max(1, Math.floor(ds.rowCount / 1500));
    for (let i = 0; i < ds.rowCount; i += step) if (!Number.isNaN(a[i]!) && !Number.isNaN(b[i]!)) pts.push({ x: a[i]!, y: b[i]! });
    return pts;
  }, [ds, col, partner, correlations]);

  if (!ds || !stats) {
    return (
      <>
        {header}
        <ChartPanel title="Sensor analysis" empty={{ title: 'No dataset loaded', description: 'Sensor statistics, distributions, and correlations are computed from a CSV you upload. Nothing is shown until there is data to analyze.' }} />
        <div style={{ marginTop: 'var(--yg-space-4)' }}><ButtonLink to="/predict" variant="primary">Upload a dataset</ButtonLink></div>
      </>
    );
  }

  const all = [...stats.values()];
  const totalMissing = ds.sensorCells ? ds.missingCells / ds.sensorCells : 0;
  const pageRows = rows.slice((page - 1) * PAGE, page * PAGE);
  const cur = col !== null ? stats.get(col) : undefined;
  const partnerIdx = partner ?? correlations[0]?.idx ?? null;
  const partnerName = partnerIdx !== null ? ds.columns[partnerIdx]!.name : null;
  const partnerCorr = correlations.find((c) => c.idx === partnerIdx);
  const z = detail?.refData && detail.refData.std > 0 && !Number.isNaN(detail.sample) ? (detail.sample - detail.refData.mean) / detail.refData.std : null;

  return (
    <>
      {header}
      <div className={wf.stack} style={{ gap: 'var(--yg-space-5)' }}>
        <Callout title="Reading sensor analysis">
          <p>Sensor names are the generic identifiers from your file. No physical meaning is assigned to them here; only the dataset's own documentation can supply one. Correlation measures how two columns move together in this file. It does not show that one causes the other.</p>
        </Callout>

        <dl className={wf.metrics}>
          <Metric label="Sensors" value={ds.sensorIdx.length.toLocaleString()} hint={`${ds.rowCount.toLocaleString()} rows in ${ds.fileName}`} />
          <Metric label="Missing cells" value={formatPercent(totalMissing)} hint={`${ds.missingCells.toLocaleString()} of ${ds.sensorCells.toLocaleString()}`} status={totalMissing > 0 ? 'warn' : undefined} />
          <Metric label="Constant sensors" value={all.filter((s) => s.constant).length.toLocaleString()} hint="Zero variance among present values" />
          <Metric label="Over 50% missing" value={all.filter((s) => s.missingFraction > 0.5).length.toLocaleString()} hint="Sensors" />
        </dl>

        <ChartPanel title="Missing-value analysis" description="How many sensors fall in each range of missing values">
          <AccessibleChart
            height={220}
            summary={`Bar chart of ${all.length} sensors grouped by share of missing values. ${missingBins.filter((b) => b.sensors > 0).map((b) => `${b.sensors} sensors at ${b.label}`).join(', ')}.`}
            table={{ caption: 'Sensors by missing share', headers: ['Missing share', 'Sensors'], rows: missingBins.map((b) => [b.label, b.sensors]) }}
          >
            <ResponsiveContainer>
              <BarChart data={missingBins} margin={{ left: 0, right: 8, top: 8, bottom: 4 }}>
                <CartesianGrid stroke={CHART.grid} strokeDasharray="2 4" vertical={false} />
                <XAxis dataKey="label" {...AXIS_PROPS} />
                <YAxis allowDecimals={false} {...AXIS_PROPS} width={36} />
                <RTooltip cursor={{ fill: 'rgb(255 255 255 / 0.04)' }} content={<ChartTooltip format={(v) => String(v)} />} />
                <Bar dataKey="sensors" name="Sensors" fill={CHART.teal} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </AccessibleChart>
        </ChartPanel>

        <div className={styles.cols}>
          <ChartPanel title="Sensor summary" description={`${rows.length.toLocaleString()} of ${ds.sensorIdx.length.toLocaleString()} sensors`}>
            <div className={wf.stack}>
              <FilterControls
                search={{ label: 'Search sensor names', value: search, placeholder: 'Search sensors', onChange: (v) => { setSearch(v); setPage(1); } }}
                selects={[
                  { id: 'f', label: 'Show', value: filter, options: FILTERS, onChange: (v) => { setFilter(v); setPage(1); } },
                  { id: 's', label: 'Sort', value: sort, options: SORTS, onChange: (v) => { setSort(v); setPage(1); } },
                ]}
              />
              <div className={styles.tableWrap} tabIndex={0} role="region" aria-label="Sensor summary table, scrollable">
                <table className={styles.table}>
                  <caption className="visually-hidden">Per-sensor summary statistics</caption>
                  <thead><tr><th scope="col">Sensor</th><th scope="col">Missing</th><th scope="col">Mean</th><th scope="col">Std dev</th><th scope="col">Variance</th><th scope="col">Min</th><th scope="col">Max</th>{selectedRow !== null ? <th scope="col">Row {selectedRow + 1}</th> : null}</tr></thead>
                  <tbody>
                    {pageRows.map((r) => (
                      <tr key={r.idx} className={r.idx === col ? styles.active : undefined}>
                        <td><button type="button" className={styles.link} aria-pressed={r.idx === col} onClick={() => { setPickedCol(r.idx); setPartner(null); }}>{r.name}</button>{r.s.constant ? <> <Badge>constant</Badge></> : null}</td>
                        <td className="mono">{formatPercent(r.s.missingFraction, 1)}</td>
                        <td className="mono">{formatSig(r.s.mean)}</td><td className="mono">{formatSig(r.s.std)}</td><td className="mono">{formatSig(r.s.variance)}</td>
                        <td className="mono">{formatSig(r.s.min)}</td><td className="mono">{formatSig(r.s.max)}</td>
                        {selectedRow !== null ? <td className="mono">{Number.isNaN(ds.values[r.idx]![selectedRow]!) ? 'missing' : formatSig(ds.values[r.idx]![selectedRow])}</td> : null}
                      </tr>
                    ))}
                  </tbody>
                </table>
                {rows.length === 0 ? <EmptyState title="No sensors match" description="Change the search or the filter." /> : null}
              </div>
              <Pagination page={page} pageSize={PAGE} total={rows.length} onPageChange={setPage} noun="sensors" />
              {selectedRow === null ? <p className={wf.faint}>Select a row on the Predict page to see that sample's value for every sensor here.</p> : null}
            </div>
          </ChartPanel>

          <ChartPanel title={colName ? `Distribution: ${colName}` : 'Distribution'} description={cur ? `${cur.n.toLocaleString()} values, ${cur.missing.toLocaleString()} missing` : undefined}>
            {detail && cur ? (
              <div className={wf.stack}>
                <AccessibleChart
                  height={230}
                  legend={[{ label: 'Uploaded file', swatch: 'teal' }, ...(detail.refData ? [{ label: 'Training reference', swatch: 'blue' as const }] : []), ...(detail.sampleBin ? [{ label: `Row ${selectedRow! + 1}`, swatch: 'warn' as const }] : [])]}
                  summary={`Histogram of ${colName} across ${cur.n} values, ranging from ${formatSig(cur.min)} to ${formatSig(cur.max)} with mean ${formatSig(cur.mean)}.${detail.pct !== null ? ` The selected sample is at the ${(detail.pct * 100).toFixed(0)}th percentile of the uploaded data.` : ''}`}
                  table={{ caption: 'Histogram bins', headers: ['Bin centre', 'Uploaded share', ...(detail.refData ? ['Reference share'] : [])], rows: detail.data.map((d) => [d.label, d.uploaded.toFixed(4), ...(detail.refData ? [(d.reference ?? 0).toFixed(4)] : [])]) }}
                >
                  <ResponsiveContainer>
                    <BarChart data={detail.data} margin={{ left: 0, right: 8, top: 8, bottom: 4 }} barGap={0}>
                      <CartesianGrid stroke={CHART.grid} strokeDasharray="2 4" vertical={false} />
                      <XAxis dataKey="label" interval="preserveStartEnd" {...AXIS_PROPS} />
                      <YAxis tickFormatter={(v: number) => `${Math.round(v * 100)}%`} {...AXIS_PROPS} width={40} />
                      {detail.sampleBin ? <ReferenceLine x={detail.sampleBin} stroke={CHART.warn} strokeWidth={2} /> : null}
                      <RTooltip cursor={{ fill: 'rgb(255 255 255 / 0.04)' }} content={<ChartTooltip format={(v) => `${(v * 100).toFixed(1)}%`} labelFormat={(l) => `Near ${l}`} />} />
                      <Bar dataKey="uploaded" name="Uploaded file" fill={CHART.teal} isAnimationActive={false} />
                      {detail.refData ? <Bar dataKey="reference" name="Training reference" fill={CHART.blue} fillOpacity={0.55} isAnimationActive={false} /> : null}
                    </BarChart>
                  </ResponsiveContainer>
                </AccessibleChart>
                <dl className={wf.kv}>
                  <dt>Mean / std dev</dt><dd>{formatSig(cur.mean)} / {formatSig(cur.std)}</dd>
                  <dt>Range</dt><dd>{formatSig(cur.min)} to {formatSig(cur.max)}</dd>
                  {selectedRow !== null ? <><dt>Row {selectedRow + 1} value</dt><dd>{Number.isNaN(detail.sample) ? 'missing' : formatSig(detail.sample)}</dd></> : null}
                  {detail.pct !== null ? <><dt>Percentile in uploaded file</dt><dd>{(detail.pct * 100).toFixed(0)}</dd></> : null}
                  {z !== null ? <><dt>Versus training reference</dt><dd>{z >= 0 ? '+' : ''}{z.toFixed(2)} std dev</dd></> : null}
                </dl>
                {ref.status === 'ready' ? <p className={wf.faint}>Reference: <span className="mono">{ref.data.datasetId}</span>, {ref.data.n.toLocaleString()} samples. Uploaded values outside the reference range are counted in the end bins.</p>
                  : !mappedFeature ? <p className={wf.faint}>This column is not mapped to a feature of the selected model, so no training reference applies.</p>
                  : ref.status === 'loading' ? <p className={wf.faint}>Loading training reference…</p>
                  : <p className={wf.faint}>Training reference unavailable. Expected <code>GET /api/sensors/{'{name}'}/reference</code>. Showing the uploaded file only.</p>}
              </div>
            ) : <EmptyState title="No values to plot" description="This sensor has no present values." />}
          </ChartPanel>
        </div>

        <ChartPanel title="Correlation explorer" description={colName ? `Columns most correlated with ${colName} in this file` : undefined}>
          {correlations.length === 0 ? <EmptyState title="No correlations available" description="The selected sensor is constant, mostly missing, or has too few rows overlapping with other sensors." /> : (
            <div className={styles.corr}>
              <ul className={styles.corrList} aria-label="Most correlated sensors">
                {correlations.map((c) => (
                  <li key={c.idx}>
                    <button type="button" className={styles.corrItem} aria-pressed={c.idx === partnerIdx} onClick={() => setPartner(c.idx)}>
                      <span className="mono">{c.name}</span>
                      <span className={styles.bar} aria-hidden="true"><span style={{ width: `${Math.abs(c.r) * 100}%`, background: c.r >= 0 ? CHART.teal : CHART.crit }} /></span>
                      <span className="mono">{c.r >= 0 ? '+' : ''}{c.r.toFixed(2)}</span>
                    </button>
                  </li>
                ))}
              </ul>
              <div className={wf.stack}>
                <AccessibleChart
                  height={250}
                  summary={`Scatter plot of ${colName} against ${partnerName}, ${scatter.length} points. Pearson correlation ${partnerCorr ? partnerCorr.r.toFixed(2) : 'unavailable'} over ${partnerCorr?.n ?? 0} rows with both values.`}
                >
                  <ResponsiveContainer>
                    <ScatterChart margin={{ left: 0, right: 12, top: 8, bottom: 20 }}>
                      <CartesianGrid stroke={CHART.grid} strokeDasharray="2 4" />
                      <XAxis type="number" dataKey="x" name={colName ?? 'x'} domain={['dataMin', 'dataMax']} tickFormatter={(v: number) => formatSig(v)} {...AXIS_PROPS} label={{ value: colName ?? '', position: 'insideBottom', offset: -10, fill: CHART.muted, fontSize: 11 }} />
                      <YAxis type="number" dataKey="y" name={partnerName ?? 'y'} domain={['dataMin', 'dataMax']} tickFormatter={(v: number) => formatSig(v)} {...AXIS_PROPS} width={52} />
                      <RTooltip cursor={{ strokeDasharray: '3 3' }} content={<ChartTooltip format={(v) => formatSig(v)} />} />
                      <Scatter data={scatter} fill={CHART.teal} fillOpacity={0.55} isAnimationActive={false} />
                    </ScatterChart>
                  </ResponsiveContainer>
                </AccessibleChart>
                <p className={wf.faint}>Pearson r = {partnerCorr ? partnerCorr.r.toFixed(3) : '—'} over {partnerCorr?.n.toLocaleString() ?? 0} rows where both values are present{scatter.length < (partnerCorr?.n ?? 0) ? `; plot shows an evenly spaced sample of ${scatter.length.toLocaleString()}` : ''}. A strong correlation does not mean either sensor affects the other.</p>
              </div>
            </div>
          )}
        </ChartPanel>
      </div>
    </>
  );
}
