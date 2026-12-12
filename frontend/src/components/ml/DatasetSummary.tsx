import { Badge, Callout, Metric } from '@/components/ui';
import { useDataset } from '@/features/dataset/DatasetContext';
import { formatPercent } from '@/utils/format';
import wf from './Workflow.module.css';

/** What is actually in the uploaded file. Every number is computed from it. */
export function DatasetSummary() {
  const { dataset: ds, stats } = useDataset();
  if (!ds || !stats) return null;

  const all = [...stats.values()];
  const constant = all.filter((s) => s.constant).length;
  const mostlyMissing = all.filter((s) => s.missingFraction > 0.5).length;
  const empty = all.filter((s) => s.n === 0).length;
  const metaCols = ds.columns.filter((c) => c.kind === 'metadata').length;

  return (
    <div className={wf.stack}>
      <div className={wf.rowBetween}>
        <p className={wf.muted}><span className="mono">{ds.fileName}</span> · {(ds.sizeBytes / 1048576).toFixed(2)} MB · delimiter <span className="mono">{ds.delimiter === '\t' ? 'tab' : ds.delimiter}</span></p>
        {ds.target ? <Badge tone="ok">Labels available</Badge> : <Badge>No labels</Badge>}
      </div>
      <dl className={wf.metrics}>
        <Metric label="Rows" value={ds.rowCount.toLocaleString()} />
        <Metric label="Columns" value={ds.columns.length.toLocaleString()} hint={`${ds.sensorIdx.length.toLocaleString()} sensor${metaCols ? `, ${metaCols} metadata` : ''}${ds.target ? ', 1 label' : ''}`} />
        <Metric label="Missing values" value={ds.missingCells.toLocaleString()} hint={`${formatPercent(ds.sensorCells ? ds.missingCells / ds.sensorCells : 0)} of sensor cells`} status={ds.missingCells > 0 ? 'warn' : undefined} />
        <Metric
          label="Target"
          value={ds.target ? `${ds.target.failCount.toLocaleString()} fail` : 'Not available'}
          hint={ds.target ? `${ds.target.passCount.toLocaleString()} pass${ds.target.failCount + ds.target.passCount < ds.rowCount ? `, ${(ds.rowCount - ds.target.failCount - ds.target.passCount).toLocaleString()} unlabelled` : ''} in "${ds.target.column}"` : 'No usable label column'}
        />
      </dl>
      {ds.targetNote ? <Callout tone="warn" title="Label column not used">{ds.targetNote}</Callout> : null}
      <Callout title="Data quality notes">
        <p>
          {constant} constant sensor{constant === 1 ? '' : 's'}, {mostlyMissing} with more than 50% missing values{empty ? ` (${empty} entirely empty)` : ''}. These are reported, not removed. The model's own preprocessing decides how to treat them.
        </p>
        {ds.target ? <p>Labels in your file describe your rows. They are shown for reference and are never treated as a prediction.</p> : null}
      </Callout>
    </div>
  );
}
