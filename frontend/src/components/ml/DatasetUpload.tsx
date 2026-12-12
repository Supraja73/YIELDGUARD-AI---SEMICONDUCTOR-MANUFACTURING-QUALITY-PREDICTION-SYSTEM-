import { useRef, useState, type DragEvent } from 'react';
import { FileUp, RotateCcw } from 'lucide-react';
import { Button, Callout } from '@/components/ui';
import { useDataset } from '@/features/dataset/DatasetContext';
import { LIMITS } from '@/features/dataset/parseDataset';
import { cn } from '@/utils/cn';
import styles from './DatasetUpload.module.css';
import wf from './Workflow.module.css';

export function DatasetUpload() {
  const { status, dataset, error, loadFile, reset } = useDataset();
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const busy = status === 'parsing';

  const take = (file: File | undefined) => { if (file && !busy) void loadFile(file); };
  const onDrop = (e: DragEvent) => { e.preventDefault(); setOver(false); take(e.dataTransfer.files[0]); };
  const clear = () => { reset(); if (input.current) input.current.value = ''; };

  return (
    <div className={wf.stack}>
      <Callout title="About SECOM and its many sensor columns">
        <p>SECOM-style data has hundreds of generic sensor columns. You do not type these values in. Upload the file and the columns are matched to the model's expected features by exact name. If the names differ, you map them yourself in the next step. Nothing is reordered or filled in without being shown to you.</p>
        <p>The original SECOM files are space-separated with no header. Convert them to a CSV with a header row first; an optional label column named <code>label</code> or <code>target</code> (values -1, 0, 1, pass, fail) lets you see which rows have known outcomes.</p>
      </Callout>

      <div
        className={cn(styles.drop, over && styles.over, busy && styles.busy)}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
      >
        <FileUp size={22} aria-hidden="true" className={styles.icon} />
        <p className={styles.title}>{busy ? 'Reading and validating the file…' : dataset ? 'Replace the dataset' : 'Drop a CSV file here'}</p>
        <p className={wf.faint}>.csv, up to {LIMITS.maxBytes / 1048576} MB, {LIMITS.maxRows.toLocaleString()} rows, {LIMITS.maxColumns.toLocaleString()} columns. Header row required. The file stays in your browser; only the sample you choose is sent for analysis.</p>
        <div className={wf.row}>
          <input ref={input} id="dataset-file" type="file" accept=".csv,text/csv" className="visually-hidden" disabled={busy} onChange={(e) => take(e.target.files?.[0])} />
          <label htmlFor="dataset-file" className={cn(styles.pick, busy && styles.disabled)}>Choose CSV file</label>
          {dataset || error ? <Button variant="ghost" icon={<RotateCcw size={14} />} onClick={clear} disabled={busy}>Reset upload</Button> : null}
        </div>
      </div>

      {error ? <Callout tone="crit" title="This file cannot be used" alert>{error}</Callout> : null}
    </div>
  );
}
