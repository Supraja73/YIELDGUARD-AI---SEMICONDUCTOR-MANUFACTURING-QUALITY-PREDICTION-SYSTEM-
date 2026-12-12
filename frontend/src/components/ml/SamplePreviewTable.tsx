import { useState } from 'react';
import { Badge, Button, Pagination } from '@/components/ui';
import { useDataset } from '@/features/dataset/DatasetContext';
import { mappingStatus, rowEligibility } from '@/features/dataset/mapping';
import type { ModelVersion } from '@/types/ml';
import { formatSig } from '@/utils/format';
import { cn } from '@/utils/cn';
import wf from './Workflow.module.css';
import styles from './SamplePreviewTable.module.css';

const PAGE_SIZE = 10;

export function SamplePreviewTable({ model }: { model: ModelVersion | null }) {
  const { dataset: ds, selectedRow, selectRow, mappingFor } = useDataset();
  const [page, setPage] = useState(1);
  const [jump, setJump] = useState('');
  if (!ds) return null;

  const map = mappingFor(model);
  const mappingComplete = model ? mappingStatus(model.features, map, ds).complete : false;
  const start = (page - 1) * PAGE_SIZE;
  const rows = Array.from({ length: Math.min(PAGE_SIZE, ds.rowCount - start) }, (_, i) => start + i);

  const eligibilityOf = (row: number) => {
    if (!model) return { eligible: false, reason: 'No model available', missingFraction: null };
    if (!mappingComplete) return { eligible: false, reason: 'Complete the feature mapping first', missingFraction: null };
    return rowEligibility(ds, row, model, map);
  };

  const goto = () => {
    const n = Number(jump);
    if (Number.isInteger(n) && n >= 1 && n <= ds.rowCount) setPage(Math.ceil(n / PAGE_SIZE));
  };

  return (
    <div className={wf.stack}>
      <form className={wf.row} onSubmit={(e) => { e.preventDefault(); goto(); }}>
        <label className={wf.faint} htmlFor="goto-row">Go to row</label>
        <input id="goto-row" className={wf.input} inputMode="numeric" value={jump} onChange={(e) => setJump(e.target.value)} placeholder={`1–${ds.rowCount}`} />
        <Button type="submit" disabled={!jump}>Go</Button>
        {selectedRow !== null ? <Button variant="ghost" onClick={() => selectRow(null)}>Clear selection</Button> : null}
      </form>
      <div className={styles.wrap}>
        <div className={styles.scroll} tabIndex={0} role="region" aria-label="Dataset preview, scrollable horizontally">
          <table className={styles.table}>
            <caption className="visually-hidden">Dataset rows. Select one row to analyze.</caption>
            <thead>
              <tr>
                <th scope="col" className={styles.stickySel}><span className="visually-hidden">Select</span></th>
                <th scope="col" className={styles.stickyNum}>Row</th>
                <th scope="col">Eligible</th>
                {ds.columns.map((c) => (<th key={c.name} scope="col" className={cn('mono', c.kind === 'target' && styles.target)}>{c.name}</th>))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const el = eligibilityOf(r);
                const selected = selectedRow === r;
                return (
                  <tr key={r} className={cn(selected && styles.selected)} onClick={() => selectRow(r)}>
                    <td className={styles.stickySel}>
                      <input type="radio" name="sample-row" checked={selected} onChange={() => selectRow(r)} aria-label={`Select row ${r + 1}${el.eligible ? '' : `, not eligible: ${el.reason}`}`} />
                    </td>
                    <td className={cn('mono', styles.stickyNum)}>{r + 1}</td>
                    <td>{model ? (el.eligible ? <Badge tone="ok">Eligible</Badge> : <span title={el.reason ?? undefined}><Badge tone="warn">Not eligible</Badge></span>) : <span className={wf.faint}>—</span>}</td>
                    {ds.columns.map((c, ci) => {
                      if (c.kind === 'sensor') {
                        const v = ds.values[ci]![r]!;
                        return <td key={c.name} className={cn('mono', Number.isNaN(v) && styles.missing)}>{Number.isNaN(v) ? 'missing' : formatSig(v)}</td>;
                      }
                      return <td key={c.name} className="mono">{ds.text[ci]![r]}</td>;
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <Pagination page={page} pageSize={PAGE_SIZE} total={ds.rowCount} onPageChange={setPage} />
      </div>
      <p className={wf.faint}>Eligibility is judged against the selected model: the feature mapping must be complete and the share of missing feature values must not exceed the model's limit.</p>
    </div>
  );
}
