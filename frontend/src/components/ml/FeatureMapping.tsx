import { useMemo, useState } from 'react';
import { Button, Callout, ConfirmDialog, Pagination, StatusIndicator } from '@/components/ui';
import { useDataset } from '@/features/dataset/DatasetContext';
import { mappingStatus, positionalMap, sensorNames } from '@/features/dataset/mapping';
import type { ModelVersion } from '@/types/ml';
import wf from './Workflow.module.css';
import styles from './FeatureMapping.module.css';

const PAGE = 8;

/** Shows exactly how dataset columns map to the model's expected features, and lets the user change it explicitly. */
export function FeatureMapping({ model }: { model: ModelVersion }) {
  const { dataset: ds, mappingFor, setMapping, replaceMapping } = useDataset();
  const [page, setPage] = useState(1);
  const [confirming, setConfirming] = useState(false);
  const map = mappingFor(model);
  const status = useMemo(() => (ds ? mappingStatus(model.features, map, ds) : null), [ds, model.features, map]);
  if (!ds || !status) return null;

  if (model.features.length === 0) {
    return <Callout tone="warn" title="Feature list unavailable">This model version does not list the features it expects, so dataset columns cannot be matched safely.</Callout>;
  }

  const unmapped = status.unmappedFeatures;
  const pageItems = unmapped.slice((page - 1) * PAGE, page * PAGE);
  const canPosition = positionalMap(model.features, ds) !== null;
  const options = status.unusedColumns;

  return (
    <div className={wf.stack}>
      <div className={wf.rowBetween}>
        <StatusIndicator status={status.complete ? 'ok' : 'warn'} label={status.complete ? `All ${model.features.length} features mapped` : `${status.mapped} of ${model.features.length} features mapped`} />
        <p className={wf.faint}>{ds.sensorIdx.length} sensor columns in file · {status.unusedColumns.length} not used by this model</p>
      </div>

      {status.duplicates.length > 0 ? (
        <Callout tone="crit" title="A column is mapped to more than one feature" alert>Each model feature needs its own column. Duplicated: <span className="mono">{status.duplicates.slice(0, 5).join(', ')}</span>.</Callout>
      ) : null}

      {!status.complete ? (
        <>
          <Callout tone="warn" title="Columns do not match the model's feature names">
            <p>{unmapped.length} required feature{unmapped.length === 1 ? ' has' : 's have'} no matching column. Predictions are blocked until every feature is mapped. Choose a column for each below{canPosition ? ', or map by column order if you know both lists are in the same order.' : '.'}</p>
          </Callout>
          <div className={wf.row}>
            <Button disabled={!canPosition} onClick={() => setConfirming(true)}>Map by column order</Button>
            <Button variant="ghost" onClick={() => replaceMapping(model, {})}>Clear custom mapping</Button>
            {!canPosition ? <span className={wf.faint}>Column order mapping needs exactly {model.features.length} sensor columns; the file has {sensorNames(ds).length}.</span> : null}
          </div>
          <ul className={styles.list} aria-label="Unmapped features">
            {pageItems.map((f) => (
              <li key={f} className={styles.item}>
                <span className="mono">{f}</span>
                <select className={styles.select} aria-label={`Column for feature ${f}`} value="" onChange={(e) => setMapping(model, f, e.target.value || null)}>
                  <option value="">Not mapped</option>
                  {options.slice(0, 2000).map((c) => (<option key={c} value={c}>{c}</option>))}
                </select>
              </li>
            ))}
          </ul>
          <Pagination page={page} pageSize={PAGE} total={unmapped.length} onPageChange={setPage} noun="unmapped features" />
        </>
      ) : (
        <p className={wf.muted}>Mapped by exact name or by your choices. Missing cell values are sent as missing; the model's preprocessing ({model.preprocessing[0] ?? 'not described'}) handles them.</p>
      )}

      <ConfirmDialog
        open={confirming}
        title="Map by column order?"
        description={`This assigns the file's ${model.features.length} sensor columns to the model's ${model.features.length} features in order, first to first. Only continue if both lists are in the same order. A wrong order gives meaningless predictions without any error.`}
        confirmLabel="Map by order"
        onCancel={() => setConfirming(false)}
        onConfirm={() => { const m = positionalMap(model.features, ds); if (m) replaceMapping(model, m); setConfirming(false); }}
      />
    </div>
  );
}
