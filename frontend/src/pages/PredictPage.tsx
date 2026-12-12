import { PageHeader } from '@/components/layout';
import { DatasetSummary } from '@/components/ml/DatasetSummary';
import { DatasetUpload } from '@/components/ml/DatasetUpload';
import { FeatureMapping } from '@/components/ml/FeatureMapping';
import { ServerValidation } from '@/components/ml/ServerValidation';
import { PredictionPanel } from '@/components/ml/PredictionPanel';
import { SamplePreviewTable } from '@/components/ml/SamplePreviewTable';
import { ChartPanel, EmptyState } from '@/components/ui';
import { getRoute } from '@/config/routes';
import { useDataset } from '@/features/dataset/DatasetContext';
import { useModels, useSelectedModel } from '@/hooks/useModels';
import styles from './PredictPage.module.css';

export default function PredictPage() {
  const route = getRoute('predict');
  const { dataset } = useDataset();
  const { state: models, reload } = useModels();
  const { model, select } = useSelectedModel(models.status === 'ready' ? models.data : null);

  return (
    <>
      <PageHeader title={route.title} summary="Upload a dataset, choose one sample, and run a failure-risk analysis with a registered model." />
      <div className={styles.layout}>
        <div className={styles.main}>
          <ChartPanel title="1. Dataset" description="Upload a CSV and check what is in it.">
            <div className={styles.stack}>
              <DatasetUpload />
              <DatasetSummary />
              {model ? <ServerValidation model={model} /> : null}
            </div>
          </ChartPanel>

          <ChartPanel title="2. Sample" description="Match columns to the model's features, then pick one row.">
            {dataset ? (
              <div className={styles.stack}>
                {model ? <FeatureMapping model={model} /> : null}
                <SamplePreviewTable model={model} />
              </div>
            ) : (
              <EmptyState title="No dataset loaded" description="Upload a CSV in step 1 to preview its rows and select a sample." />
            )}
          </ChartPanel>
        </div>

        <aside className={styles.side} aria-label="Prediction">
          <ChartPanel title="3. Analysis" description="Model, selected sample, and result.">
            <PredictionPanel models={models} model={model} onSelectVersion={select} onReloadModels={reload} />
          </ChartPanel>
        </aside>
      </div>
    </>
  );
}
