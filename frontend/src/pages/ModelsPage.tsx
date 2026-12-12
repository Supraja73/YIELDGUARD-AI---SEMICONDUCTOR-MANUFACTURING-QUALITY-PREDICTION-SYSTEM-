import { useAllModels, useSelectedModel } from '@/hooks/useModels';
import { PageHeader } from '@/components/layout';
import { ModelStatusBadge } from '@/components/ml/ModelStatusBadge';
import wf from '@/components/ml/Workflow.module.css';
import { Badge, ChartPanel, DataTable, ErrorState, Skeleton } from '@/components/ui';
import { getRoute } from '@/config/routes';
import type { TableColumn } from '@/types';
import type { ModelVersion } from '@/types/ml';
import styles from './ModelsPage.module.css';

function formatModelType(family: string): string {
  switch (family) {
    case 'random_forest':
      return 'Random Forest';
    case 'hist_gradient_boosting':
      return 'Gradient Boosting';
    case 'logistic_regression':
      return 'Logistic Regression';
    case 'baseline':
      return 'Class Prior Baseline';
    case 'mlp':
      return 'Neural Network (MLP)';
    default:
      return family.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  }
}

function getModelPurpose(family: string): string {
  switch (family) {
    case 'random_forest':
      return 'Ensemble of decision trees tuned for imbalanced defect classification.';
    case 'hist_gradient_boosting':
      return 'Histogram-binned gradient boosting for non-linear sensor patterns.';
    case 'logistic_regression':
      return 'Linear classifier providing a fast, regularized baseline.';
    case 'baseline':
      return 'Class-prior reference establishing empirical detection baselines.';
    case 'mlp':
      return 'Multi-layer perceptron neural network for deep representation.';
    default:
      return 'Supervised classification model for semiconductor defect detection.';
  }
}

export default function ModelsPage() {
  const route = getRoute('models');
  const {
    data: allModels,
    loading: modelsLoading,
    error: modelsError,
    reload,
  } = useAllModels();
  const { model: selected, select } = useSelectedModel(allModels);

  if (modelsLoading && !allModels?.length) {
    return (
      <>
        <PageHeader title={route.title} summary={route.summary} />
        <Skeleton height="16rem" label="Loading models" />
      </>
    );
  }

  if (modelsError && !allModels?.length) {
    return (
      <>
        <PageHeader title={route.title} summary={route.summary} />
        <ErrorState
          title="Models could not be loaded"
          description={modelsError}
          onRetry={reload}
        />
      </>
    );
  }

  const models = allModels ?? [];

  const columns: TableColumn<ModelVersion>[] = [
    {
      key: 'model',
      header: 'Model Name',
      render: (m) => (
        <div className={styles.modelCell}>
          <span className={styles.modelName}>{m.label}</span>
          {m.status === 'active' && <Badge tone="ok">Active</Badge>}
          {m.selectedFinal && <Badge tone="info">Final Candidate</Badge>}
        </div>
      ),
    },
    {
      key: 'type',
      header: 'Type',
      render: (m) => <span>{formatModelType(m.family)}</span>,
    },
    {
      key: 'status',
      header: 'Status',
      render: (m) => <ModelStatusBadge status={m.status} />,
    },
    {
      key: 'purpose',
      header: 'Purpose',
      render: (m) => (
        <span style={{ color: 'var(--yg-text-muted)', fontSize: 'var(--yg-text-xs)' }}>
          {getModelPurpose(m.family)}
        </span>
      ),
    },
    {
      key: 'prAuc',
      header: 'PR-AUC',
      mono: true,
      align: 'right',
      render: (m) => (m.metrics?.prAuc != null ? m.metrics.prAuc.toFixed(3) : 'N/A'),
    },
    {
      key: 'recall',
      header: 'Recall',
      mono: true,
      align: 'right',
      render: (m) =>
        m.metrics?.recall != null ? `${(m.metrics.recall * 100).toFixed(1)}%` : 'N/A',
    },
    {
      key: 'action',
      header: 'Select',
      align: 'right',
      render: (m) =>
        selected?.version === m.version ? (
          <Badge tone="ok">Selected</Badge>
        ) : (
          <button
            type="button"
            className={styles.selectBtn}
            onClick={() => select(m.version)}
          >
            Select
          </button>
        ),
    },
  ];

  return (
    <>
      <PageHeader
        title={route.title}
        summary="Available machine learning models registered in YieldGuard AI for semiconductor failure prediction."
      />
      <div className={wf.stack} style={{ gap: 'var(--yg-space-5)' }}>
        {models.length === 0 ? (
          <ChartPanel
            title="Available Models"
            empty={{
              title: 'No models available',
              description: modelsError
                ? `${modelsError} The backend must provide GET /api/models.`
                : 'The registry responded but contains no registered model versions.',
            }}
          />
        ) : (
          <>
            <DataTable
              caption="Available Model Registry"
              columns={columns}
              rows={models}
              rowKey={(m) => m.version}
              empty={{ title: 'No models registered', description: '' }}
            />

            {selected ? (
              <ChartPanel
                title={selected.label}
                description={`Version ${selected.version}`}
                actions={
                  <div style={{ display: 'flex', gap: 'var(--yg-space-2)', alignItems: 'center' }}>
                    {selected.status === 'active' && <Badge tone="ok">Active Model</Badge>}
                    {selected.selectedFinal && <Badge tone="info">Final Candidate</Badge>}
                    <ModelStatusBadge status={selected.status} />
                  </div>
                }
              >
                <div className={styles.selectedGrid}>
                  <div className={styles.detailItem}>
                    <span className={styles.detailLabel}>Model Type</span>
                    <span className={styles.detailValue}>{formatModelType(selected.family)}</span>
                  </div>
                  <div className={styles.detailItem}>
                    <span className={styles.detailLabel}>Purpose</span>
                    <span className={styles.detailValue}>{getModelPurpose(selected.family)}</span>
                  </div>
                  <div className={styles.detailItem}>
                    <span className={styles.detailLabel}>Decision Threshold</span>
                    <span className={styles.detailValueMono}>{selected.threshold.toFixed(4)}</span>
                  </div>
                  <div className={styles.detailItem}>
                    <span className={styles.detailLabel}>Input Features</span>
                    <span className={styles.detailValueMono}>{selected.features.length} expected sensors</span>
                  </div>

                  {selected.metrics && (
                    <div className={styles.metricsRow}>
                      <div className={styles.metricPill}>
                        <span className={styles.metricPillLabel}>PR-AUC:</span>
                        <span className={styles.metricPillValue}>
                          {selected.metrics.prAuc != null ? selected.metrics.prAuc.toFixed(3) : 'N/A'}
                        </span>
                      </div>
                      <div className={styles.metricPill}>
                        <span className={styles.metricPillLabel}>Recall:</span>
                        <span className={styles.metricPillValue}>
                          {selected.metrics.recall != null
                            ? `${(selected.metrics.recall * 100).toFixed(1)}%`
                            : 'N/A'}
                        </span>
                      </div>
                      <div className={styles.metricPill}>
                        <span className={styles.metricPillLabel}>Precision:</span>
                        <span className={styles.metricPillValue}>
                          {selected.metrics.precision != null
                            ? `${(selected.metrics.precision * 100).toFixed(1)}%`
                            : 'N/A'}
                        </span>
                      </div>
                      <div className={styles.metricPill}>
                        <span className={styles.metricPillLabel}>F1-Score:</span>
                        <span className={styles.metricPillValue}>
                          {selected.metrics.f1 != null ? selected.metrics.f1.toFixed(3) : 'N/A'}
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              </ChartPanel>
            ) : null}
          </>
        )}
      </div>
    </>
  );
}
