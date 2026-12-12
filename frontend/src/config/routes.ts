import { Activity, BarChart3, Cpu, History, LayoutDashboard, Settings, Layers, type LucideIcon } from 'lucide-react';

export type RouteId = 'overview' | 'analyze' | 'results' | 'performance' | 'history' | 'settings' | 'predict' | 'analytics' | 'sensors' | 'models';

export interface RouteMeta {
  id: RouteId;
  path: string;
  label: string;
  title: string;
  summary: string;
  icon: LucideIcon;
  plannedIn: 1 | 2 | 3 | 4;
  scope: string[];
}

/** Primary navigation structure for YieldGuard AI */
export const ROUTES: readonly RouteMeta[] = [
  {
    id: 'overview',
    path: '/',
    label: 'Overview',
    title: 'Manufacturing Overview',
    summary: 'Executive fab dashboard: system health, active model status, and overall yield intelligence.',
    icon: LayoutDashboard,
    plannedIn: 1,
    scope: ['System health', 'Active model status', 'Recent activity'],
  },
  {
    id: 'analyze',
    path: '/analyze',
    label: 'Analyze',
    title: 'Analyze Manufacturing Data',
    summary: 'Upload original sensor datasets for automatic validation and batch failure prediction.',
    icon: Activity,
    plannedIn: 1,
    scope: ['Dataset upload', 'Schema validation', 'Automatic preprocessing', 'Batch inference'],
  },
  {
    id: 'results',
    path: '/results',
    label: 'Results',
    title: 'Prediction Results',
    summary: 'Detailed failure predictions, risk distribution, sample-level explanations, and exports.',
    icon: BarChart3,
    plannedIn: 1,
    scope: ['Yield summary', 'Sample classification', 'Risk scoring', 'SHAP factor contributions', 'CSV & PDF export'],
  },
  {
    id: 'performance',
    path: '/performance',
    label: 'Model Performance',
    title: 'Model Evaluation & Performance',
    summary: 'Hold-out validation metrics, confusion matrix, PR/ROC curves, and multi-model benchmark.',
    icon: Cpu,
    plannedIn: 1,
    scope: ['Precision & Recall', 'PR & ROC curves', 'Confusion matrix', 'Imbalance analysis', 'Model benchmark'],
  },
  {
  id: 'models',
  path: '/models',
  label: 'Models',
  title: 'Model Registry & Recommendations',
  summary: 'Compare experimental machine learning models, review development results, and inspect registered model versions.',
  icon: Layers,
  plannedIn: 1,
  scope: ['Model registry', 'Experimental comparison', 'Model recommendations'],
},
  {
    id: 'history',
    path: '/history',
    label: 'History',
    title: 'Analysis History',
    summary: 'Historical audit trail of all manufacturing batch analyses and predictions.',
    icon: History,
    plannedIn: 1,
    scope: ['Historical batches', 'Past predictions', 'Reopen analysis', 'CSV exports'],
  },
  {
    id: 'settings',
    path: '/settings',
    label: 'Settings',
    title: 'System Settings',
    summary: 'Application theme, API connection diagnostics, and system configuration.',
    icon: Settings,
    plannedIn: 1,
    scope: ['Theme preference', 'System diagnostics', 'API status'],
  },
] as const;

export const getRoute = (id: RouteId): RouteMeta => {
  const aliasMap: Partial<Record<RouteId, RouteId>> = {
    predict: 'analyze',
    analytics: 'performance',
    sensors: 'performance',
  };
  const effectiveId = aliasMap[id] ?? id;
  const route = ROUTES.find((r) => r.id === effectiveId);
  if (!route) throw new Error(`Unknown route id: ${id}`);
  return route;
};
