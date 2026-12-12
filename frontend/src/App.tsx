import { Suspense, lazy, type ComponentType } from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import { AppShell } from '@/components/layout';
import { DatasetProvider } from '@/features/dataset/DatasetContext';
import { Skeleton } from '@/components/ui';
import { ROUTES, type RouteId } from '@/config/routes';

const PAGES: Partial<Record<RouteId, ComponentType>> = {
  overview: lazy(() => import('@/pages/OverviewPage')),
  analyze: lazy(() => import('@/pages/AnalyzePage')),
  results: lazy(() => import('@/pages/ResultsPage')),
  performance: lazy(() => import('@/pages/PerformancePage')),
  models: lazy(() => import('@/pages/ModelsPage')),
  history: lazy(() => import('@/pages/HistoryPage')),
  settings: lazy(() => import('@/pages/SettingsPage')),
};
const NotFound = lazy(() => import('@/pages/NotFoundPage'));

export default function App() {
  return (
    <DatasetProvider>
      <Suspense fallback={<div style={{ padding: '2rem' }}><Skeleton height="2rem" width="16rem" label="Loading page" /></div>}>
        <Routes>
          <Route element={<AppShell />}>
            {ROUTES.map(({ id, path }) => {
              const Page = PAGES[id];
              if (!Page) return null;
              return <Route key={id} path={path} element={<Page />} />;
            })}
            {/* Legacy route compatibility aliases */}
            <Route path="/predict" element={<Navigate to="/analyze" replace />} />
            <Route path="/analytics" element={<Navigate to="/performance" replace />} />
            <Route path="/sensors" element={<Navigate to="/performance" replace />} />
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </Suspense>
    </DatasetProvider>
  );
}

