import { Hourglass } from 'lucide-react';
import type { RouteId } from '@/config/routes';
import { getRoute } from '@/config/routes';
import { EmptyState } from '@/components/ui';
import { PageHeader } from './PageHeader';
import styles from './PagePlaceholder.module.css';

/** Honest placeholder: states what the page will do and in which part, shows no fabricated data. */
export function PagePlaceholder({ id }: { id: RouteId }) {
  const route = getRoute(id);
  return (
    <>
      <PageHeader title={route.title} summary={route.summary} />
      <div className={styles.panel}>
        <EmptyState
          icon={<Hourglass size={18} />}
          title={`Arrives in Part ${route.plannedIn}`}
          description="This page is routed and styled, but its data and interactions are not built yet. Planned capabilities are listed below."
        />
        <ul className={styles.scope}>
          {route.scope.map((item) => (<li key={item}>{item}</li>))}
        </ul>
      </div>
    </>
  );
}
