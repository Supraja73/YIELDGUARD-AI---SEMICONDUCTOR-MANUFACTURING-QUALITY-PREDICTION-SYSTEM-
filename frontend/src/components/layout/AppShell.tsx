import { useEffect, useState, type CSSProperties } from 'react';
import { Outlet, useLocation } from 'react-router-dom';
import { ErrorBoundary } from '@/components/ui';
import { useLocalStorage } from '@/hooks/useLocalStorage';
import { DemoBanner } from '@/demo/DemoBanner';
import { PhotoLayer } from '@/components/visual/PhotoLayer';
import { Sidebar } from './Sidebar';
import { TopBar } from './TopBar';
import styles from './AppShell.module.css';

/** Each page group gets its own photographic composition (different image or crop) over the same design system. */
const DEFAULT_BACKDROP = { id: 'wafer-inspection', position: '50% 45%' };
const BACKDROPS: Record<string, { id: string; position: string }> = {
  '/': { id: 'wafer-inspection', position: '50% 45%' },
  '/analyze': { id: 'die-closeup', position: '30% 40%' },
  '/results': { id: 'die-closeup', position: '75% 60%' },
  '/performance': { id: 'wafer-inspection', position: '50% 60%' },
  '/models': { id: 'die-closeup', position: '50% 20%' },
  '/history': { id: 'wafer-inspection', position: '20% 30%' },
  '/settings': { id: 'die-closeup', position: '90% 80%' },
};

export function AppShell() {
  const [navOpen, setNavOpen] = useState(false);
  const [collapsed, setCollapsed] = useLocalStorage('yieldguard:nav-collapsed', false);
  const { pathname } = useLocation();
  const backdrop = BACKDROPS[pathname] ?? DEFAULT_BACKDROP;

  useEffect(() => { setNavOpen(false); }, [pathname]);
  useEffect(() => {
    if (!navOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setNavOpen(false);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [navOpen]);

  return (
    <div className={styles.root} style={collapsed ? ({ '--yg-sidebar-w': '4.25rem' } as CSSProperties) : undefined}>
      <a href="#main" className="skip-link">Skip to content</a>
      <Sidebar open={navOpen} onClose={() => setNavOpen(false)} collapsed={collapsed} onToggleCollapsed={() => setCollapsed(!collapsed)} />
      <div className={styles.column}>
        <TopBar navOpen={navOpen} onToggleNav={() => setNavOpen((v) => !v)} />
        <main id="main" tabIndex={-1} className={styles.main}>
          <div className={styles.backdrop} aria-hidden="true">
            <PhotoLayer id={backdrop.id} position={backdrop.position} variant="ambient" />
          </div>
          <div className={styles.grid} aria-hidden="true" />
          <div className={styles.inner}>
            <DemoBanner />
            <div key={pathname} className={styles.page}>
              <ErrorBoundary resetKey={pathname}>
                <Outlet />
              </ErrorBoundary>
            </div>
          </div>
        </main>
      </div>
    </div>
  );
}
