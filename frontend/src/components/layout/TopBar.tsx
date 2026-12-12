import { Menu } from 'lucide-react';
import { Link, useLocation } from 'react-router-dom';
import { Logo } from './Logo';
import { ROUTES } from '@/config/routes';
import { useApiHealth } from '@/hooks/useApiHealth';
import { Button, StatusIndicator, Tooltip } from '@/components/ui';
import type { Status } from '@/types';
import styles from './TopBar.module.css';

interface Props {
  navOpen: boolean;
  onToggleNav: () => void;
}

export function TopBar({ navOpen, onToggleNav }: Props) {
  const { pathname } = useLocation();
  const { state, recheck } = useApiHealth();
  const current = ROUTES.find((r) => (r.path === '/' ? pathname === '/' : pathname.startsWith(r.path)));

  const status: Status = state.kind === 'online' ? 'ok' : state.kind === 'offline' ? 'crit' : 'idle';
  const label = state.kind === 'online' ? 'API online' : state.kind === 'offline' ? 'API offline' : 'Checking API';
  const tip = state.kind === 'offline' ? `${state.reason} Select to check again.` : state.kind === 'online' ? `${state.health.service} ${state.health.version}. Select to check again.` : 'Checking the API connection';

  return (
    <header className={styles.root}>
      <Button variant="ghost" className={styles.menu} onClick={onToggleNav} aria-label="Open navigation" aria-expanded={navOpen} aria-controls="primary-navigation">
        <Menu size={18} />
      </Button>
      <p className={styles.crumb}>
        <Link to="/" className={styles.product} aria-label="YieldGuard AI home"><Logo size={16} /><span>YieldGuard</span></Link>
        <span className={styles.sep} aria-hidden="true">/</span>
        <span>{current?.label ?? 'Not found'}</span>
      </p>
      <div className={styles.right}>
        <Tooltip content={tip} side="bottom-end">
          <button type="button" className={styles.status} onClick={recheck} aria-label={`${label}. Check connection again`}>
            <StatusIndicator status={status} label={label} pulse={state.kind === 'checking'} />
          </button>
        </Tooltip>
      </div>
    </header>
  );
}
