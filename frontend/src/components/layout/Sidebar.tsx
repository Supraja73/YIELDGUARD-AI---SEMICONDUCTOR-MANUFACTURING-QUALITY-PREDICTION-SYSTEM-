import { NavLink } from 'react-router-dom';
import { PanelLeftClose, PanelLeftOpen, X } from 'lucide-react';
import { ROUTES, type RouteMeta } from '@/config/routes';
import { cn } from '@/utils/cn';
import { Button, Tooltip } from '@/components/ui';
import { Logo } from './Logo';
import styles from './Sidebar.module.css';

interface Props {
  /** Mobile drawer state. */
  open: boolean;
  onClose: () => void;
  /** Desktop icon-rail state. Ignored on small screens, where the drawer always shows labels. */
  collapsed: boolean;
  onToggleCollapsed: () => void;
}

function NavItem({ route, collapsed, onNavigate }: { route: RouteMeta; collapsed: boolean; onNavigate: () => void }) {
  const Icon = route.icon;
  const link = (
    <NavLink
      to={route.path}
      end={route.path === '/'}
      className={({ isActive }) => cn(styles.link, isActive && styles.active)}
      onClick={onNavigate}
      aria-label={collapsed ? route.label : undefined}
    >
      <Icon size={16} aria-hidden="true" />
      <span className={styles.linkLabel}>{route.label}</span>
    </NavLink>
  );
  return collapsed ? <Tooltip content={route.label} side="right" block>{link}</Tooltip> : link;
}

export function Sidebar({ open, onClose, collapsed, onToggleCollapsed }: Props) {
  const main = ROUTES.filter((r) => r.id !== 'settings');
  const settings = ROUTES.find((r) => r.id === 'settings');
  // On small screens the drawer always shows labels, so the collapsed styling and tooltips apply to desktop only.
  const rail = collapsed;

  return (
    <>
      <div className={cn(styles.scrim, open && styles.scrimOpen)} onClick={onClose} aria-hidden="true" />
      <aside id="primary-navigation" className={cn(styles.root, open && styles.open, rail && styles.rail)} aria-label="Primary">
        <div className={styles.brand}>
          <Logo />
          <div className={styles.brandText}>
            <span className={styles.name}>YieldGuard AI</span>
            <span className={styles.tag}>Manufacturing intelligence</span>
          </div>
          <Button variant="ghost" className={styles.close} onClick={onClose} aria-label="Close navigation"><X size={16} /></Button>
        </div>
        <nav aria-label="Sections">
          <ul className={styles.list}>
            {main.map((route) => (
              <li key={route.id}><NavItem route={route} collapsed={rail} onNavigate={onClose} /></li>
            ))}
          </ul>
        </nav>
        <div className={styles.footer}>
          {settings ? <NavItem route={settings} collapsed={rail} onNavigate={onClose} /> : null}
          <button
            type="button"
            className={cn(styles.link, styles.collapse)}
            onClick={onToggleCollapsed}
            aria-pressed={collapsed}
            aria-label={collapsed ? 'Expand navigation' : 'Collapse navigation'}
          >
            {collapsed ? <PanelLeftOpen size={16} aria-hidden="true" /> : <PanelLeftClose size={16} aria-hidden="true" />}
            <span className={styles.linkLabel}>Collapse</span>
          </button>
        </div>
      </aside>
    </>
  );
}
