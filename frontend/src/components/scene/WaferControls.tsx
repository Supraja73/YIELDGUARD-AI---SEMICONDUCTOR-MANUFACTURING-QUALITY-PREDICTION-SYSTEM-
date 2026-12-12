import { ChevronLeft, ChevronRight, Pause, Play, Scan, ZoomIn, ZoomOut } from 'lucide-react';
import { Tooltip } from '@/components/ui';
import { resetView, rotateBy, zoomBy, type ControlRef } from './waferControls';
import styles from './WaferViewport.module.css';

interface Props {
  controls: ControlRef;
  autoRotate: boolean;
  onToggleAuto: () => void;
}

export function WaferControls({ controls, autoRotate, onToggleAuto }: Props) {
  const items = [
    { label: 'Rotate left', icon: <ChevronLeft size={16} />, run: () => rotateBy(controls, -0.3) },
    { label: 'Rotate right', icon: <ChevronRight size={16} />, run: () => rotateBy(controls, 0.3) },
    { label: 'Zoom out', icon: <ZoomOut size={16} />, run: () => zoomBy(controls, 1 / 1.2) },
    { label: 'Zoom in', icon: <ZoomIn size={16} />, run: () => zoomBy(controls, 1.2) },
    { label: 'Reset view', icon: <Scan size={16} />, run: () => resetView(controls) },
  ];
  return (
    <div className={styles.toolbar} role="toolbar" aria-label="Wafer view controls">
      {items.map((i) => (
        <Tooltip key={i.label} content={i.label}>
          <button type="button" className={styles.tool} aria-label={i.label} onClick={i.run}>{i.icon}</button>
        </Tooltip>
      ))}
      <span className={styles.sep} aria-hidden="true" />
      <Tooltip content={autoRotate ? 'Pause auto-rotate' : 'Resume auto-rotate'}>
        <button type="button" className={styles.tool} aria-label="Auto-rotate" aria-pressed={autoRotate} onClick={onToggleAuto}>
          {autoRotate ? <Pause size={16} /> : <Play size={16} />}
        </button>
      </Tooltip>
    </div>
  );
}
