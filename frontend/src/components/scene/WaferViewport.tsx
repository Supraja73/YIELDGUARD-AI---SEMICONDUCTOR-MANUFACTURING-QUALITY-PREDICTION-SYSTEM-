import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import { useReducedMotion } from '@/hooks/useMediaQuery';
import { Skeleton } from '@/components/ui';
import { WaferControls } from './WaferControls.tsx';
import { WaferFallback } from './WaferFallback';
import { createControlState, resetView, rotateBy, zoomBy } from './waferControls';
import styles from './WaferViewport.module.css';

const WaferScene = lazy(() => import('./WaferScene'));

function hasWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    return Boolean(canvas.getContext('webgl2') ?? canvas.getContext('webgl'));
  } catch {
    return false;
  }
}

/**
 * Interactive 3D wafer. Three.js loads lazily, rendering pauses when the stage is off-screen or the tab is hidden,
 * and reduced-motion users get no automatic rotation (they can still drive the view with the controls).
 */
export function WaferViewport() {
  const reducedMotion = useReducedMotion();
  const webgl = useMemo(hasWebGL, []);
  const stageRef = useRef<HTMLDivElement>(null);
  const controls = useRef(createControlState());
  const drag = useRef<{ x: number } | null>(null);
  const [ready, setReady] = useState(false);
  const [onScreen, setOnScreen] = useState(true);
  const [tabVisible, setTabVisible] = useState(true);
  const [autoRotate, setAutoRotate] = useState(!reducedMotion);

  useEffect(() => {
    const el = stageRef.current;
    if (!el || !webgl) return;
    const io = new IntersectionObserver(([entry]) => setOnScreen(Boolean(entry?.isIntersecting)), { threshold: 0.05 });
    io.observe(el);
    const onVis = () => setTabVisible(!document.hidden);
    document.addEventListener('visibilitychange', onVis);
    return () => { io.disconnect(); document.removeEventListener('visibilitychange', onVis); };
  }, [webgl]);

  // Pointer parallax relative to the window centre (skipped for reduced motion and touch).
  useEffect(() => {
    if (!webgl || reducedMotion) return;
    let raf = 0;
    const onMove = (e: globalThis.PointerEvent) => {
      if (e.pointerType === 'touch') return;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        controls.current.px = (e.clientX / window.innerWidth) * 2 - 1;
        controls.current.py = (e.clientY / window.innerHeight) * 2 - 1;
        controls.current.invalidate?.();
      });
    };
    window.addEventListener('pointermove', onMove, { passive: true });
    return () => { window.removeEventListener('pointermove', onMove); cancelAnimationFrame(raf); };
  }, [webgl, reducedMotion]);

  const active = onScreen && tabVisible && !reducedMotion;
  const onReady = useCallback(() => setReady(true), []);

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest('[role="toolbar"]')) return;
    drag.current = { x: e.clientX };
    controls.current.dragging = true;
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!drag.current) return;
    rotateBy(controls, (e.clientX - drag.current.x) * 0.008);
    drag.current.x = e.clientX;
  };
  const endDrag = (e: PointerEvent<HTMLDivElement>) => {
    drag.current = null;
    controls.current.dragging = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.target !== e.currentTarget) return;
    const actions: Record<string, () => void> = {
      ArrowLeft: () => rotateBy(controls, -0.15),
      ArrowRight: () => rotateBy(controls, 0.15),
      '+': () => zoomBy(controls, 1.1),
      '=': () => zoomBy(controls, 1.1),
      '-': () => zoomBy(controls, 1 / 1.1),
      '0': () => resetView(controls),
    };
    const run = actions[e.key];
    if (run) { e.preventDefault(); run(); }
  };

  if (!webgl) {
    return (
      <figure className={styles.root}>
        <div className={styles.stage}><WaferFallback /></div>
      </figure>
    );
  }

  return (
    <figure className={styles.root}>
      <div
        ref={stageRef}
        className={styles.stage}
        tabIndex={0}
        role="group"
        aria-label="Interactive 3D wafer. Drag to rotate. Arrow keys rotate, plus and minus zoom, zero resets."
        data-ready={ready}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onKeyDown={onKeyDown}
      >
        <div className={styles.canvas}>
          <Suspense fallback={null}>
            <WaferScene active={active} autoRotate={autoRotate && active} controls={controls} onReady={onReady} />
          </Suspense>
        </div>
        {!ready ? <div className={styles.loading}><Skeleton height="100%" label="Loading 3D wafer" /></div> : null}
      </div>
      <WaferControls controls={controls} autoRotate={autoRotate} onToggleAuto={() => setAutoRotate((v) => !v)} />
    </figure>
  );
}
