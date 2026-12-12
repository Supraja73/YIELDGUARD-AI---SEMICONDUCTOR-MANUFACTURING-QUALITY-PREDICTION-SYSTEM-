import { useEffect, type RefObject } from 'react';
import { useReducedMotion } from './useMediaQuery';

/** Writes --px / --py (each in [-1, 1]) on an element from the pointer position inside it. One rAF per move; off for reduced motion and touch. */
export function useParallaxVars(ref: RefObject<HTMLElement>) {
  const reduced = useReducedMotion();
  useEffect(() => {
    const el = ref.current;
    if (!el || reduced) return;
    let raf = 0;
    const onMove = (e: PointerEvent) => {
      if (e.pointerType === 'touch') return;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        const r = el.getBoundingClientRect();
        el.style.setProperty('--px', (((e.clientX - r.left) / r.width) * 2 - 1).toFixed(3));
        el.style.setProperty('--py', (((e.clientY - r.top) / r.height) * 2 - 1).toFixed(3));
      });
    };
    el.addEventListener('pointermove', onMove, { passive: true });
    return () => { el.removeEventListener('pointermove', onMove); cancelAnimationFrame(raf); };
  }, [ref, reduced]);
}
