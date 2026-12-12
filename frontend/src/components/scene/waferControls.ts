import type { MutableRefObject } from 'react';

/** Mutable view state shared between React controls and the render loop. Mutated in place so interaction never re-renders React. */
export interface WaferControlState {
  yaw: number;
  targetYaw: number;
  zoom: number;
  targetZoom: number;
  dragging: boolean;
  /** Normalised pointer position in [-1, 1], written by the viewport. */
  px: number;
  py: number;
  /** Set by the scene so controls can request a frame when rendering on demand. */
  invalidate: (() => void) | null;
}

export type ControlRef = MutableRefObject<WaferControlState>;

export const ZOOM_MIN = 0.7;
export const ZOOM_MAX = 1.6;
const HOME_YAW = 0.3;

export const createControlState = (): WaferControlState => ({
  yaw: HOME_YAW, targetYaw: HOME_YAW, zoom: 1, targetZoom: 1, dragging: false, px: 0, py: 0, invalidate: null,
});

export function rotateBy(ref: ControlRef, delta: number) {
  ref.current.targetYaw += delta;
  ref.current.invalidate?.();
}

export function zoomBy(ref: ControlRef, factor: number) {
  const c = ref.current;
  c.targetZoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, c.targetZoom * factor));
  c.invalidate?.();
}

export function resetView(ref: ControlRef) {
  const c = ref.current;
  const turn = Math.PI * 2;
  c.yaw = ((c.yaw % turn) + turn) % turn;
  c.targetYaw = c.yaw > Math.PI ? HOME_YAW + turn : HOME_YAW;
  c.targetZoom = 1;
  c.invalidate?.();
}
