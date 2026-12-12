import * as THREE from 'three';

/** Deterministic PRNG so the wafer looks identical on every load. */
function mulberry32(seed: number) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const DIE_W = 76;
const DIE_H = 92;
const SCRIBE = 8;

/** One reticle image: block layout, Manhattan traces and bond pads. Drawn once, stamped on every die like a real stepper field. */
function drawDie(): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = DIE_W;
  c.height = DIE_H;
  const g = c.getContext('2d')!;
  const rnd = mulberry32(7);

  const fill = g.createLinearGradient(0, 0, DIE_W, DIE_H);
  fill.addColorStop(0, '#1d2a32');
  fill.addColorStop(1, '#16222a');
  g.fillStyle = fill;
  g.fillRect(0, 0, DIE_W, DIE_H);

  // Functional blocks
  for (let i = 0; i < 5; i++) {
    const w = 14 + rnd() * 22;
    const h = 12 + rnd() * 20;
    const x = 8 + rnd() * (DIE_W - w - 16);
    const y = 12 + rnd() * (DIE_H - h - 24);
    g.fillStyle = `rgba(237,244,246,${0.035 + rnd() * 0.03})`;
    g.fillRect(x, y, w, h);
    g.strokeStyle = 'rgba(121,170,255,0.2)';
    g.lineWidth = 1;
    g.strokeRect(Math.round(x) + 0.5, Math.round(y) + 0.5, Math.round(w), Math.round(h));
  }

  // Manhattan traces
  g.lineWidth = 1;
  for (let i = 0; i < 9; i++) {
    let x = 4 * Math.round((6 + rnd() * (DIE_W - 12)) / 4);
    let y = 4 * Math.round((10 + rnd() * (DIE_H - 20)) / 4);
    g.strokeStyle = i % 3 === 0 ? 'rgba(237,244,246,0.16)' : 'rgba(85,224,193,0.3)';
    g.beginPath();
    g.moveTo(x + 0.5, y + 0.5);
    for (let s = 0; s < 4; s++) {
      const len = 4 * Math.round(2 + rnd() * 6);
      if (s % 2 === 0) x += rnd() > 0.5 ? len : -len;
      else y += rnd() > 0.5 ? len : -len;
      x = Math.max(3, Math.min(DIE_W - 3, x));
      y = Math.max(8, Math.min(DIE_H - 8, y));
      g.lineTo(x + 0.5, y + 0.5);
    }
    g.stroke();
  }

  // Bond pads along the top and bottom edges
  g.fillStyle = 'rgba(237,244,246,0.32)';
  for (let x = 6; x < DIE_W - 8; x += 10) {
    g.fillRect(x, 2, 5, 4);
    g.fillRect(x, DIE_H - 6, 5, 4);
  }

  g.strokeStyle = 'rgba(85,224,193,0.28)';
  g.strokeRect(0.5, 0.5, DIE_W - 1, DIE_H - 1);
  return c;
}

/** Procedural wafer face: graphite base, die grid, scribe lanes, edge exclusion ring, notch, laser-etched legend. */
export function createWaferTexture(size = 2048, anisotropy = 8): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d')!;
  const R = size / 2;

  const base = g.createRadialGradient(R * 0.75, R * 0.65, R * 0.05, R, R, R);
  base.addColorStop(0, '#26333b');
  base.addColorStop(0.55, '#141d23');
  base.addColorStop(1, '#0a1014');
  g.fillStyle = base;
  g.fillRect(0, 0, size, size);

  // Fine concentric polish rings
  g.lineWidth = 1;
  for (let r = 40; r < R; r += 22) {
    g.strokeStyle = `rgba(237,244,246,${r % 66 === 0 ? 0.03 : 0.014})`;
    g.beginPath();
    g.arc(R, R, r, 0, Math.PI * 2);
    g.stroke();
  }

  const die = drawDie();
  const pitchX = DIE_W + SCRIBE;
  const pitchY = DIE_H + SCRIBE;
  const usable = R - 78;
  const rnd = mulberry32(21);
  const nx = Math.ceil(usable / pitchX);
  const ny = Math.ceil(usable / pitchY);

  for (let j = -ny; j < ny; j++) {
    for (let i = -nx; i < nx; i++) {
      const x0 = R + i * pitchX + SCRIBE / 2;
      const y0 = R + j * pitchY + SCRIBE / 2;
      const corners: Array<[number, number]> = [[x0, y0], [x0 + DIE_W, y0], [x0, y0 + DIE_H], [x0 + DIE_W, y0 + DIE_H]];
      if (!corners.every(([cx, cy]) => Math.hypot(cx - R, cy - R) <= usable)) continue;
      g.drawImage(die, x0, y0);
      // Barely perceptible film-thickness variation; decorative, carries no data.
      const v = rnd();
      g.fillStyle = v > 0.5 ? `rgba(121,170,255,${(v - 0.5) * 0.05})` : `rgba(0,0,0,${(0.5 - v) * 0.1})`;
      g.fillRect(x0, y0, DIE_W, DIE_H);
    }
  }

  // Edge exclusion ring
  g.strokeStyle = 'rgba(237,244,246,0.1)';
  g.lineWidth = 2;
  g.beginPath();
  g.arc(R, R, R - 44, 0, Math.PI * 2);
  g.stroke();

  // Laser-etched legend (describes the geometry, not a serial number)
  g.fillStyle = 'rgba(237,244,246,0.3)';
  g.font = '500 22px "IBM Plex Mono", monospace';
  g.textAlign = 'center';
  g.fillText('REFERENCE GEOMETRY  300 MM', R, size - 66);

  // Notch
  g.fillStyle = '#04080b';
  g.beginPath();
  g.arc(R, size - 2, 30, Math.PI, Math.PI * 2);
  g.fill();

  const texture = new THREE.CanvasTexture(c);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = anisotropy;
  texture.generateMipmaps = true;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  return texture;
}
