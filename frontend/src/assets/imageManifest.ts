/**
 * Image manifest. Every entry MUST also be documented in public/images/MANIFEST.md.
 *
 * PROVENANCE WARNING: the two images below shipped with the project with no verifiable source.
 * Visual inspection shows generated-image artefacts (invented labels, third-party logos), so they
 * are marked `provenance: 'unverified'`. Replace them with licence-checked photographs
 * (Wikimedia Commons / Unsplash / Pexels) before any public release. See MANIFEST.md.
 */
export type ImageTopic = 'cleanroom' | 'wafer-inspection' | 'die-closeup' | 'inspection-equipment';

export interface ImageAsset {
  id: string;
  topic: ImageTopic;
  /** Describes what is visible, for people using assistive technology. */
  alt: string;
  width: number;
  height: number;
  /** Files under /images/. `small` is an 800px variant used for blurred or low-density surfaces. */
  files: { avif?: string; webp: string; jpg: string; smallWebp: string; smallJpg: string };
  credit: string;
  license: string;
  licenseUrl: string;
  sourceUrl: string;
  provenance: 'verified' | 'unverified';
}

export const IMAGES: readonly ImageAsset[] = [
  {
    id: 'wafer-inspection',
    topic: 'wafer-inspection',
    alt: 'Patterned silicon wafer with iridescent die grid on an inspection stage in a cleanroom',
    width: 1376,
    height: 768,
    files: {
      avif: '/images/wafer-inspection.avif',
      webp: '/images/wafer-inspection.webp',
      jpg: '/images/wafer-inspection.jpg',
      smallWebp: '/images/wafer-inspection-800.webp',
      smallJpg: '/images/wafer-inspection-800.jpg',
    },
    credit: 'Source not recorded',
    license: 'Unverified (see MANIFEST.md)',
    licenseUrl: '#',
    sourceUrl: '#',
    provenance: 'unverified',
  },
  {
    id: 'die-closeup',
    topic: 'die-closeup',
    alt: 'Close-up of a silicon die with gold bond wires on a circuit board',
    width: 1376,
    height: 768,
    files: {
      avif: '/images/die-closeup.avif',
      webp: '/images/die-closeup.webp',
      jpg: '/images/die-closeup.jpg',
      smallWebp: '/images/die-closeup-800.webp',
      smallJpg: '/images/die-closeup-800.jpg',
    },
    credit: 'Source not recorded',
    license: 'Unverified (see MANIFEST.md)',
    licenseUrl: '#',
    sourceUrl: '#',
    provenance: 'unverified',
  },
] as const;

export const getImage = (id: string): ImageAsset | undefined => IMAGES.find((i) => i.id === id);
