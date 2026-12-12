import type { CSSProperties } from 'react';
import { getImage } from '@/assets/imageManifest';
import { cn } from '@/utils/cn';
import styles from './PhotoLayer.module.css';

interface Props {
  /** Image id from the manifest. Renders nothing when the id is unknown. */
  id: string;
  /** CSS object-position, e.g. "50% 40%". */
  position?: string;
  /** `hero` = full-detail with a left scrim; `ambient` = low-density, softened background; `blur` = heavily blurred wash. */
  variant?: 'hero' | 'ambient' | 'blur';
  eager?: boolean;
  className?: string;
}

/**
 * Decorative photographic layer. Always aria-hidden: meaningful images use ImageFigure.
 * Fills its positioned parent; sits at z-index 0 under content.
 */
export function PhotoLayer({ id, position = '50% 50%', variant = 'ambient', eager = false, className }: Props) {
  const image = getImage(id);
  if (!image) return null;
  const { files } = image;
  const small = variant !== 'hero';
  return (
    <div className={cn(styles.root, styles[variant], className)} aria-hidden="true" style={{ '--pos': position } as CSSProperties}>
      <picture>
        {!small && files.avif ? <source type="image/avif" srcSet={files.avif} /> : null}
        <source type="image/webp" srcSet={small ? files.smallWebp : files.webp} />
        <img
          src={small ? files.smallJpg : files.jpg}
          alt=""
          width={small ? 800 : image.width}
          height={small ? Math.round((800 * image.height) / image.width) : image.height}
          loading={eager ? 'eager' : 'lazy'}
          decoding="async"
          draggable={false}
        />
      </picture>
      <span className={styles.scrim} />
    </div>
  );
}
