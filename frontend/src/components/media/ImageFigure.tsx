import { useState } from 'react';
import type { ImageAsset } from '@/assets/imageManifest';
import styles from './ImageFigure.module.css';

interface Props {
  image: ImageAsset;
  /** Responsive sizes hint, e.g. "(min-width: 68rem) 40vw, 100vw". */
  sizes?: string;
}

/** Photograph with reserved aspect ratio, AVIF/WebP/JPEG sources, attribution, and a quiet failure state. */
export function ImageFigure({ image, sizes = '100vw' }: Props) {
  const [failed, setFailed] = useState(false);
  const { files } = image;
  return (
    <figure className={styles.root}>
      <div className={styles.frame} style={{ aspectRatio: `${image.width} / ${image.height}` }}>
        {failed ? (
          <p className={styles.failed}>{image.alt}</p>
        ) : (
          <picture>
            {files.avif ? <source type="image/avif" srcSet={files.avif} sizes={sizes} /> : null}
            {files.webp ? <source type="image/webp" srcSet={files.webp} sizes={sizes} /> : null}
            <img src={files.jpg} alt={image.alt} width={image.width} height={image.height} loading="lazy" decoding="async" onError={() => setFailed(true)} />
          </picture>
        )}
      </div>
      <figcaption className={styles.caption}>
        {image.credit}, <a href={image.licenseUrl} target="_blank" rel="noreferrer noopener">{image.license}</a>
      </figcaption>
    </figure>
  );
}
