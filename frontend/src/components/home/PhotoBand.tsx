import { IMAGES } from '@/assets/imageManifest';
import { ImageFigure } from '@/components/media/ImageFigure';
import styles from './PhotoBand.module.css';

/** Renders only when verified, licensed photographs exist in the manifest. Never shows a placeholder. */
export function PhotoBand() {
  if (IMAGES.length === 0) return null;
  return (
    <section className={styles.root} aria-label="Photography">
      {IMAGES.slice(0, 3).map((image) => (
        <ImageFigure key={image.id} image={image} sizes="(min-width: 68rem) 30vw, 100vw" />
      ))}
    </section>
  );
}
