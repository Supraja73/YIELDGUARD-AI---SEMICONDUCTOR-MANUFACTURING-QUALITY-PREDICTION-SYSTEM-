# Image asset manifest

Every image here must have an entry in this file **and** in `src/assets/imageManifest.ts`.

## Status: provenance NOT verified. Replace before public release.

The two images below shipped with the project with no recorded source or licence. On inspection they show
generated-image artefacts (invented text such as "FAB-TECH 2024" / "ASIC-V4 REV3", third-party logos such as
ASML and Applied Materials, implausible wafer layout). They are therefore **not** treated as licensed real photography.
They were previously labelled "Internal Product Visual Asset"; that label could not be substantiated and was removed.

The build environment for this change had no outbound access to Unsplash, Pexels, Pixabay or Wikimedia Commons,
so no licence-verified replacements could be downloaded.

| File | Variants | Subject | Source | Licence | Status |
|---|---|---|---|---|---|
| wafer-inspection | .avif .webp .jpg, -800.webp, -800.jpg (1376x768 original) | Wafer on inspection stage in cleanroom | Unknown | Unknown | Unverified. Contains third-party logos |
| die-closeup | .avif .webp .jpg, -800.webp, -800.jpg (1376x768 original) | Die with gold bond wires on PCB | Unknown | Unknown | Unverified. Contains invented die markings |

Optimised variants were generated from the originals (WebP q76, AVIF q55, JPEG q80 progressive). Originals were not upscaled.

## Replacing with real photography

1. Find a candidate on Wikimedia Commons, Unsplash, Pexels or Pixabay. Open the file page and confirm the licence and author.
   Exclude any "NC" licence. Avoid editorial-only press-kit images and images showing third-party logos.
2. Download the original; keep the largest side near 2000px.
3. Save as `<id>.{avif,webp,jpg}` plus `<id>-800.{webp,jpg}` under this directory (same filenames replace the current images with no code change).
4. Update `src/assets/imageManifest.ts` (credit, licence, licenceUrl, sourceUrl, `provenance: 'verified'`) and add a row above.

Recommended subjects: wafer with visible die pattern, die/IC close-up, cleanroom, wafer inspection equipment, circuit traces.
