# Upstream photo/RAW updates, December 2026

Branch `upstream-photo`: the photo and RAW changes of CyberTimon/RapidRAW made after this fork's last sync
(24 November 2026), cherry-picked one by one, oldest first, with each conflict resolved by hand. The upstream
video editor, the settings panel tidy-up and the retouch rewrite are not part of it.

## Taken

| Upstream                                         | What it does                                                                                                                                                                                | How it went in                                                                                                                                                                                                                                        |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 699e27db, 37cf6aa7                               | RawTherapee-style **capture sharpening**, a global setting (Settings > RAW preprocessing > Capture Sharpening, 0-100, default 100), replacing the old base pre-sharpening                   | The fork's own raw paths (DxO denoised DNG, HE NEF through Adobe DNG Converter) return their capture data like the main one. The settings panel keeps the fork's layout, with the new slider added; the rest of 37cf6aa7's panel tidy is not taken    |
| 16f4884a, 633b76cb                               | capture sharpening about four times faster                                                                                                                                                  | as is                                                                                                                                                                                                                                                 |
| 7ab6241f                                         | rawler from upstream **dnglab**, DNG opcodes and linearization tables                                                                                                                       | the fork's DNG size lookup uses the new rawler API; the HE NEF fallback still recognises rawler's error (same text); the Linear RAW setting is gone upstream and here                                                                                 |
| 68504f7f                                         | chromatic aberration corrected at sub-pixel positions                                                                                                                                       | as is                                                                                                                                                                                                                                                 |
| 85536c5b, 798e846a, 7a8b5d0d, 1e7b784b, 3bfbaa5e | **noise reduction rewritten** as its own GPU pass (detail and clean bokeh without halos), magenta shadows fixed, no 16 px block grid, no blotches in skies at full size, JPEGs at full size | the pass is ported onto this fork's GPU processor (it runs before motion blur), with the scratch buffer pool it needs; the video-only parts are left out                                                                                              |
| 44bebcf7                                         | hot pixels removed on the GPU, faster demosaic                                                                                                                                              | the fork's crop of the demosaic is kept                                                                                                                                                                                                               |
| ed0b35bc, b4dd0198, 43c64297                     | **AI shake reduction** (FFTformer, RealBlur), grain kept, no dark squares in fog                                                                                                            | it runs first, before capture sharpening, the AI denoise, the fork's content steps (negative, skin retouch, brushed repairs) and the upscaler; the fork's upscaler (×2, ×4, Superfocus) and RawForge carry the "steadied" variant in their cache keys |
| e9147df0, 95498edf, a5648b65                     | capture sharpening before the AI denoise and RapidRes, **RapidRes retrained** on capture-sharpened input, DirectML-safe fp16 shake model                                                    | applied as one change (`cdedd665`): the "keep the previous picture on screen" view that e9147df0 added and 95498edf removed again is not taken                                                                                                        |
| 53c62783                                         | RapidRes puts back the grain and faint detail the model took out                                                                                                                            | for RapidRes (×2) only; the fork's ×4 RealPLKSR keeps its own correction                                                                                                                                                                              |
| de37aa47                                         | sharpening brings out fine texture up to 100                                                                                                                                                | `texel_scale` takes the fork's spare uniform slot (the fork uses the others for "affected areas")                                                                                                                                                     |

## Not taken

- **06752650, 26dbfbaf**: the retouch tools and generative fill rebuilt as live GPU operations. They delete the
  patch system (stamps, touch-up, the patch compositing in the image loader) that this fork's own brushed tools
  stand on: Face restore (CodeFormer), Deblur, Dust spots, Power lines. Taking them means moving those tools to
  the new system first.
- **8fca7383**: AI subject boxes that follow rotation and warping: built on 06752650.
- **1288685c**: one "Enhance" section for RapidRes and shake reduction: a regrouping of the panel that would
  drop the fork's ×2/×4 and Superfocus controls. Shake reduction has its own section instead.

## What to test

1. A RAW at 100 %: capture sharpening on (default) against 0 in the settings. Finer detail, no halos.
2. Noise reduction (luminance and colour sliders) on a high-ISO RAW: detail kept, bokeh clean, no block grid,
   no magenta in the shadows, skies smooth at 100 %. A JPEG too.
3. A DNG with opcodes (phones, some Leica/Ricoh), and an HE NEF (if you have one): it still opens.
4. Shake reduction on a handheld blurred photo: sharper, grain kept. With AI denoise and RapidRes on as well.
5. RapidRes ×2 and ×4, and Superfocus: the first use downloads the retrained RapidRes model.
6. The fork's own tools after all this: skin retouch (renewal, dodge & burn, AI), brushed repairs, the upscaler
   with repairs, export.
