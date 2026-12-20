# Portrait workflow in RapiderRaw

A step-by-step order for retouching a portrait, with where each tool is in the interface.

## Why the order matters

RapiderRaw runs its AI steps in a fixed order: denoise, then skin, then Superfocus, then the retouch
edits drawn over that. An AI repair (Heal, Clone, Restore Face, Deblur…) is saved as fixed pixels,
built from the picture as it was when you made it. So everything underneath it has to be settled
**before** you start those repairs, or they are made on the wrong picture.

## Finding your way around

**Panel strip, right edge of the editor** (top to bottom). Click an icon, or press its key:

| Icon           | Panel                | Key |
| -------------- | -------------------- | --- |
| Sliders        | **Adjustments**      | D   |
| Crop frame     | **Crop & Transform** | R   |
| Stacked layers | **Masking**          | M   |
| Paintbrush     | **Inpainting**       | K   |
| Swatches       | **Presets**          | P   |
| Clock          | **History**          | H   |

**Left side:** **Metadata** (I) and **Export** (E).

**Top bar of the photo:** Undo / Redo, **Before / After** (eye icon), Fullscreen.

**Right-click on the photo:** Copy / Paste Adjustments, **Copy & Paste Settings…**, and the
**Productivity** submenu (Auto Adjust, Auto Straighten, Lens Correction, Denoise, RapidRes,
Shake Reduction, Black & White, Convert Negative).

**Sections of the Adjustments panel** (scroll down):

- **Basic**: Tone Mapper (Basic / AgX), Exposure, Contrast, Highlights, Shadows, Whites, Blacks, Brightness.
- **Curves**: L, R, G, B.
- **Color**: White Balance, Presence (B&W, Vibrance, Saturation), Hue, Color Grading, Color Mixer.
- **Details**:
  - Sharpening.
  - Presence: Clarity, Dehaze, Structure, Centré.
  - Noise Reduction: Luminance, Color, **AI Denoise**, **DxO PhotoLab denoise**.
  - **Enhance**: Shake Reduction, RapidRes.
  - **Superfocus**.
  - Negative Conversion.
- **Effects**:
  - Creative, Motion Blur, Pixelate.
  - **Spatial**: Lens Blur, **Skin**, **Relight**.
  - LUT, Vignette, Grain.

Keys use the key's **position** on a QWERTY keyboard. On AZERTY, the M key in this guide is the
`,` key, Z is W and Q is A. You can change them in Settings → Controls.

---

## 0. Before editing (a series)

- **Drop the blinks:**
  1. In the **Library**, select the photos.
  2. Right-click a thumbnail → **Productivity** → **Auto Cull**.
  3. Tick **Flag Closed Eyes**.
- **Pick the sharpest frame:** open a photo and press **G** (focus peaking). The red marks should sit
  on the eyelashes and the iris. Press **G** again to hide them.

## 1. Settle the base, once (everything else is built on it)

1. **Lens Correction and crop.** In **Crop & Transform** (R), set **Lens Correction**
   (Auto, or Manual with your lens), then the crop and rotation.
2. **Denoise.** Go to **Adjustments → Details → Noise Reduction**. Do it before any repair: a repair
   made on the noisy picture keeps that noise.
   - **AI Denoise**: pick the **Denoiser**, then set **Amount** and **Detail**.
   - **DxO PhotoLab denoise**: for high ISO. Click **Denoise with DxO**. PhotoLab opens, turns every
     correction off except the denoise, exports a DNG and closes. RapiderRaw opens that DNG as soon
     as it is ready, and develops the photo from it.
     - **Denoise again** redoes it.
     - **Use the original** goes back to the raw.
3. **Shake Reduction**, only if the whole frame has motion blur.
   - Where: **Adjustments → Details → Enhance → Shake Reduction**.
   - Or right-click the photo → **Productivity** → **Reduce Camera Shake**.
4. **Superfocus.** In **Adjustments → Details → Superfocus**, keep **RapidRes ×2** (the default) and
   set **Amount** to 60–100.
   - Keep denoise **on**, or it brings up grain in the background.
   - **RealPLKSR ×4** is only 1–5 % sharper and about 34× slower.
5. **Don't touch these afterwards.** Changing them reruns the AI and leaves earlier repairs out of date.

## 2. Global look (fast, change it any time)

In **Adjustments → Basic** and **Color**:

- **Basic**:
  - Tone Mapper **AgX**.
  - **Exposure** set for the face.
  - **Shadows** up and **Highlights** down, to protect the skin.
- **Color → White Balance**: use the picker on something neutral, never on skin. If skin turns
  orange, lower **Presence → Vibrance** a little.
- **Curves** (L): a gentle S-curve. Skin sits around 55–75 % of the curve.

## 3. Skin, one automatic pass (the biggest time saver)

In **Adjustments → Effects → Spatial → Skin**:

1. **Skin found by: Both** (landmarks + AI parsing). It is the most precise on hair edges, beards
   and glasses.
2. Pick the method:
   - **Natural (dodge & burn)**: sharp, high-resolution portraits. It keeps every pore.
   - **AI (learned)**: a series, or average skin. The models run once, then the sliders respond instantly.
   - **Renewal**, or the **Renew skin automatically** button: damaged skin (acne, texture).
3. Adjust:
   - **Spots**.
   - **Redness**: _Half way_ looks natural.
   - **Pigment spots** and **Even tone**.
   - **Under eyes**: 40 or less.
   - **Lines**: 30 or less, or the skin looks like plastic.
   - **Shine**: forehead and nose.
4. Turn on **Show a map** (Spots, Redness, Under eyes) to see what it found before you raise
   **Strength**.
5. Keep **Keep texture** high. Zoom to 100 %: if the pores disappear, lower **Strength**.

## 4. What the skin pass missed

In **Inpainting** (K), click a tool, then paint on the photo:

- **Heal**: stray hairs, leftover spots. It picks a source by itself; click **Find Another Source**
  if the texture doesn't match.
- **Clone**: hard edges (hair against the background, a collar, a glasses frame). Heal smears those.
- **Retouch**: local smoothing that keeps the texture. Use it for under the eyes, the folds beside
  the nose and neck creases. Two light passes beat one strong pass.
- **Dust Spots**: sensor dust in the sky or background.
- **Quick Eraser**: larger objects (an earring, a tag, something in the background).

## 5. AI repairs, only if needed (after steps 1–3)

Also in **Inpainting** (K):

- **Restore Face**: **only** for a soft, small or low-resolution face (group shots, missed focus).
  - Settings: **Fidelity** 70–90 keeps the identity; **Strength** 50–70.
  - On a sharp portrait it replaces the face pixels and hides Superfocus.
- **Deblur**, on the eyes and lashes only:
  - **Out of focus**: slow on a 6 GB GPU.
  - **Camera shake**.

## 6. Face-part masks (the pro step)

In **Masking** (M), add a **Face** mask, set it to _Both_, then pick the part and adjust it:

| Part                 | Settings                                                                                          |
| -------------------- | ------------------------------------------------------------------------------------------------- |
| **Iris & Pupil**     | Exposure +0.2, Clarity +10 to +20, Saturation +5. The most effective single change in a portrait. |
| **Eye Whites**       | Exposure +0.1, Saturation −20 (removes redness). Never make them pure white.                      |
| **Teeth**            | Lower the yellow saturation by about 15, Exposure +0.1.                                           |
| **Lips**             | Saturation +5 to +10.                                                                             |
| **Eyebrows / Hair**  | A little more Texture or Clarity for definition.                                                  |
| **Face Skin**        | Warmth or exposure, without touching hair or clothes.                                             |
| **Neck / Body Skin** | Match their colour to the face (a classic giveaway when they differ).                             |

## 7. Light and shape

- **Relight**, in **Adjustments → Effects → Spatial**:
  - Directional light, **Elevation** about 30–45°.
  - Low intensity and a soft **Shadow Softness**.
  - Go easy on **Shine**.
- **Liquify**, in **Inpainting** (K), last and subtle:
  - **Push** at **Pressure** 20–40 with a big brush: the jaw, a stray strand, a collar.
  - Never on the eyes.
- **Lens Blur**, in **Adjustments → Effects → Spatial**: if the background distracts.

## 8. Check and finish

- Press **B** to switch between the original and your edit (again to come back), or use
  **Before / After** in the top bar. Check the eyes and skin at
  100 %, then the whole frame. Look for plastic skin or a neck that doesn't match the face.
- Press **G** again: focus peaking should land on the eyes.
- **Export** (E). Superfocus and the repairs are applied at full resolution.

## Speed

- **Speed Edit**: hold **Z** (W on AZERTY).
  - **Q** / **D** (A / D on AZERTY) step through the sliders.
  - Drag on the photo to change the value; hold Shift for fine steps.
- **A series**: copy with **Ctrl+C**. Then right-click the other photos → **Copy & Paste Settings…**
  and paste only **Skin**, **Relight** and the global groups.
  - Skin is worked out again for each photo, so pasting it is safe.
  - Repairs and face masks stay per photo.
- **Presets** (P): save a preset with only Skin and your face-mask settings.

## Traps

1. Changing denoise or Superfocus after making repairs leaves them on the old picture.
2. Restore Face on a sharp face covers Superfocus and can change the identity.
3. **Lines** or **Under eyes** set too high gives the plastic look.
4. Superfocus without denoise brings up grain in the bokeh.
5. Liquify before skin: the skin detection follows, but it is harder to judge. Keep it last.
