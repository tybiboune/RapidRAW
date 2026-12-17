// "Affected areas" (#2059): hold Alt on a tone, Colour Mixer or Colour Grading control and the preview
// shows where that control acts, at any value including zero. The pixels it acts on keep their
// resulting colour (tonal controls: their brightness, in grey), scaled by how strongly; the rest is
// black. It is only a view: it travels with the render request, never with the adjustments, so it
// cannot reach history, sidecars, exports or caches.
//
// The Skin tool's sliders show their map the same way: Alt held on one shows the map its "Show a map" row
// would (the picture in grey, the map in magenta over it), for as long as Alt is held. So do the effects:
// the picture in grey, painted green where the effect acts (worked out in the shader for the ones it
// draws, by the effect itself for Fog, Relight, Lens Blur and Superfocus); Exposure, Whites and Blacks
// show the pixels that clip, the Parametric Curve the levels a region moves, and a mask's own sliders the
// mask alone.

export type InfluenceKind = 'hsl' | 'tone' | 'grading' | 'skin' | 'effect' | 'clip' | 'curve' | 'source' | 'mask';
const KINDS: ReadonlySet<string> = new Set([
  'hsl',
  'tone',
  'grading',
  'skin',
  'effect',
  'clip',
  'curve',
  'source',
  'mask',
]);

export interface InfluenceTarget {
  kind: InfluenceKind;
  // hsl: band * 3 + slider (0 hue, 1 saturation, 2 luminance); tone: 0 highlights, 1 shadows,
  // 2 whites, 3 blacks; grading: 0 shadows, 1 midtones, 2 highlights; skin: the number of the map shown;
  // effect: see EFFECT_INFLUENCE; clip: see CLIP_INFLUENCE; curve: see curveInfluence; source: an index
  // of SOURCE_MAPS; mask: unused (the mask being edited)
  index: number;
  label: string;
}

export const TONE_INFLUENCE = { highlights: 0, shadows: 1, whites: 2, blacks: 3 } as const;
export const GRADING_INFLUENCE = { shadows: 0, midtones: 1, highlights: 2 } as const;
export const HSL_INFLUENCE_PROPERTIES = ['hue', 'saturation', 'luminance'] as const;
export const EFFECT_INFLUENCE = {
  sharpness: 0,
  clarity: 1,
  structure: 2,
  dehaze: 3,
  glow: 4,
  halation: 5,
  flare: 6,
  vignette: 7,
  vibrance: 8,
  saturation: 9,
} as const;
export const CLIP_INFLUENCE = { exposure: 0, whites: 1, blacks: 2 } as const;
// the effects that draw their own map before the shader, by the name the renderer knows them by
export const SOURCE_MAPS = ['fog', 'relight', 'lensBlur', 'superfocus'] as const;
const CURVE_REGIONS = ['blackLevel', 'shadows', 'darks', 'lights', 'highlights', 'whiteLevel'] as const;
const CURVE_CHANNELS = ['luma', 'red', 'green', 'blue'] as const;

// a target for a control that only exists on the global adjustments, or none inside a mask
const unlessMask =
  <K extends InfluenceKind, N extends string>(kind: K, index: (name: N) => number) =>
  (name: N, label: string, isForMask = false): InfluenceTarget | undefined =>
    isForMask ? undefined : { kind, index: index(name), label };

export const effectInfluence = unlessMask('effect', (name: keyof typeof EFFECT_INFLUENCE) => EFFECT_INFLUENCE[name]);
export const clipInfluence = unlessMask('clip', (name: keyof typeof CLIP_INFLUENCE) => CLIP_INFLUENCE[name]);
export const sourceInfluence = unlessMask('source', (name: (typeof SOURCE_MAPS)[number]) => SOURCE_MAPS.indexOf(name));
export const maskInfluence = (label: string): InfluenceTarget => ({ kind: 'mask', index: 0, label });

// a Parametric Curve region: its number, its channel and the three splits, packed for the shader
export const curveInfluence = (
  region: string,
  channel: string,
  splits: [number, number, number],
  label: string,
): InfluenceTarget | undefined => {
  const r = CURVE_REGIONS.indexOf(region as (typeof CURVE_REGIONS)[number]);
  const c = Math.max(0, CURVE_CHANNELS.indexOf(channel as (typeof CURVE_CHANNELS)[number]));
  if (r < 0) return undefined;
  const [s1, s2, s3] = splits.map((v) => Math.min(127, Math.max(0, Math.round(v))));
  return { kind: 'curve', index: r | (c << 3) | (s1 << 5) | (s2 << 12) | (s3 << 19), label };
};

// what the renderer is sent for a target: the shader's own views as they are; a map an effect draws
// itself as a plain view (the effect is told in the adjustments); the mask alone needs no render
export const renderedInfluence = (target: InfluenceTarget | null) => {
  if (!target || target.kind === 'mask') return null;
  if (target.kind === 'skin' || target.kind === 'source') return { kind: 'view', index: 0 };
  return { kind: target.kind, index: target.index };
};

const ATTRIBUTE = 'data-influence';
const LABEL_ATTRIBUTE = 'data-influence-label';

export const influenceAttributes = (target?: InfluenceTarget | null): Record<string, string> =>
  target ? { [ATTRIBUTE]: `${target.kind}:${target.index}`, [LABEL_ATTRIBUTE]: target.label } : {};

export const influenceTargetOf = (element: EventTarget | null): InfluenceTarget | null => {
  if (!(element instanceof Element)) return null;
  const host = element.closest(`[${ATTRIBUTE}]`);
  const [kind, index] = host?.getAttribute(ATTRIBUTE)?.split(':') ?? [];
  if (!kind || !KINDS.has(kind)) return null;
  return { kind: kind as InfluenceKind, index: Number(index), label: host?.getAttribute(LABEL_ATTRIBUTE) ?? '' };
};

export const sameInfluence = (a: InfluenceTarget | null, b: InfluenceTarget | null) =>
  a === b || (!!a && !!b && a.kind === b.kind && a.index === b.index && a.label === b.label);
