import { useState, useEffect, useRef, useMemo, ReactNode, memo } from 'react';
import { useTranslation } from 'react-i18next';
import { invoke } from '@tauri-apps/api/core';
import { toast } from 'react-toastify';
import { Loader2, Circle, Hexagon, Octagon, Aperture, Plus, X, CopyPlus, Trash2 } from 'lucide-react';
import { v4 as uuidv4 } from 'uuid';
import Slider, { SliderChangeEvent } from '../ui/Slider';
import Switch from '../ui/Switch';
import {
  Adjustments,
  Effect,
  CreativeAdjustment,
  RelightLight,
  getAdjustmentToolOrder,
  getHiddenAdjustmentTools,
  createRelightLight,
  getRelightLightColor,
  MotionBlurLayer,
  MotionBlurType,
  areSectionPropsEqual,
} from '../../utils/adjustments';
import Dropdown from '../ui/Dropdown';
import SegmentedControl from '../ui/SegmentedControl';
import LUTControl from './LUTControl';
import ColorField from '../ui/ColorField';
import { ColorSwatch } from './Color';
import { AppSettings } from '../../types/settings';
import Text from '../ui/Text';
import AdjustmentSubSection from './AdjustmentSubSection';
import { TextVariants } from '../../types/typography';
import { FACE_METHODS } from '../panel/right/Masks';
import type { InfluenceTarget } from '../../utils/influencePreview';
import { effectInfluence, sourceInfluence } from '../../utils/influencePreview';

// The ways the one-button skin retouch can work: the "one-minute" renewal (median base and a new grain), or a
// natural dodge & burn that evens the light and shade and keeps every pore.
const SKIN_RETOUCH_METHODS = ['renewal', 'dodgeBurn', 'ai'] as const;

// The maps the preview can show in place of the picture, by the number the backend knows them by
// (skin_method.rs): the Skin tool's own, then those of each retouch method.
const SKIN_TOOL_MAPS = [
  [0, 'off'],
  [1, 'skin'],
  [2, 'spots'],
  [3, 'redness'],
  [4, 'pigment'],
  [5, 'lines'],
  [6, 'underEye'],
  [7, 'shine'],
] as const;
const SKIN_RETOUCH_MAPS = {
  renewal: [[10, 'renewal']],
  dodgeBurn: [
    [11, 'dodgeBurn'],
    [12, 'dodgeBurnSpots'],
    [13, 'dodgeBurnKept'],
  ],
  ai: [[14, 'aiRetouch']],
} as const;
import { DepthRangePicker } from './DepthRangePicker';
import DepthScope, { DepthMapKey } from './depthScope/DepthScope';
import { ScenePatch } from './depthScope/scene';
import { selectAiModelDownloadStatus, useProcessStore } from '../../store/useProcessStore';
import { useSettingsStore } from '../../store/useSettingsStore';
import { canvasToolState, useEditorStore } from '../../store/useEditorStore';
import { useContextMenu } from '../../context/ContextMenuContext';
import { useSliderKeyframe } from '../../context/SliderKeyframeContext';
import { useEditorActions } from '../../hooks/useEditorActions';
import {
  CLIP_MAPS,
  ClipMaps,
  MapKind,
  dismissClipMaps,
  prepareClipMaps,
  useAdjustmentLayerTarget,
  useClipMaps,
  useShutterScope,
} from '../../store/videoIntegration';

interface EffectsPanelProps {
  adjustments: Adjustments;
  isForMask?: boolean;
  setAdjustments(adjustments: Partial<Adjustments> | ((prev: Adjustments) => Adjustments)): void;
  handleLutSelect(path: string, isSceneReferred: boolean): void;
  appSettings: AppSettings | null;
  onDragStateChange?: (isDragging: boolean) => void;
}

interface BokehShapeSwitchProps {
  selectedShape: string;
  onShapeChange: (shape: string) => void;
}

const BokehShapeSwitch = ({ selectedShape, onShapeChange }: BokehShapeSwitchProps) => {
  const { t } = useTranslation();
  const [isLabelHovered, setIsLabelHovered] = useState(false);

  const shapeOptions = useMemo(
    () => [
      { id: 'circle', icon: Circle, label: t('adjustments.effects.bokehCircular') },
      { id: 'hexagon', icon: Hexagon, label: t('adjustments.effects.bokehHexagonal') },
      { id: 'octagon', icon: Octagon, label: t('adjustments.effects.bokehOctagonal') },
      { id: 'ring', icon: Aperture, label: t('adjustments.effects.bokehRing') },
    ],
    [t],
  );

  const handleReset = () => {
    onShapeChange('circle');
  };

  return (
    <div className="flex flex-col gap-2 mt-3">
      <div
        className="grid w-fit cursor-pointer"
        onClick={handleReset}
        onMouseEnter={() => setIsLabelHovered(true)}
        onMouseLeave={() => setIsLabelHovered(false)}
      >
        <Text
          variant={TextVariants.label}
          aria-hidden={isLabelHovered}
          className={`col-start-1 row-start-1 text-text-secondary select-none transition-opacity duration-200 ease-in-out ${
            isLabelHovered ? 'opacity-0' : 'opacity-100'
          }`}
        >
          {t('adjustments.effects.bokehShape')}
        </Text>
        <Text
          variant={TextVariants.label}
          aria-hidden={!isLabelHovered}
          className={`col-start-1 row-start-1 text-accent! select-none transition-opacity duration-200 ease-in-out pointer-events-none ${
            isLabelHovered ? 'opacity-100' : 'opacity-0'
          }`}
        >
          {t('ui.slider.reset')}
        </Text>
      </div>

      <SegmentedControl iconOnly options={shapeOptions} value={selectedShape} onChange={onShapeChange} />
    </div>
  );
};

const hasMap = (map: string | null | undefined) => !!map && map !== CLIP_MAPS;

const RING_RADIUS = 6;
const RING_LENGTH = 2 * Math.PI * RING_RADIUS;
const STARTING_BLUR_AMOUNT = 25;

const ProgressRing = ({ progress }: { progress: number }) => (
  <svg width={16} height={16} viewBox="0 0 16 16" className="shrink-0 -rotate-90">
    <circle cx={8} cy={8} r={RING_RADIUS} fill="none" strokeWidth={2} className="stroke-card-active" />
    <circle
      cx={8}
      cy={8}
      r={RING_RADIUS}
      fill="none"
      strokeWidth={2}
      strokeLinecap="round"
      strokeDasharray={RING_LENGTH}
      strokeDashoffset={RING_LENGTH * (1 - progress)}
      className="stroke-accent transition-[stroke-dashoffset] duration-300"
    />
  </svg>
);

const MapGenerationStatus = ({ label, progress }: { label: string; progress?: number }) => {
  const { t } = useTranslation();
  const aiModelDownloadStatus = useProcessStore(selectAiModelDownloadStatus);
  const measured = !aiModelDownloadStatus && !!progress;

  return (
    <div className="flex flex-col items-center justify-center gap-1 p-4 text-text-secondary text-center">
      <div className="flex items-center gap-2">
        {measured ? <ProgressRing progress={progress} /> : <Loader2 size={16} className="animate-spin shrink-0" />}
        <Text variant={TextVariants.label}>
          {aiModelDownloadStatus ? t('editor.masks.settings.aiModelDownloading') : label}
        </Text>
        {measured && (
          <Text variant={TextVariants.label} className="tabular-nums">
            {Math.round(progress * 100)}%
          </Text>
        )}
      </div>
      {aiModelDownloadStatus && (
        <Text variant={TextVariants.small} className="text-accent">
          {aiModelDownloadStatus}
        </Text>
      )}
    </div>
  );
};

interface SpatialEffectProps {
  blocked?: string;
  children: ReactNode;
  enabled: boolean;
  label: string;
  onToggle(enabled: boolean): void;
}

export const SpatialEffect = ({ blocked, children, enabled, label, onToggle }: SpatialEffectProps) => {
  return (
    <div>
      <Switch label={label} checked={enabled} disabled={!!blocked && !enabled} tooltip={blocked} onChange={onToggle} />

      <div
        className={`grid transition-all duration-300 ease-in-out ${
          enabled ? 'grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0'
        }`}
      >
        <div className="overflow-hidden">
          <div className="space-y-4 mt-4 mb-1 pl-2 border-l-2 border-card-active transition-opacity duration-300">
            {children}
          </div>
        </div>
      </div>
    </div>
  );
};

function EffectsPanel({
  adjustments,
  setAdjustments,
  isForMask = false,
  handleLutSelect,
  appSettings,
  onDragStateChange,
}: EffectsPanelProps) {
  const { t } = useTranslation();
  const [isGeneratingDepth, setIsGeneratingDepth] = useState(false);
  const [isGeneratingFaceMap, setIsGeneratingFaceMap] = useState(false);
  const [isGeneratingWrinkleMap, setIsGeneratingWrinkleMap] = useState(false);
  const [isGeneratingBlemishMap, setIsGeneratingBlemishMap] = useState(false);
  const [isGeneratingAiRetouch, setIsGeneratingAiRetouch] = useState(false);
  const selectedImagePath = useEditorStore((state) => state.selectedImage?.path ?? null);
  const skinMapView = useEditorStore((state) => state.skinMapView);
  const [isGeneratingNormals, setIsGeneratingNormals] = useState(false);
  const [isGeneratingFogDepth, setIsGeneratingFogDepth] = useState(false);
  const [isGeneratingMotionDepth, setIsGeneratingMotionDepth] = useState(false);
  const [hoveredLightId, setHoveredLightId] = useState<string | null>(null);
  const motionBlurDepthMap = useEditorStore((state) => state.adjustments.motionBlurDepthMap);
  const { setAdjustments: setImageAdjustments } = useEditorActions();
  const isRelightPickerActive = useEditorStore((state) => state.isRelightPickerActive);
  const activeRelightLightId = useEditorStore((state) => state.activeRelightLightId);
  const setEditor = useEditorStore((state) => state.setEditor);
  const { showContextMenu } = useContextMenu();
  const sliderKeyframes = useSliderKeyframe();
  const needsFootage = useAdjustmentLayerTarget() ? t('adjustments.effects.needsFootage') : undefined;
  const depthMaps = useClipMaps(
    'depth',
    !!(adjustments.lensBlurEnabled || adjustments.fogEnabled || adjustments.motionBlurDepthEnabled),
  );
  const normalMaps = useClipMaps('surfaces', !!adjustments.relightEnabled);
  const focusOnReady = useRef(false);

  // The skin tools work inside the face the masking already finds, so the first thing switching them
  // on does is ask for that one map. Nothing is applied by it: every slider still starts at zero.
  const handleGenerateFaceMap = async (method?: string) => {
    setIsGeneratingFaceMap(true);
    try {
      // the face skin, and the two maps that say where a face folds and where it shades under the eyes
      const maps: { faceMap: string; linesMap: string; underEyeMap: string } = await invoke(
        'generate_full_image_face_map',
        {
          jsAdjustments: adjustments,
          path: selectedImagePath,
          method: method ?? adjustments.skinFaceMethod ?? 'landmarks',
        },
      );
      setAdjustments((prev: Partial<Adjustments>) => ({
        ...prev,
        skinFaceMap: maps.faceMap,
        skinLinesMap: maps.linesMap,
        skinUnderEyeMap: maps.underEyeMap,
      }));
    } catch (e) {
      toast.error(`Failed to find a face: ${e}`);
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, skinEnabled: false }));
    } finally {
      setIsGeneratingFaceMap(false);
    }
  };

  // The lines can be read from the FFHQ-Wrinkle model instead of from the curvature of the brightness.
  // Its map is asked for once, the first time this is switched on for a picture, and kept with the edit.
  const handleGenerateWrinkleMap = async () => {
    setIsGeneratingWrinkleMap(true);
    try {
      const b64: string = await invoke('generate_full_image_wrinkle_map', {
        jsAdjustments: adjustments,
        path: selectedImagePath,
      });
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, skinLinesAiMap: b64 }));
    } catch (e) {
      toast.error(`Failed to find the lines: ${e}`);
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, skinLinesAi: false }));
    } finally {
      setIsGeneratingWrinkleMap(false);
    }
  };

  const handleLinesAiToggle = (enabled: boolean) => {
    handleAdjustmentChange(Effect.SkinLinesAi, enabled);
    if (enabled && !adjustments.skinLinesAiMap) {
      handleGenerateWrinkleMap();
    }
  };

  // The spots can be read from ABPN's blemish detector instead of from the shape of the brightness, the
  // same way: its map is asked for the first time this is switched on and kept with the edit.
  const handleGenerateBlemishMap = async () => {
    setIsGeneratingBlemishMap(true);
    try {
      const b64: string = await invoke('generate_full_image_blemish_map', {
        jsAdjustments: adjustments,
        path: selectedImagePath,
      });
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, skinSpotsAiMap: b64 }));
    } catch (e) {
      toast.error(`Failed to find the spots: ${e}`);
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, skinSpotsAi: false }));
    } finally {
      setIsGeneratingBlemishMap(false);
    }
  };

  const handleSpotsAiToggle = (enabled: boolean) => {
    handleAdjustmentChange(Effect.SkinSpotsAi, enabled);
    if (enabled && !adjustments.skinSpotsAiMap) {
      handleGenerateBlemishMap();
    }
  };

  // The skin can be found by the landmarks, by the AI face parser, or by both: a change finds it again.
  const handleSkinFaceMethodChange = (method: string) => {
    if (method === (adjustments.skinFaceMethod ?? 'landmarks')) return;
    // the method is a word: handleAdjustmentChange reads numbers and would turn it into NaN
    setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, [Effect.SkinFaceMethod]: method }));
    handleGenerateFaceMap(method);
  };

  // The one-button retouch: it works out everything else from the picture, so all this does is ask for it.
  const handleAutoRenew = () => {
    setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, skinRenewal: 70, skinRenewalTexture: 50 }));
  };

  // The learned retouch runs its three models once, on the faces found, and keeps their two maps with the edit:
  // the slider only lays them on.
  const handleGenerateAiRetouch = async () => {
    setIsGeneratingAiRetouch(true);
    try {
      const maps: { blendMap: string; spotsMap: string } = await invoke('generate_ai_skin_retouch', {
        jsAdjustments: adjustments,
        path: selectedImagePath,
      });
      setAdjustments((prev: Partial<Adjustments>) => ({
        ...prev,
        skinAiBlendMap: maps.blendMap,
        skinAiSpotsMap: maps.spotsMap,
      }));
    } catch (e) {
      toast.error(`Failed to retouch the skin with AI: ${e}`);
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, [Effect.SkinRenewMethod]: 'renewal' }));
    } finally {
      setIsGeneratingAiRetouch(false);
    }
  };

  const skinRetouchMethod = adjustments.skinRenewMethod ?? 'renewal';
  // Alt held on a Skin slider shows the map of what that slider acts on, as its "Show a map" row would
  const skinMapOf = (map: number | undefined, label: string): InfluenceTarget | undefined =>
    isForMask || !map ? undefined : { kind: 'skin', index: map, label: `${t('adjustments.effects.skin')} · ${label}` };
  const retouchMap = { renewal: 10, dodgeBurn: 11, ai: 14 }[skinRetouchMethod as string];
  const handleSkinRetouchMethodChange = (method: string) => {
    if (method === skinRetouchMethod) return;
    // a word, which handleAdjustmentChange would read as a number
    setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, [Effect.SkinRenewMethod]: method }));
    // a map of the other method has nothing to show any more
    if (skinMapView >= 10) setEditor({ skinMapView: 0 });
    if (method === 'ai' && (!adjustments.skinAiBlendMap || !adjustments.skinAiSpotsMap)) {
      handleGenerateAiRetouch();
    }
  };

  // A map is for this picture only, and only while it is being looked at.
  useEffect(() => () => setEditor({ skinMapView: 0 }), [selectedImagePath, setEditor]);

  const handleSkinToggle = (enabled: boolean) => {
    if (!enabled) setEditor({ skinMapView: 0 });
    handleAdjustmentChange(Effect.SkinEnabled, enabled);
    // an edit saved before the lines and under-eye maps existed has a face map but not those
    if (enabled && (!adjustments.skinFaceMap || !adjustments.skinLinesMap)) {
      handleGenerateFaceMap();
    }
  };

  const handleGenerateLensBlurDepthMap = async () => {
    setIsGeneratingDepth(true);
    try {
      const b64: string = await invoke('generate_full_image_depth_map', { jsAdjustments: adjustments });
      setAdjustments((prev: Partial<Adjustments>) => ({
        ...prev,
        lensBlurDepthMap: b64,
      }));
    } catch (e) {
      toast.error(`Failed to generate depth map: ${e}`);
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, lensBlurEnabled: false }));
    } finally {
      setIsGeneratingDepth(false);
    }
  };

  const handleGenerateRelightNormalMap = async () => {
    setIsGeneratingNormals(true);
    try {
      const b64: string = await invoke('generate_relight_normal_map', { jsAdjustments: adjustments });
      setAdjustments((prev: Partial<Adjustments>) => ({
        ...prev,
        relightNormalMap: b64,
      }));
      const { relightEnabled, relightLights } = useEditorStore.getState().adjustments;
      if (relightEnabled) {
        focusRelightLight(relightLights);
      }
    } catch (e) {
      toast.error(`Failed to generate normal map: ${e}`);
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, relightEnabled: false }));
    } finally {
      setIsGeneratingNormals(false);
    }
  };

  const handleGenerateFogDepthMap = async () => {
    setIsGeneratingFogDepth(true);
    try {
      const b64: string = await invoke('generate_full_image_depth_map', { jsAdjustments: adjustments });
      setAdjustments((prev: Partial<Adjustments>) => ({
        ...prev,
        fogDepthMap: b64,
      }));
    } catch (e) {
      toast.error(`Failed to generate depth map: ${e}`);
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, fogEnabled: false }));
    } finally {
      setIsGeneratingFogDepth(false);
    }
  };

  const handleGenerateMotionBlurDepthMap = async () => {
    setIsGeneratingMotionDepth(true);
    try {
      const b64: string = await invoke('generate_full_image_depth_map', {
        jsAdjustments: useEditorStore.getState().adjustments,
      });
      setImageAdjustments((prev: Adjustments) => ({
        ...prev,
        motionBlurDepthMap: b64,
      }));
    } catch (e) {
      toast.error(`Failed to generate depth map: ${e}`);
      setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, motionBlurDepthEnabled: false }));
    } finally {
      setIsGeneratingMotionDepth(false);
    }
  };

  const handleScenePatch = (patch: ScenePatch) => {
    setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, ...patch }));
  };

  const handleAdjustmentChange = (key: string, value: boolean | number | string) => {
    const numericValue = typeof value === 'boolean' ? value : parseInt(String(value), 10);
    setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, [key]: numericValue }));
  };

  const handleLutIntensityChange = (intensity: number) => {
    setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, lutIntensity: intensity }));
  };

  const handleLutClear = () => {
    setAdjustments((prev: Partial<Adjustments>) => ({
      ...prev,
      lutPath: null,
      lutName: null,
      lutData: null,
      lutSize: 0,
      lutIntensity: 100,
      lutIsSceneReferred: false,
    }));
  };

  const enableClipMaps = (
    kind: MapKind,
    key: DepthMapKey,
    enabledKey: Effect | null,
    set: (update: (prev: Adjustments) => Adjustments) => void = setAdjustments,
  ) => {
    prepareClipMaps(kind, false);
    set((prev) => ({ ...prev, ...(enabledKey && { [enabledKey]: true }), [key]: prev[key] || CLIP_MAPS }));
  };

  const handleLensBlurToggle = (enabled: boolean) => {
    if (enabled && depthMaps) return enableClipMaps('depth', 'lensBlurDepthMap', Effect.LensBlurEnabled);
    handleAdjustmentChange(Effect.LensBlurEnabled, enabled);
    if (enabled && !hasMap(adjustments.lensBlurDepthMap)) {
      handleGenerateLensBlurDepthMap();
    }
  };

  const handleFogToggle = (enabled: boolean) => {
    if (enabled && depthMaps) return enableClipMaps('depth', 'fogDepthMap', Effect.FogEnabled);
    handleAdjustmentChange(Effect.FogEnabled, enabled);
    if (enabled && !hasMap(adjustments.fogDepthMap)) {
      handleGenerateFogDepthMap();
    }
  };

  const handleMotionBlurDepthToggle = (enabled: boolean) => {
    handleAdjustmentChange(Effect.MotionBlurDepthEnabled, enabled);
    if (enabled && depthMaps) {
      enableClipMaps('depth', 'motionBlurDepthMap', null, setImageAdjustments);
    } else if (enabled && !hasMap(motionBlurDepthMap)) {
      handleGenerateMotionBlurDepthMap();
    }
  };

  const handleRelightToggle = (enabled: boolean) => {
    focusOnReady.current = false;
    if (enabled && normalMaps) {
      enableClipMaps('surfaces', 'relightNormalMap', Effect.RelightEnabled);
      focusOnReady.current = true;
      return;
    }
    handleAdjustmentChange(Effect.RelightEnabled, enabled);
    if (!enabled) {
      setEditor({ isRelightPickerActive: false });
    } else if (!hasMap(adjustments.relightNormalMap)) {
      handleGenerateRelightNormalMap();
    } else {
      focusRelightLight(adjustments.relightLights);
    }
  };

  useEffect(() => {
    if (!normalMaps?.ready || !adjustments.relightEnabled || !focusOnReady.current) return;
    focusOnReady.current = false;
    focusRelightLight(adjustments.relightLights);
  }, [normalMaps?.ready, adjustments.relightEnabled]);

  const failedMaps = (kind: MapKind, maps: ClipMaps | null, effects: Partial<Adjustments>) => {
    if (!maps?.failed) return;
    dismissClipMaps(kind);
    setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, ...effects }));
  };

  useEffect(
    () => failedMaps('depth', depthMaps, { lensBlurEnabled: false, fogEnabled: false, motionBlurDepthEnabled: false }),
    [depthMaps?.failed],
  );

  useEffect(() => failedMaps('surfaces', normalMaps, { relightEnabled: false }), [normalMaps?.failed]);

  const mapStatus = (generating: boolean, maps: ClipMaps | null, label: string) => {
    if (generating) return <MapGenerationStatus label={label} />;
    if (!maps || maps.ready) return null;
    return <MapGenerationStatus label={t('adjustments.effects.analyzingClip')} progress={maps.progress ?? 0} />;
  };

  const relightLights: Array<RelightLight> = adjustments.relightLights || [];
  const activeLight = relightLights.find((light) => light.id === activeRelightLightId);

  const handleSelectLight = (id: string) => {
    if (activeLight?.id === id && isRelightPickerActive) {
      setEditor({ isRelightPickerActive: false });
      return;
    }
    setEditor({
      activeRelightLightId: id,
      ...canvasToolState({ isRelightPickerActive: true }),
    });
  };

  const handleAddLight = () => {
    const light = createRelightLight(0.5, 0.5);
    setAdjustments((prev: Partial<Adjustments>) => ({
      ...prev,
      relightLights: [...(prev.relightLights || []), light],
    }));
    setEditor({
      activeRelightLightId: light.id,
      ...canvasToolState({ isRelightPickerActive: true }),
    });
  };

  const focusRelightLight = (lights: Array<RelightLight> = []) => {
    if (!lights.length) {
      handleAddLight();
      return;
    }
    setEditor({
      activeRelightLightId: lights[0].id,
      ...canvasToolState({ isRelightPickerActive: true }),
    });
  };

  const handleLightPatch = (patch: Partial<RelightLight>) => {
    setAdjustments((prev: Partial<Adjustments>) => ({
      ...prev,
      relightLights: (prev.relightLights || []).map((light: RelightLight) =>
        light.id === activeRelightLightId ? { ...light, ...patch } : light,
      ),
    }));
  };

  const handleLightChange = (key: keyof RelightLight, value: number | string) => handleLightPatch({ [key]: value });

  const lightPath = (key: keyof RelightLight) => `relightLights.#${activeRelightLightId}.${key}`;

  const lightSlider = (key: keyof RelightLight) => ({
    resetKey: lightPath(key),
    onChange: (e: SliderChangeEvent) => handleLightChange(key, parseInt(String(e.target.value), 10)),
  });

  const positionKeyframe = activeLight && sliderKeyframes?.render([lightPath('x'), lightPath('y')]);

  const handleRemoveLight = (id: string) => {
    setAdjustments((prev: Partial<Adjustments>) => ({
      ...prev,
      relightLights: (prev.relightLights || []).filter((light: RelightLight) => light.id !== id),
    }));
    if (id === activeRelightLightId) {
      setEditor({ activeRelightLightId: null, isRelightPickerActive: false });
    }
  };

  const handleDuplicateLight = (id: string) => {
    const source = relightLights.find((light) => light.id === id);
    if (!source) return;
    const light = { ...source, id: uuidv4() };
    setAdjustments((prev: Partial<Adjustments>) => {
      const lights = prev.relightLights || [];
      const index = lights.findIndex((l: RelightLight) => l.id === id);
      return { ...prev, relightLights: [...lights.slice(0, index + 1), light, ...lights.slice(index + 1)] };
    });
    setEditor({
      activeRelightLightId: light.id,
      ...canvasToolState({ isRelightPickerActive: true }),
    });
  };

  const handleLightContextMenu = (e: React.MouseEvent, id: string) => {
    e.preventDefault();
    e.stopPropagation();
    showContextMenu(e.clientX, e.clientY, [
      {
        label: t('adjustments.effects.relightDuplicateLight'),
        icon: CopyPlus,
        onClick: () => handleDuplicateLight(id),
      },
      {
        label: t('adjustments.effects.relightRemoveLight'),
        icon: Trash2,
        isDestructive: true,
        onClick: () => handleRemoveLight(id),
      },
    ]);
  };

  const isAiFree = useSettingsStore((s) => s.appSettings?.aiProvider === 'ai-free');
  const shutterScope = useShutterScope();
  const offersShutter = !!shutterScope && !isForMask;
  const blurUntouched =
    offersShutter &&
    (adjustments.motionBlurType ?? 'linear') === 'linear' &&
    !adjustments.motionBlurAmount &&
    !adjustments.motionBlurDepthEnabled;
  const motionBlurType = blurUntouched ? 'shutter' : (adjustments.motionBlurType ?? 'linear');
  const isShutter = motionBlurType === 'shutter';
  const footageSwitch = isShutter && shutterScope === 'both';
  const blursFootage =
    !isShutter || (shutterScope !== 'animation' && (!footageSwitch || adjustments.motionBlurFootage !== false));
  const hiddenTools = getHiddenAdjustmentTools(appSettings?.adjustmentLayout);
  const toolOrder = getAdjustmentToolOrder('effects', appSettings?.adjustmentLayout?.toolOrder);

  return (
    <div className="flex flex-col gap-4">
      {!hiddenTools.includes('creative') && (
        <AdjustmentSubSection
          id="creative"
          order={toolOrder.indexOf('creative')}
          title={t('adjustments.effects.creative')}
        >
          <Slider
            resetKey="glowAmount"
            influence={effectInfluence('glow', t('adjustments.effects.glow'), isForMask)}
            label={t('adjustments.effects.glow')}
            max={100}
            min={0}
            onChange={(e: SliderChangeEvent) => handleAdjustmentChange(CreativeAdjustment.GlowAmount, e.target.value)}
            step={1}
            value={adjustments.glowAmount}
            onDragStateChange={onDragStateChange}
          />

          <Slider
            resetKey="halationAmount"
            influence={effectInfluence('halation', t('adjustments.effects.halation'), isForMask)}
            label={t('adjustments.effects.halation')}
            max={100}
            min={0}
            onChange={(e: SliderChangeEvent) =>
              handleAdjustmentChange(CreativeAdjustment.HalationAmount, e.target.value)
            }
            step={1}
            value={adjustments.halationAmount}
            onDragStateChange={onDragStateChange}
          />

          {!isForMask && (
            <Slider
              resetKey="flareAmount"
              influence={effectInfluence('flare', t('adjustments.effects.lightFlares'), isForMask)}
              label={t('adjustments.effects.lightFlares')}
              max={100}
              min={0}
              onChange={(e: SliderChangeEvent) =>
                handleAdjustmentChange(CreativeAdjustment.FlareAmount, e.target.value)
              }
              step={1}
              value={adjustments.flareAmount}
              onDragStateChange={onDragStateChange}
            />
          )}
        </AdjustmentSubSection>
      )}

      {!hiddenTools.includes('motionBlur') && (
        <AdjustmentSubSection
          id="motionBlur"
          order={toolOrder.indexOf('motionBlur')}
          title={t('adjustments.effects.motionBlur')}
        >
          <div className="space-y-4">
            {isShutter ? (
              <Slider
                resetKey="motionBlurShutter"
                label={t('adjustments.effects.motionBlurShutter')}
                max={720}
                min={0}
                onChange={(e: SliderChangeEvent) => {
                  if (blurUntouched)
                    setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, [Effect.MotionBlurType]: 'shutter' }));
                  handleAdjustmentChange(Effect.MotionBlurShutter, e.target.value);
                }}
                step={1}
                suffix="°"
                value={blurUntouched ? 0 : (adjustments.motionBlurShutter ?? 0)}
                onDragStateChange={onDragStateChange}
                fillOrigin="min"
              />
            ) : (
              <Slider
                resetKey="motionBlurAmount"
                label={t('adjustments.effects.amount')}
                max={100}
                min={0}
                onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.MotionBlurAmount, e.target.value)}
                step={1}
                value={adjustments.motionBlurAmount ?? 0}
                onDragStateChange={onDragStateChange}
              />
            )}

            {motionBlurType === 'linear' && (
              <Slider
                resetKey="motionBlurAngle"
                label={t('adjustments.effects.motionBlurAngle')}
                max={90}
                min={-90}
                onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.MotionBlurAngle, e.target.value)}
                step={1}
                suffix="°"
                value={adjustments.motionBlurAngle ?? 0}
                onDragStateChange={onDragStateChange}
              />
            )}

            {footageSwitch && (
              <Switch
                label={t('adjustments.effects.motionBlurFootage')}
                tooltip={t('adjustments.effects.motionBlurFootageTooltip')}
                checked={adjustments.motionBlurFootage !== false}
                onChange={(footage: boolean) =>
                  setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, [Effect.MotionBlurFootage]: footage }))
                }
              />
            )}

            {blursFootage && (
              <Slider
                resetKey="motionBlurHighlights"
                label={t('adjustments.effects.motionBlurHighlights')}
                max={100}
                min={0}
                defaultValue={30}
                onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.MotionBlurHighlights, e.target.value)}
                step={1}
                value={adjustments.motionBlurHighlights ?? 30}
                onDragStateChange={onDragStateChange}
                fillOrigin="min"
              />
            )}

            <div>
              <Text variant={TextVariants.label} className="mb-2 block">
                {t('adjustments.effects.motionBlurType')}
              </Text>
              <Dropdown<MotionBlurType>
                options={[
                  ...(offersShutter || isShutter
                    ? [{ label: t('adjustments.effects.motionBlurTypes.shutter'), value: 'shutter' as const }]
                    : []),
                  { label: t('adjustments.effects.motionBlurTypes.linear'), value: 'linear' },
                  { label: t('adjustments.effects.motionBlurTypes.zoom'), value: 'zoom' },
                  { label: t('adjustments.effects.motionBlurTypes.spin'), value: 'spin' },
                  ...(isForMask
                    ? [{ label: t('adjustments.effects.motionBlurTypes.smooth'), value: 'smooth' as const }]
                    : []),
                ]}
                value={motionBlurType}
                onChange={(value) =>
                  setAdjustments((prev: Partial<Adjustments>) => ({
                    ...prev,
                    [Effect.MotionBlurType]: value,
                    ...(blurUntouched && value !== 'shutter'
                      ? { [Effect.MotionBlurAmount]: STARTING_BLUR_AMOUNT }
                      : {}),
                  }))
                }
              />
            </div>

            {isForMask && motionBlurType !== 'spin' && motionBlurType !== 'smooth' && (
              <div>
                <Text variant={TextVariants.label} className="mb-2 block">
                  {t('adjustments.effects.motionBlurLayer')}
                </Text>
                <Dropdown<MotionBlurLayer>
                  options={[
                    { label: t('adjustments.effects.motionBlurLayers.auto'), value: 'auto' },
                    { label: t('adjustments.effects.motionBlurLayers.subject'), value: 'subject' },
                    { label: t('adjustments.effects.motionBlurLayers.panning'), value: 'panning' },
                    { label: t('adjustments.effects.motionBlurLayers.uniform'), value: 'uniform' },
                  ]}
                  value={adjustments.motionBlurLayer ?? 'auto'}
                  onChange={(value) =>
                    setAdjustments((prev: Partial<Adjustments>) => ({ ...prev, [Effect.MotionBlurLayer]: value }))
                  }
                />
              </div>
            )}

            {!isAiFree && motionBlurType !== 'spin' && !isShutter && (
              <SpatialEffect
                blocked={needsFootage}
                enabled={!!adjustments.motionBlurDepthEnabled}
                label={t('adjustments.effects.motionBlurDepth')}
                onToggle={handleMotionBlurDepthToggle}
              >
                {mapStatus(isGeneratingMotionDepth, depthMaps, t('editor.ai.generatingDepthMap')) ?? (
                  <>
                    {adjustments.motionBlurDepthEnabled && (
                      <DepthScope
                        mapKey="motionBlurDepthMap"
                        scene={{
                          kind: 'motion',
                          amount: adjustments.motionBlurAmount ?? 0,
                          parallax: adjustments.motionBlurDepth ?? 50,
                          angle: adjustments.motionBlurAngle ?? 0,
                          radial: adjustments.motionBlurType === 'zoom',
                        }}
                      />
                    )}
                    <Slider
                      resetKey="motionBlurDepth"
                      label={t('adjustments.effects.amount')}
                      max={100}
                      min={0}
                      defaultValue={50}
                      onChange={(e: SliderChangeEvent) =>
                        handleAdjustmentChange(Effect.MotionBlurDepth, e.target.value)
                      }
                      step={1}
                      value={adjustments.motionBlurDepth ?? 50}
                      onDragStateChange={onDragStateChange}
                      fillOrigin="min"
                    />
                  </>
                )}
              </SpatialEffect>
            )}
          </div>
        </AdjustmentSubSection>
      )}

      {!hiddenTools.includes('pixelate') && (
        <AdjustmentSubSection
          id="pixelate"
          order={toolOrder.indexOf('pixelate')}
          title={t('adjustments.effects.pixelate')}
        >
          <Slider
            resetKey="pixelateAmount"
            label={t('adjustments.effects.amount')}
            max={100}
            min={0}
            onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.PixelateAmount, e.target.value)}
            step={1}
            value={adjustments.pixelateAmount}
            onDragStateChange={onDragStateChange}
            fillOrigin="min"
          />
        </AdjustmentSubSection>
      )}

      {!isForMask && (
        <>
          {!isAiFree && !hiddenTools.includes('spatial') && (
            <AdjustmentSubSection
              id="spatial"
              order={toolOrder.indexOf('spatial')}
              title={t('adjustments.effects.spatial')}
            >
              <div className="space-y-3">
                <SpatialEffect
                  blocked={needsFootage}
                  enabled={!!adjustments.lensBlurEnabled}
                  label={t('adjustments.effects.lensBlur')}
                  onToggle={handleLensBlurToggle}
                >
                  {mapStatus(isGeneratingDepth, depthMaps, t('editor.ai.generatingDepthMap')) ?? (
                    <>
                      <Slider
                        resetKey="lensBlurAmount"
                        influence={sourceInfluence(
                          'lensBlur',
                          `${t('adjustments.effects.lensBlur')} · ${t('adjustments.effects.amount')}`,
                          isForMask,
                        )}
                        label={t('adjustments.effects.amount')}
                        max={100}
                        min={0}
                        defaultValue={40}
                        onChange={(e: SliderChangeEvent) =>
                          handleAdjustmentChange(Effect.LensBlurAmount, e.target.value)
                        }
                        step={1}
                        value={adjustments.lensBlurAmount ?? 50}
                        onDragStateChange={onDragStateChange}
                        fillOrigin="min"
                      />

                      <Slider
                        resetKey="lensBlurDiffusion"
                        influence={sourceInfluence(
                          'lensBlur',
                          `${t('adjustments.effects.lensBlur')} · ${t('adjustments.effects.lensDiffusion')}`,
                          isForMask,
                        )}
                        label={t('adjustments.effects.lensDiffusion')}
                        max={100}
                        min={0}
                        defaultValue={0}
                        onChange={(e: SliderChangeEvent) =>
                          handleAdjustmentChange(Effect.lensBlurDiffusion, e.target.value)
                        }
                        step={1}
                        value={adjustments.lensBlurDiffusion ?? 0}
                        onDragStateChange={onDragStateChange}
                      />

                      <BokehShapeSwitch
                        selectedShape={adjustments.lensBlurShape || 'circle'}
                        onShapeChange={(shapeId) =>
                          setAdjustments((prev: Partial<Adjustments>) => ({
                            ...prev,
                            [Effect.LensBlurShape]: shapeId,
                          }))
                        }
                      />

                      {adjustments.lensBlurEnabled && (
                        <DepthScope
                          mapKey="lensBlurDepthMap"
                          scene={{
                            kind: 'lensBlur',
                            minDepth: adjustments.lensBlurMinDepth ?? 10,
                            maxDepth: adjustments.lensBlurMaxDepth ?? 90,
                            minFade: adjustments.lensBlurMinFade ?? 10,
                            maxFade: adjustments.lensBlurMaxFade ?? 10,
                            amount: adjustments.lensBlurAmount ?? 50,
                          }}
                          onChange={handleScenePatch}
                          onDragStateChange={onDragStateChange}
                        />
                      )}

                      <DepthRangePicker
                        minDepth={100 - (adjustments.lensBlurMaxDepth ?? 90)}
                        maxDepth={100 - (adjustments.lensBlurMinDepth ?? 10)}
                        minFade={adjustments.lensBlurMaxFade ?? 10}
                        maxFade={adjustments.lensBlurMinFade ?? 10}
                        defaultMinDepth={10}
                        defaultMaxDepth={90}
                        defaultMinFade={10}
                        defaultMaxFade={10}
                        onChange={(values: {
                          minDepth: number;
                          maxDepth: number;
                          minFade: number;
                          maxFade: number;
                        }) => {
                          setAdjustments((prev: Partial<Adjustments>) => ({
                            ...prev,
                            lensBlurMinDepth: 100 - values.maxDepth,
                            lensBlurMaxDepth: 100 - values.minDepth,
                            lensBlurMinFade: values.maxFade,
                            lensBlurMaxFade: values.minFade,
                          }));
                        }}
                        onDragStateChange={onDragStateChange}
                      />
                    </>
                  )}
                </SpatialEffect>
                <SpatialEffect
                  enabled={!!adjustments.skinEnabled}
                  label={t('adjustments.effects.skin')}
                  onToggle={handleSkinToggle}
                >
                  {isGeneratingFaceMap ? (
                    <MapGenerationStatus label={t('adjustments.effects.skinFindingFace')} />
                  ) : (
                    <>
                      <div className="space-y-1">
                        <Text variant={TextVariants.small} className="text-text-secondary">
                          {t('adjustments.effects.skinFaceMethod')}
                        </Text>
                        <div className="flex gap-1">
                          {FACE_METHODS.map((method) => (
                            <button
                              key={method}
                              type="button"
                              onClick={() => handleSkinFaceMethodChange(method)}
                              className={`flex-1 rounded-md px-2 py-1 text-xs transition-colors ${
                                (adjustments.skinFaceMethod ?? 'landmarks') === method
                                  ? 'bg-card-active text-primary'
                                  : 'bg-surface text-text-secondary hover:bg-card-active/60'
                              }`}
                            >
                              {t(`editor.masks.settings.faceMethods.${method}`)}
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="space-y-2 rounded-md bg-surface p-2">
                        <div className="flex gap-1">
                          {SKIN_RETOUCH_METHODS.map((method) => (
                            <button
                              key={method}
                              type="button"
                              onClick={() => handleSkinRetouchMethodChange(method)}
                              className={`flex-1 rounded-md px-2 py-1 text-xs transition-colors ${
                                skinRetouchMethod === method
                                  ? 'bg-card-active text-primary'
                                  : 'text-text-secondary hover:bg-card-active/60'
                              }`}
                            >
                              {t(`adjustments.effects.skinRetouchMethods.${method}`)}
                            </button>
                          ))}
                        </div>
                        <button
                          type="button"
                          onClick={handleAutoRenew}
                          className="w-full rounded-md bg-card-active px-2 py-2 text-sm text-primary transition-colors hover:bg-card-active/80"
                        >
                          {t('adjustments.effects.skinRenewAuto')}
                        </button>
                        {isGeneratingAiRetouch && (
                          <MapGenerationStatus label={t('adjustments.effects.skinFindingAiRetouch')} />
                        )}
                        <Text variant={TextVariants.small} className="text-text-secondary">
                          {skinRetouchMethod === 'dodgeBurn'
                            ? t('adjustments.effects.skinDodgeBurnHint')
                            : skinRetouchMethod === 'ai'
                              ? t('adjustments.effects.skinAiRetouchHint')
                              : t('adjustments.effects.skinRenewHint')}
                        </Text>
                        <Slider
                          resetKey="skinRenewal"
                          label={t('adjustments.effects.skinStrength')}
                          influence={skinMapOf(retouchMap, t('adjustments.effects.skinStrength'))}
                          max={100}
                          min={0}
                          defaultValue={0}
                          onChange={(e: SliderChangeEvent) =>
                            handleAdjustmentChange(Effect.SkinRenewal, e.target.value)
                          }
                          step={1}
                          value={adjustments.skinRenewal ?? 0}
                          onDragStateChange={onDragStateChange}
                        />
                        {(adjustments.skinRenewal ?? 0) > 0 && skinRetouchMethod === 'renewal' && (
                          <Slider
                            resetKey="skinRenewalTexture"
                            label={t('adjustments.effects.skinRenewalTexture')}
                            influence={skinMapOf(10, t('adjustments.effects.skinRenewalTexture'))}
                            max={100}
                            min={0}
                            defaultValue={50}
                            onChange={(e: SliderChangeEvent) =>
                              handleAdjustmentChange(Effect.SkinRenewalTexture, e.target.value)
                            }
                            step={1}
                            value={adjustments.skinRenewalTexture ?? 50}
                            onDragStateChange={onDragStateChange}
                          />
                        )}
                      </div>

                      <Slider
                        resetKey="skinSpots"
                        label={t('adjustments.effects.skinSpots')}
                        influence={skinMapOf(2, t('adjustments.effects.skinSpots'))}
                        max={100}
                        min={0}
                        defaultValue={0}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.SkinSpots, e.target.value)}
                        step={1}
                        value={adjustments.skinSpots ?? 0}
                        onDragStateChange={onDragStateChange}
                      />

                      {(adjustments.skinSpots ?? 0) > 0 &&
                        (isGeneratingBlemishMap ? (
                          <MapGenerationStatus label={t('adjustments.effects.skinFindingSpots')} />
                        ) : (
                          <Switch
                            label={t('adjustments.effects.skinSpotsAi')}
                            checked={!!adjustments.skinSpotsAi}
                            onChange={handleSpotsAiToggle}
                          />
                        ))}

                      <Slider
                        resetKey="skinRedness"
                        label={t('adjustments.effects.skinRedness')}
                        influence={skinMapOf(3, t('adjustments.effects.skinRedness'))}
                        max={100}
                        min={0}
                        defaultValue={0}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.SkinRedness, e.target.value)}
                        step={1}
                        value={adjustments.skinRedness ?? 0}
                        onDragStateChange={onDragStateChange}
                      />

                      {(adjustments.skinRedness ?? 0) > 0 && (
                        <div className="flex gap-1">
                          {[
                            t('adjustments.effects.skinRednessThisSkin'),
                            t('adjustments.effects.skinRednessHalfWay'),
                            t('adjustments.effects.skinRednessWarm'),
                            t('adjustments.effects.skinRednessEven'),
                          ].map((label, index) => (
                            <button
                              key={label}
                              type="button"
                              onClick={() => handleAdjustmentChange(Effect.SkinRednessWay, index)}
                              className={`flex-1 rounded-md px-2 py-1 text-xs transition-colors ${
                                (adjustments.skinRednessWay ?? 0) === index
                                  ? 'bg-card-active text-primary'
                                  : 'bg-surface text-text-secondary hover:bg-card-active/60'
                              }`}
                            >
                              {label}
                            </button>
                          ))}
                        </div>
                      )}

                      <Slider
                        resetKey="skinPigment"
                        label={t('adjustments.effects.skinPigment')}
                        influence={skinMapOf(4, t('adjustments.effects.skinPigment'))}
                        max={100}
                        min={0}
                        defaultValue={0}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.SkinPigment, e.target.value)}
                        step={1}
                        value={adjustments.skinPigment ?? 0}
                        onDragStateChange={onDragStateChange}
                      />

                      <Slider
                        resetKey="skinTone"
                        label={t('adjustments.effects.skinTone')}
                        influence={skinMapOf(1, t('adjustments.effects.skinTone'))}
                        max={100}
                        min={0}
                        defaultValue={0}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.SkinTone, e.target.value)}
                        step={1}
                        value={adjustments.skinTone ?? 0}
                        onDragStateChange={onDragStateChange}
                      />

                      <Slider
                        resetKey="skinShine"
                        label={t('adjustments.effects.skinShine')}
                        influence={skinMapOf(7, t('adjustments.effects.skinShine'))}
                        max={100}
                        min={0}
                        defaultValue={0}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.SkinShine, e.target.value)}
                        step={1}
                        value={adjustments.skinShine ?? 0}
                        onDragStateChange={onDragStateChange}
                      />

                      <Slider
                        resetKey="skinLines"
                        label={t('adjustments.effects.skinLines')}
                        influence={skinMapOf(5, t('adjustments.effects.skinLines'))}
                        max={100}
                        min={0}
                        defaultValue={0}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.SkinLines, e.target.value)}
                        step={1}
                        value={adjustments.skinLines ?? 0}
                        onDragStateChange={onDragStateChange}
                      />

                      {(adjustments.skinLines ?? 0) > 0 &&
                        (isGeneratingWrinkleMap ? (
                          <MapGenerationStatus label={t('adjustments.effects.skinFindingLines')} />
                        ) : (
                          <Switch
                            label={t('adjustments.effects.skinLinesAi')}
                            checked={!!adjustments.skinLinesAi}
                            onChange={handleLinesAiToggle}
                          />
                        ))}

                      <Slider
                        resetKey="skinUnderEye"
                        label={t('adjustments.effects.skinUnderEye')}
                        influence={skinMapOf(6, t('adjustments.effects.skinUnderEye'))}
                        max={100}
                        min={0}
                        defaultValue={0}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.SkinUnderEye, e.target.value)}
                        step={1}
                        value={adjustments.skinUnderEye ?? 0}
                        onDragStateChange={onDragStateChange}
                      />

                      <Slider
                        resetKey="skinKeepTexture"
                        label={t('adjustments.effects.skinKeepTexture')}
                        max={100}
                        min={0}
                        defaultValue={0}
                        onChange={(e: SliderChangeEvent) =>
                          handleAdjustmentChange(Effect.SkinKeepTexture, e.target.value)
                        }
                        step={1}
                        value={adjustments.skinKeepTexture ?? 0}
                        onDragStateChange={onDragStateChange}
                      />

                      <div className="space-y-1 pt-2">
                        <Text variant={TextVariants.small} className="text-text-secondary">
                          {t('adjustments.effects.skinShowMap')}
                        </Text>
                        <div className="flex flex-wrap gap-1">
                          {[
                            ...SKIN_TOOL_MAPS,
                            ...(SKIN_RETOUCH_MAPS[skinRetouchMethod as keyof typeof SKIN_RETOUCH_MAPS] ?? []),
                          ].map(([id, name]) => (
                            <button
                              key={id}
                              type="button"
                              onClick={() => setEditor({ skinMapView: id })}
                              className={`rounded-md px-2 py-1 text-xs transition-colors ${
                                skinMapView === id
                                  ? 'bg-card-active text-primary'
                                  : 'bg-surface text-text-secondary hover:bg-card-active/60'
                              }`}
                            >
                              {t(`adjustments.effects.skinMaps.${name}`)}
                            </button>
                          ))}
                        </div>
                        {skinMapView > 0 && (
                          <Text variant={TextVariants.small} className="text-text-secondary">
                            {t('adjustments.effects.skinShowMapHint')}
                          </Text>
                        )}
                      </div>

                      <div className="pt-2">
                        <Text variant={TextVariants.small} className="text-text-secondary">
                          {t('adjustments.effects.skinDetection')}
                        </Text>
                      </div>

                      <Slider
                        resetKey="skinSensitivity"
                        label={t('adjustments.effects.skinDetectionAll')}
                        influence={skinMapOf(1, t('adjustments.effects.skinDetectionAll'))}
                        max={100}
                        min={0}
                        defaultValue={50}
                        onChange={(e: SliderChangeEvent) =>
                          handleAdjustmentChange(Effect.SkinSensitivity, e.target.value)
                        }
                        step={1}
                        value={adjustments.skinSensitivity ?? 50}
                        onDragStateChange={onDragStateChange}
                      />

                      <Slider
                        resetKey="skinSpotsSensitivity"
                        label={t('adjustments.effects.skinDetectionSpots')}
                        influence={skinMapOf(2, t('adjustments.effects.skinDetectionSpots'))}
                        max={100}
                        min={0}
                        defaultValue={50}
                        onChange={(e: SliderChangeEvent) =>
                          handleAdjustmentChange(Effect.SkinSpotsSensitivity, e.target.value)
                        }
                        step={1}
                        value={adjustments.skinSpotsSensitivity ?? 50}
                        onDragStateChange={onDragStateChange}
                      />

                      <Slider
                        resetKey="skinLinesSensitivity"
                        label={t('adjustments.effects.skinDetectionLines')}
                        influence={skinMapOf(5, t('adjustments.effects.skinDetectionLines'))}
                        max={100}
                        min={0}
                        defaultValue={50}
                        onChange={(e: SliderChangeEvent) =>
                          handleAdjustmentChange(Effect.SkinLinesSensitivity, e.target.value)
                        }
                        step={1}
                        value={adjustments.skinLinesSensitivity ?? 50}
                        onDragStateChange={onDragStateChange}
                      />

                      <Slider
                        resetKey="skinRednessSensitivity"
                        label={t('adjustments.effects.skinDetectionRedness')}
                        influence={skinMapOf(3, t('adjustments.effects.skinDetectionRedness'))}
                        max={100}
                        min={0}
                        defaultValue={50}
                        onChange={(e: SliderChangeEvent) =>
                          handleAdjustmentChange(Effect.SkinRednessSensitivity, e.target.value)
                        }
                        step={1}
                        value={adjustments.skinRednessSensitivity ?? 50}
                        onDragStateChange={onDragStateChange}
                      />

                      <Slider
                        resetKey="skinUnderEyeSensitivity"
                        label={t('adjustments.effects.skinDetectionUnderEye')}
                        influence={skinMapOf(6, t('adjustments.effects.skinDetectionUnderEye'))}
                        max={100}
                        min={0}
                        defaultValue={50}
                        onChange={(e: SliderChangeEvent) =>
                          handleAdjustmentChange(Effect.SkinUnderEyeSensitivity, e.target.value)
                        }
                        step={1}
                        value={adjustments.skinUnderEyeSensitivity ?? 50}
                        onDragStateChange={onDragStateChange}
                      />

                      <Slider
                        resetKey="skinPigmentSensitivity"
                        label={t('adjustments.effects.skinDetectionPigment')}
                        influence={skinMapOf(4, t('adjustments.effects.skinDetectionPigment'))}
                        max={100}
                        min={0}
                        defaultValue={50}
                        onChange={(e: SliderChangeEvent) =>
                          handleAdjustmentChange(Effect.SkinPigmentSensitivity, e.target.value)
                        }
                        step={1}
                        value={adjustments.skinPigmentSensitivity ?? 50}
                        onDragStateChange={onDragStateChange}
                      />
                    </>
                  )}
                </SpatialEffect>
                <SpatialEffect
                  blocked={needsFootage}
                  enabled={!!adjustments.relightEnabled}
                  label={t('adjustments.effects.relight')}
                  onToggle={handleRelightToggle}
                >
                  <div className="space-y-4" data-relight-lights>
                    {mapStatus(isGeneratingNormals, normalMaps, t('editor.ai.generatingNormalMap')) ?? (
                      <>
                        <Slider
                          resetKey="relightAmbient"
                          influence={sourceInfluence(
                            'relight',
                            `${t('adjustments.effects.relight')} · ${t('adjustments.effects.relightAmbient')}`,
                            isForMask,
                          )}
                          label={t('adjustments.effects.relightAmbient')}
                          max={100}
                          min={-100}
                          defaultValue={-50}
                          onChange={(e: SliderChangeEvent) =>
                            handleAdjustmentChange(Effect.RelightAmbient, e.target.value)
                          }
                          step={1}
                          value={adjustments.relightAmbient ?? -50}
                          onDragStateChange={onDragStateChange}
                        />

                        <Slider
                          resetKey="relightSoftness"
                          influence={sourceInfluence(
                            'relight',
                            `${t('adjustments.effects.relight')} · ${t('adjustments.effects.relightSoftness')}`,
                            isForMask,
                          )}
                          label={t('adjustments.effects.relightSoftness')}
                          max={100}
                          min={0}
                          defaultValue={25}
                          onChange={(e: SliderChangeEvent) =>
                            handleAdjustmentChange(Effect.RelightSoftness, e.target.value)
                          }
                          step={1}
                          value={adjustments.relightSoftness ?? 25}
                          onDragStateChange={onDragStateChange}
                          fillOrigin="min"
                        />

                        <Slider
                          resetKey="relightShine"
                          influence={sourceInfluence(
                            'relight',
                            `${t('adjustments.effects.relight')} · ${t('adjustments.effects.relightShine')}`,
                            isForMask,
                          )}
                          label={t('adjustments.effects.relightShine')}
                          max={100}
                          min={0}
                          onChange={(e: SliderChangeEvent) =>
                            handleAdjustmentChange(Effect.RelightShine, e.target.value)
                          }
                          step={1}
                          value={adjustments.relightShine ?? 0}
                          onDragStateChange={onDragStateChange}
                        />

                        <Switch
                          label={t('adjustments.effects.relightShadows')}
                          checked={!!adjustments.relightShadows}
                          onChange={(enabled: boolean) => handleAdjustmentChange(Effect.RelightShadows, enabled)}
                        />

                        {adjustments.relightShadows && (
                          <Slider
                            resetKey="relightShadowSoftness"
                            influence={sourceInfluence(
                              'relight',
                              `${t('adjustments.effects.relight')} · ${t('adjustments.effects.relightShadowSoftness')}`,
                              isForMask,
                            )}
                            label={t('adjustments.effects.relightShadowSoftness')}
                            max={100}
                            min={0}
                            defaultValue={15}
                            onChange={(e: SliderChangeEvent) =>
                              handleAdjustmentChange(Effect.RelightShadowSoftness, e.target.value)
                            }
                            step={1}
                            value={adjustments.relightShadowSoftness ?? 15}
                            onDragStateChange={onDragStateChange}
                            fillOrigin="min"
                          />
                        )}

                        <div className="p-3 rounded-md bg-bg-primary space-y-4">
                          <div className="flex flex-wrap items-center gap-3 px-1">
                            {relightLights.map((light, index) => (
                              <div
                                className="relative flex"
                                key={light.id}
                                onMouseEnter={() => setHoveredLightId(light.id)}
                                onMouseLeave={() => setHoveredLightId(null)}
                                onContextMenu={(e) => handleLightContextMenu(e, light.id)}
                              >
                                <ColorSwatch
                                  color={getRelightLightColor(light)}
                                  isActive={activeLight?.id === light.id}
                                  name={light.id}
                                  onClick={handleSelectLight}
                                  ariaLabel={t('adjustments.effects.relightLight', { index: index + 1 })}
                                />
                                {hoveredLightId === light.id && (
                                  <button
                                    className="absolute -top-1 -right-1 z-10 p-0.5 rounded-full bg-card-active text-text-secondary hover:bg-red-500/20 hover:text-red-500 transition-all"
                                    onClick={(e: React.MouseEvent) => {
                                      e.stopPropagation();
                                      handleRemoveLight(light.id);
                                    }}
                                    data-tooltip={t('adjustments.effects.relightRemoveLight')}
                                  >
                                    <X size={10} />
                                  </button>
                                )}
                              </div>
                            ))}
                            <button
                              aria-label={t('adjustments.effects.relightAddLight')}
                              data-tooltip={t('adjustments.effects.relightAddLight')}
                              onClick={handleAddLight}
                              className="w-6 h-6 flex items-center justify-center rounded-full border-2 border-dashed border-text-secondary text-text-secondary hover:border-text-primary hover:text-text-primary transition-colors"
                            >
                              <Plus size={14} />
                            </button>
                          </div>

                          {activeLight && (
                            <>
                              <div>
                                <Text variant={TextVariants.label} className="mb-2 block">
                                  {t('adjustments.effects.relightType')}
                                </Text>
                                <Dropdown
                                  options={[
                                    { label: t('adjustments.effects.relightTypes.point'), value: 'point' },
                                    { label: t('adjustments.effects.relightTypes.spot'), value: 'spot' },
                                    {
                                      label: t('adjustments.effects.relightTypes.directional'),
                                      value: 'directional',
                                    },
                                  ]}
                                  value={activeLight.type}
                                  onChange={(val) => handleLightChange('type', val)}
                                />
                              </div>

                              <ColorField
                                label={t('adjustments.effects.relightColor')}
                                value={activeLight.color || '#ffffff'}
                                onChange={(color) => handleLightChange('color', color)}
                              />

                              {positionKeyframe && (
                                <div className="relative group/keyframe h-5 flex items-center">
                                  <Text variant={TextVariants.label}>{t('adjustments.effects.relightPosition')}</Text>
                                  {positionKeyframe}
                                </div>
                              )}

                              <Slider
                                label={t('adjustments.effects.relightIntensity')}
                                max={100}
                                min={0}
                                defaultValue={40}
                                {...lightSlider('intensity')}
                                step={1}
                                value={activeLight.intensity}
                                onDragStateChange={onDragStateChange}
                                fillOrigin="min"
                              />

                              {activeLight.type !== 'directional' && (
                                <>
                                  <DepthScope
                                    mapKey="relightNormalMap"
                                    scene={{
                                      kind: 'relight',
                                      lights: relightLights,
                                      activeId: activeLight.id,
                                      ambient: adjustments.relightAmbient ?? -50,
                                      softness: adjustments.relightSoftness ?? 25,
                                    }}
                                    onChange={handleLightPatch}
                                    onDragStateChange={onDragStateChange}
                                  />

                                  <Slider
                                    label={t('adjustments.effects.relightDepth')}
                                    max={100}
                                    min={0}
                                    defaultValue={0}
                                    {...lightSlider('depth')}
                                    step={1}
                                    value={activeLight.depth}
                                    onDragStateChange={onDragStateChange}
                                    fillOrigin="min"
                                  />

                                  <Slider
                                    label={t('adjustments.effects.relightFalloff')}
                                    max={100}
                                    min={0}
                                    defaultValue={30}
                                    {...lightSlider('radius')}
                                    step={1}
                                    value={activeLight.radius}
                                    onDragStateChange={onDragStateChange}
                                    fillOrigin="min"
                                  />
                                </>
                              )}

                              {activeLight.type !== 'point' && (
                                <>
                                  <Slider
                                    label={t('adjustments.effects.relightAngle')}
                                    max={360}
                                    min={0}
                                    defaultValue={135}
                                    {...lightSlider('angle')}
                                    step={1}
                                    suffix="°"
                                    value={activeLight.angle}
                                    onDragStateChange={onDragStateChange}
                                    fillOrigin="min"
                                  />

                                  <Slider
                                    label={t('adjustments.effects.relightElevation')}
                                    max={180}
                                    min={-180}
                                    defaultValue={60}
                                    {...lightSlider('elevation')}
                                    step={1}
                                    suffix="°"
                                    value={activeLight.elevation}
                                    onDragStateChange={onDragStateChange}
                                  />
                                </>
                              )}

                              {activeLight.type === 'spot' && (
                                <>
                                  <Slider
                                    label={t('adjustments.effects.relightCone')}
                                    max={100}
                                    min={0}
                                    defaultValue={40}
                                    {...lightSlider('cone')}
                                    step={1}
                                    value={activeLight.cone}
                                    onDragStateChange={onDragStateChange}
                                    fillOrigin="min"
                                  />

                                  <Slider
                                    label={t('adjustments.effects.feather')}
                                    max={100}
                                    min={0}
                                    defaultValue={50}
                                    {...lightSlider('feather')}
                                    step={1}
                                    value={activeLight.feather}
                                    onDragStateChange={onDragStateChange}
                                    fillOrigin="min"
                                  />
                                </>
                              )}

                              <Slider
                                label={t('adjustments.color.temperature')}
                                max={100}
                                min={-100}
                                {...lightSlider('temperature')}
                                step={1}
                                value={activeLight.temperature}
                                trackClassName="temperature-gradient-track"
                                onDragStateChange={onDragStateChange}
                              />

                              <Slider
                                label={t('adjustments.color.tint')}
                                max={100}
                                min={-100}
                                {...lightSlider('tint')}
                                step={1}
                                value={activeLight.tint}
                                trackClassName="tint-gradient-track"
                                onDragStateChange={onDragStateChange}
                              />
                            </>
                          )}
                        </div>
                      </>
                    )}
                  </div>
                </SpatialEffect>
                <SpatialEffect
                  blocked={needsFootage}
                  enabled={!!adjustments.fogEnabled}
                  label={t('adjustments.effects.fog')}
                  onToggle={handleFogToggle}
                >
                  {mapStatus(isGeneratingFogDepth, depthMaps, t('editor.ai.generatingDepthMap')) ?? (
                    <>
                      <Slider
                        resetKey="fogAmount"
                        influence={sourceInfluence(
                          'fog',
                          `${t('adjustments.effects.fog')} · ${t('adjustments.effects.amount')}`,
                          isForMask,
                        )}
                        label={t('adjustments.effects.amount')}
                        max={100}
                        min={0}
                        defaultValue={50}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.FogAmount, e.target.value)}
                        step={1}
                        value={adjustments.fogAmount ?? 50}
                        onDragStateChange={onDragStateChange}
                        fillOrigin="min"
                      />

                      {adjustments.fogEnabled && (
                        <DepthScope
                          mapKey="fogDepthMap"
                          scene={{
                            kind: 'fog',
                            amount: adjustments.fogAmount ?? 50,
                            start: adjustments.fogStart ?? 0,
                            density: adjustments.fogDensity ?? 50,
                            height: adjustments.fogHeight ?? 0,
                            temperature: adjustments.fogTemperature ?? 0,
                            tint: adjustments.fogTint ?? 0,
                          }}
                          onChange={handleScenePatch}
                          onDragStateChange={onDragStateChange}
                        />
                      )}

                      <Slider
                        resetKey="fogStart"
                        influence={sourceInfluence(
                          'fog',
                          `${t('adjustments.effects.fog')} · ${t('adjustments.effects.fogStart')}`,
                          isForMask,
                        )}
                        label={t('adjustments.effects.fogStart')}
                        max={100}
                        min={0}
                        defaultValue={0}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.FogStart, e.target.value)}
                        step={1}
                        value={adjustments.fogStart ?? 0}
                        onDragStateChange={onDragStateChange}
                        fillOrigin="min"
                      />

                      <Slider
                        resetKey="fogDensity"
                        influence={sourceInfluence(
                          'fog',
                          `${t('adjustments.effects.fog')} · ${t('adjustments.effects.fogDensity')}`,
                          isForMask,
                        )}
                        label={t('adjustments.effects.fogDensity')}
                        max={100}
                        min={0}
                        defaultValue={50}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.FogDensity, e.target.value)}
                        step={1}
                        value={adjustments.fogDensity ?? 50}
                        onDragStateChange={onDragStateChange}
                        fillOrigin="min"
                      />

                      <Slider
                        resetKey="fogHeight"
                        influence={sourceInfluence(
                          'fog',
                          `${t('adjustments.effects.fog')} · ${t('adjustments.effects.fogHeight')}`,
                          isForMask,
                        )}
                        label={t('adjustments.effects.fogHeight')}
                        max={100}
                        min={0}
                        defaultValue={0}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.FogHeight, e.target.value)}
                        step={1}
                        value={adjustments.fogHeight ?? 0}
                        onDragStateChange={onDragStateChange}
                        fillOrigin="min"
                      />

                      <Slider
                        resetKey="fogVariation"
                        influence={sourceInfluence(
                          'fog',
                          `${t('adjustments.effects.fog')} · ${t('adjustments.effects.fogVariation')}`,
                          isForMask,
                        )}
                        label={t('adjustments.effects.fogVariation')}
                        max={100}
                        min={0}
                        defaultValue={25}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.FogVariation, e.target.value)}
                        step={1}
                        value={adjustments.fogVariation ?? 25}
                        onDragStateChange={onDragStateChange}
                        fillOrigin="min"
                      />

                      <Slider
                        resetKey="fogGlow"
                        influence={sourceInfluence(
                          'fog',
                          `${t('adjustments.effects.fog')} · ${t('adjustments.effects.glow')}`,
                          isForMask,
                        )}
                        label={t('adjustments.effects.glow')}
                        max={100}
                        min={0}
                        defaultValue={25}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.FogGlow, e.target.value)}
                        step={1}
                        value={adjustments.fogGlow ?? 25}
                        onDragStateChange={onDragStateChange}
                        fillOrigin="min"
                      />

                      <Slider
                        resetKey="fogTemperature"
                        influence={sourceInfluence(
                          'fog',
                          `${t('adjustments.effects.fog')} · ${t('adjustments.color.temperature')}`,
                          isForMask,
                        )}
                        label={t('adjustments.color.temperature')}
                        max={100}
                        min={-100}
                        onChange={(e: SliderChangeEvent) =>
                          handleAdjustmentChange(Effect.FogTemperature, e.target.value)
                        }
                        step={1}
                        value={adjustments.fogTemperature ?? 0}
                        trackClassName="temperature-gradient-track"
                        onDragStateChange={onDragStateChange}
                      />

                      <Slider
                        resetKey="fogTint"
                        influence={sourceInfluence(
                          'fog',
                          `${t('adjustments.effects.fog')} · ${t('adjustments.color.tint')}`,
                          isForMask,
                        )}
                        label={t('adjustments.color.tint')}
                        max={100}
                        min={-100}
                        onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.FogTint, e.target.value)}
                        step={1}
                        value={adjustments.fogTint ?? 0}
                        trackClassName="tint-gradient-track"
                        onDragStateChange={onDragStateChange}
                      />
                    </>
                  )}
                </SpatialEffect>
              </div>
            </AdjustmentSubSection>
          )}

          {!hiddenTools.includes('lut') && (
            <AdjustmentSubSection id="lut" order={toolOrder.indexOf('lut')} title={t('adjustments.effects.lut')}>
              <LUTControl
                lutPath={adjustments.lutPath || null}
                lutName={adjustments.lutName || null}
                lutIntensity={adjustments.lutIntensity ?? 100}
                onLutSelect={handleLutSelect}
                onIntensityChange={handleLutIntensityChange}
                onClear={handleLutClear}
                onDragStateChange={onDragStateChange}
              />
            </AdjustmentSubSection>
          )}

          {!hiddenTools.includes('vignette') && (
            <AdjustmentSubSection
              id="vignette"
              order={toolOrder.indexOf('vignette')}
              title={t('adjustments.effects.vignette')}
            >
              <div
                data-center-marker-controls="vignette"
                onPointerDown={() => setEditor(canvasToolState({ activeCenterMarker: 'vignette' }))}
              >
                <Slider
                  resetKey="vignetteAmount"
                  influence={effectInfluence(
                    'vignette',
                    `${t('adjustments.effects.vignette')} · ${t('adjustments.effects.amount')}`,
                    isForMask,
                  )}
                  label={t('adjustments.effects.amount')}
                  max={100}
                  min={-100}
                  onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.VignetteAmount, e.target.value)}
                  speedEditId={Effect.VignetteAmount}
                  step={1}
                  value={adjustments.vignetteAmount}
                  onDragStateChange={onDragStateChange}
                />
                <Slider
                  resetKey="vignetteMidpoint"
                  influence={effectInfluence(
                    'vignette',
                    `${t('adjustments.effects.vignette')} · ${t('adjustments.effects.midpoint')}`,
                    isForMask,
                  )}
                  defaultValue={50}
                  label={t('adjustments.effects.midpoint')}
                  max={100}
                  min={0}
                  onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.VignetteMidpoint, e.target.value)}
                  step={1}
                  value={adjustments.vignetteMidpoint}
                  onDragStateChange={onDragStateChange}
                  fillOrigin="min"
                />
                <Slider
                  resetKey="vignetteRoundness"
                  influence={effectInfluence(
                    'vignette',
                    `${t('adjustments.effects.vignette')} · ${t('adjustments.effects.roundness')}`,
                    isForMask,
                  )}
                  label={t('adjustments.effects.roundness')}
                  max={100}
                  min={-100}
                  onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.VignetteRoundness, e.target.value)}
                  step={1}
                  value={adjustments.vignetteRoundness}
                  onDragStateChange={onDragStateChange}
                />
                <Slider
                  resetKey="vignetteFeather"
                  influence={effectInfluence(
                    'vignette',
                    `${t('adjustments.effects.vignette')} · ${t('adjustments.effects.feather')}`,
                    isForMask,
                  )}
                  defaultValue={50}
                  label={t('adjustments.effects.feather')}
                  max={100}
                  min={0}
                  onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.VignetteFeather, e.target.value)}
                  step={1}
                  value={adjustments.vignetteFeather}
                  onDragStateChange={onDragStateChange}
                  fillOrigin="min"
                />
              </div>
            </AdjustmentSubSection>
          )}

          {!hiddenTools.includes('grain') && (
            <AdjustmentSubSection id="grain" order={toolOrder.indexOf('grain')} title={t('adjustments.effects.grain')}>
              <Slider
                resetKey="grainAmount"
                label={t('adjustments.effects.amount')}
                max={100}
                min={0}
                onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.GrainAmount, e.target.value)}
                step={1}
                value={adjustments.grainAmount}
                onDragStateChange={onDragStateChange}
              />
              <Slider
                resetKey="grainSize"
                defaultValue={25}
                label={t('adjustments.effects.size')}
                max={100}
                min={0}
                onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.GrainSize, e.target.value)}
                step={1}
                value={adjustments.grainSize}
                onDragStateChange={onDragStateChange}
                fillOrigin="min"
              />
              <Slider
                resetKey="grainRoughness"
                defaultValue={50}
                label={t('adjustments.effects.roughness')}
                max={100}
                min={0}
                onChange={(e: SliderChangeEvent) => handleAdjustmentChange(Effect.GrainRoughness, e.target.value)}
                step={1}
                value={adjustments.grainRoughness}
                onDragStateChange={onDragStateChange}
                fillOrigin="min"
              />
            </AdjustmentSubSection>
          )}
        </>
      )}
    </div>
  );
}

export default memo(EffectsPanel, areSectionPropsEqual('effects'));
