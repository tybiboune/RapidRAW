// The map an effect drawn before the shader shows while Alt is held on one of its sliders (Fog, Relight,
// Lens Blur): the preview asks for it with `effectShowMap`, which only rides along with a preview request,
// so it is never saved nor exported. The picture is drawn in grey and painted green where the effect acts.

use crate::render::gpu::compute::{ComputeEncoder, Grid, Group, IMAGE_FORMAT, Out, Slot};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    grid: Grid,
    gain: f32,
    _pad: [f32; 3],
}

/// Whether the preview asks for the map of this effect.
pub fn shown(adjustments: &serde_json::Value, effect: &str) -> bool {
    adjustments["effectShowMap"].as_str() == Some(effect)
}

/// Runs an effect, and when its map is asked for draws, in its place, how far it moved each pixel; a
/// move of 1/gain stops reads nearly full.
pub fn diff_or_run(
    enc: &mut ComputeEncoder,
    show: bool,
    gain: f32,
    src: &Slot,
    dst: &Slot,
    run: impl FnOnce(&mut ComputeEncoder, &Slot),
) {
    if !show {
        run(enc, dst);
        return;
    }
    let after = enc.texture("Effect Map", src.size, IMAGE_FORMAT);
    run(enc, &after);
    enc.run(
        Group::EffectMap,
        "em_diff",
        &Params {
            grid: Grid::new(dst.size),
            gain,
            _pad: [0.0; 3],
        },
        dst.size,
        &[&src.view, &after.view],
        Out::F16(&dst.view),
        Default::default(),
    );
}

/// Draws a map the effect works out itself (the first channel of `map`, either sign, times gain) over the
/// picture `src` into `dst`.
pub fn draw_value(enc: &mut ComputeEncoder, gain: f32, src: &Slot, map: &Slot, dst: &Slot) {
    enc.run(
        Group::EffectMap,
        "em_value",
        &Params {
            grid: Grid::new(dst.size),
            gain,
            _pad: [0.0; 3],
        },
        dst.size,
        &[&src.view, &map.view],
        Out::F16(&dst.view),
        Default::default(),
    );
}
