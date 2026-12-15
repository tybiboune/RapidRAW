// The map of what an effect does, shown in place of the picture while Alt is held on one of its sliders:
// the picture in grey, dimmed, painted green as strongly as the effect acts on each pixel.

struct Params {
    grid: Grid,
    gain: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(7) var<uniform> params: Params;

fn em_luma(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn em_painted(picture: vec4<f32>, weight: f32) -> vec4<f32> {
    let luma = em_luma(picture.rgb);
    let grey = vec3<f32>(0.45 * luma);
    let paint = vec3<f32>(0.2, 1.0, 0.25) * max(luma, 0.18) * 1.4;
    return vec4<f32>(mix(grey, paint, clamp(weight, 0.0, 1.0)), picture.a);
}

// t0 the picture before the effect, t1 after it: the map is how far the effect moved each pixel
@compute @workgroup_size(8, 8, 1)
fn em_diff(@builtin(global_invocation_id) id: vec3<u32>) {
    if (outside(id)) { return; }
    let before = textureLoad(t0, id.xy, 0);
    let after = textureLoad(t1, id.xy, 0);
    let a = log2(max(em_luma(before.rgb), 1e-5));
    let b = log2(max(em_luma(after.rgb), 1e-5));
    let moved = length(max(after.rgb, vec3<f32>(0.0)) - max(before.rgb, vec3<f32>(0.0))) / max(em_luma(before.rgb), 0.02);
    let weight = 1.0 - exp(-max(abs(a - b), 0.5 * moved) * params.gain);
    textureStore(out_f16, id.xy, em_painted(before, weight));
}

// t0 the picture, t1 a map the effect works out itself (its first channel, of either sign), times gain
@compute @workgroup_size(8, 8, 1)
fn em_value(@builtin(global_invocation_id) id: vec3<u32>) {
    if (outside(id)) { return; }
    let picture = textureLoad(t0, id.xy, 0);
    let value = abs(textureLoad(t1, id.xy, 0).x) * params.gain;
    textureStore(out_f16, id.xy, em_painted(picture, value));
}
