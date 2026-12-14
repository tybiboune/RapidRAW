// Eye sharpening.
//
// A plain sharpening of brightness, inside the eye map and nowhere else. It can only bring out what
// the eye already shows - the lashes, the iris, the edge of the lid - and cannot invent anything: a
// face restorer redraws the iris and the catchlights and the person stops looking like themselves,
// this does not. Colour is left exactly as it is; only the brightness moves, by the same amount in all
// three channels.
//
// Brightness is read on a perceptual scale (its square root), so an edge is lifted by the same amount
// on its dark side and its light side. Detail smaller than `guard` is left alone, so grain is not
// brought out along with the eye.

// The order is the layout: a pair of numbers sits on an eight-byte boundary, and the Rust copy of this
// struct comes out the same.
struct Params {
    grid: Grid,
    // how much of the detail is added back: 1 doubles the contrast of the finest edges
    amount: f32,
    // how much detail counts as grain
    guard: f32,
    map_size: vec2<u32>,
}

@group(0) @binding(7) var<uniform> params: Params;

// t0: the picture. t1: the picture blurred at the size of the detail to bring out. t2: how much of each
// pixel is eye, 0 to 1.
@compute @workgroup_size(8, 8, 1)
fn es_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    if (outside(id)) { return; }
    let p = vec2<i32>(id.xy);
    let px = textureLoad(t0, p, 0);
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(params.grid.dst);
    let eye = clamp(tap_sample(t2, tap_uv(uv, params.map_size)).x, 0.0, 1.0);
    if (eye <= 0.002) {
        textureStore(out_f16, p, px);
        return;
    }
    let here = relight_luma(px.rgb);
    let around = relight_luma(textureLoad(t1, p, 0).rgb);
    let detail = here - around;
    let kept = sign(detail) * max(abs(detail) - params.guard, 0.0);
    let lifted = max(here + kept * params.amount * eye, 0.0);
    // back to linear brightness, and the same change added to every channel
    let change = lifted * lifted - plain_luma(px.rgb);
    textureStore(out_f16, p, vec4<f32>(max(px.rgb + vec3<f32>(change), vec3<f32>(0.0)), px.a));
}
