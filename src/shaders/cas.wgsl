// Pass 3: 1:1 Physical-Pixel AMD FidelityFX Contrast Adaptive Sharpening (CAS)
// Reads viewport-sized linear Rgba16Float -> writes directly to swapchain target,
// encoding exact IEC 61966-2-1 sRGB when the egui_wgpu swapchain is non-sRGB (Bgra8Unorm/Rgba8Unorm).

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32((vid & 1u) << 1u);
    let y = f32(vid & 2u);
    out.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

struct CasParams {
    out_w: u32,
    out_h: u32,
    sharpness: f32,
    alpha: f32,
    encode_srgb: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var cas_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> cas: CasParams;

fn linear_to_srgb_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_channel(rgb.r),
        linear_to_srgb_channel(rgb.g),
        linear_to_srgb_channel(rgb.b),
    );
}

fn load_cas_gamma(p: vec2<i32>, max_p: vec2<i32>) -> vec3<f32> {
    let c = clamp(p, vec2<i32>(0), max_p);
    let lin = max(textureLoad(cas_tex, c, 0).rgb, vec3<f32>(0.0));
    return sqrt(lin);
}

@fragment
fn fs_cas(in: VsOut) -> @location(0) vec4<f32> {
    let max_p = vec2<i32>(i32(cas.out_w) - 1, i32(cas.out_h) - 1);
    let p = clamp(
        vec2<i32>(floor(in.uv * vec2<f32>(f32(cas.out_w), f32(cas.out_h)))),
        vec2<i32>(0),
        max_p,
    );

    let center_lin = clamp(textureLoad(cas_tex, p, 0).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    var out_lin = center_lin;

    if (cas.sharpness > 0.005) {
        let e = sqrt(center_lin);
        let b = load_cas_gamma(p + vec2<i32>( 0, -1), max_p);
        let d = load_cas_gamma(p + vec2<i32>(-1,  0), max_p);
        let f = load_cas_gamma(p + vec2<i32>( 1,  0), max_p);
        let h = load_cas_gamma(p + vec2<i32>( 0,  1), max_p);

        let mn = min(min(min(d, e), min(f, b)), h);
        let mx = max(max(max(d, e), max(f, b)), h);

        let rcp_mx = vec3<f32>(1.0) / max(mx, vec3<f32>(1e-5));
        let amp = clamp(min(mn, vec3<f32>(1.0) - mx) * rcp_mx, vec3<f32>(0.0), vec3<f32>(1.0));
        let shaped_amp = sqrt(amp);

        let peak = -1.0 / mix(8.0, 5.0, clamp(cas.sharpness, 0.0, 1.0));
        let w = shaped_amp * peak;

        let rcp_w = vec3<f32>(1.0) / (vec3<f32>(1.0) + 4.0 * w);
        let sharpened_gamma = clamp((e + (b + d + f + h) * w) * rcp_w, vec3<f32>(0.0), vec3<f32>(1.0));
        out_lin = sharpened_gamma * sharpened_gamma;
    }

    var final_rgb = out_lin;
    if (cas.encode_srgb == 1u) {
        final_rgb = linear_to_srgb(out_lin);
    }

    return vec4<f32>(final_rgb, cas.alpha);
}
