// Separable Linear-Light Lanczos3 Resampler + Zero-Cost EXIF Orientation
//   Pass 1 (fs_lanczos_h): Rgba8UnormSrgb (hardware sRGB->Linear) -> Rgba16Float
//   Pass 2 (fs_lanczos_v): Rgba16Float -> Viewport-sized Rgba16Float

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

struct LanczosParams {
    raw_w: u32,
    raw_h: u32,
    ori_w: u32,
    ori_h: u32,
    out_w: u32,
    out_h: u32,
    crop_y0: i32,
    crop_h: u32,
    src_x0: f32,
    src_y0: f32,
    src_x1: f32,
    src_y1: f32,
    orientation: u32,
    nearest_mode: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: LanczosParams;

const PI: f32 = 3.14159265358979323846;

fn sinc(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1e-5) {
        return 1.0;
    }
    let pix = PI * ax;
    return sin(pix) / pix;
}

fn lanczos3(x: f32) -> f32 {
    let ax = abs(x);
    if (ax >= 3.0) {
        return 0.0;
    }
    return sinc(ax) * sinc(ax / 3.0);
}

fn load_oriented(ox_in: i32, oy_in: i32) -> vec4<f32> {
    let ox = clamp(ox_in, 0, i32(params.ori_w) - 1);
    let oy = clamp(oy_in, 0, i32(params.ori_h) - 1);
    let rw = i32(params.raw_w);
    let rh = i32(params.raw_h);

    var rx: i32 = ox;
    var ry: i32 = oy;

    switch (params.orientation) {
        case 2u: { rx = rw - 1 - ox; ry = oy; }
        case 3u: { rx = rw - 1 - ox; ry = rh - 1 - oy; }
        case 4u: { rx = ox;          ry = rh - 1 - oy; }
        case 5u: { rx = oy;          ry = ox; }
        case 6u: { rx = oy;          ry = rh - 1 - ox; }
        case 7u: { rx = rw - 1 - oy; ry = rh - 1 - ox; }
        case 8u: { rx = rw - 1 - oy; ry = ox; }
        default: { rx = ox;          ry = oy; }
    }

    let safe_coord = clamp(vec2<i32>(rx, ry), vec2<i32>(0), vec2<i32>(rw - 1, rh - 1));
    return textureLoad(src_tex, safe_coord, 0);
}

@fragment
fn fs_lanczos_h(in: VsOut) -> @location(0) vec4<f32> {
    let px = clamp(i32(floor(in.uv.x * f32(params.out_w))), 0, i32(params.out_w) - 1);
    let py = clamp(i32(floor(in.uv.y * f32(params.crop_h))), 0, i32(params.crop_h) - 1);
    let oy = params.crop_y0 + py;

    let u = (f32(px) + 0.5) / f32(params.out_w);
    let src_x = params.src_x0 + u * (params.src_x1 - params.src_x0);

    if (params.nearest_mode == 1u) {
        return load_oriented(i32(floor(src_x)), oy);
    }

    let scale_x = abs(params.src_x1 - params.src_x0) / f32(params.out_w);
    let filter_scale = clamp(max(1.0, scale_x), 1.0, 8.0);
    let radius = 3.0 * filter_scale;

    let start_x = i32(floor(src_x - 0.5 - radius));
    let end_x   = i32(ceil(src_x - 0.5 + radius));

    var accum = vec4<f32>(0.0);
    var weight_sum: f32 = 0.0;

    for (var ix: i32 = start_x; ix <= end_x; ix = ix + 1) {
        let d = (f32(ix) + 0.5 - src_x) / filter_scale;
        let w = lanczos3(d);
        if (w != 0.0) {
            accum = accum + load_oriented(ix, oy) * w;
            weight_sum = weight_sum + w;
        }
    }

    if (abs(weight_sum) > 1e-6) {
        accum = accum / weight_sum;
    }
    return max(accum, vec4<f32>(0.0));
}

@fragment
fn fs_lanczos_v(in: VsOut) -> @location(0) vec4<f32> {
    let px = clamp(i32(floor(in.uv.x * f32(params.out_w))), 0, i32(params.out_w) - 1);
    let py = clamp(i32(floor(in.uv.y * f32(params.out_h))), 0, i32(params.out_h) - 1);

    let v = (f32(py) + 0.5) / f32(params.out_h);
    let src_y = params.src_y0 + v * (params.src_y1 - params.src_y0);
    let max_cy = i32(params.crop_h) - 1;

    if (params.nearest_mode == 1u) {
        let cy = clamp(i32(floor(src_y)) - params.crop_y0, 0, max_cy);
        return textureLoad(src_tex, vec2<i32>(px, cy), 0);
    }

    let scale_y = abs(params.src_y1 - params.src_y0) / f32(params.out_h);
    let filter_scale = clamp(max(1.0, scale_y), 1.0, 8.0);
    let radius = 3.0 * filter_scale;

    let start_y = i32(floor(src_y - 0.5 - radius));
    let end_y   = i32(ceil(src_y - 0.5 + radius));

    var accum = vec4<f32>(0.0);
    var weight_sum: f32 = 0.0;

    for (var iy: i32 = start_y; iy <= end_y; iy = iy + 1) {
        let d = (f32(iy) + 0.5 - src_y) / filter_scale;
        let w = lanczos3(d);
        if (w != 0.0) {
            let cy = clamp(iy - params.crop_y0, 0, max_cy);
            accum = accum + textureLoad(src_tex, vec2<i32>(px, cy), 0) * w;
            weight_sum = weight_sum + w;
        }
    }

    if (abs(weight_sum) > 1e-6) {
        accum = accum / weight_sum;
    }
    return clamp(accum, vec4<f32>(0.0), vec4<f32>(1.0));
}
