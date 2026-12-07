use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait};
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;

use crate::decoders::{resize_rgba_fit, DecodedImage};

/// Safe in-session VRAM budget for full-resolution viewer textures (384 MB).
/// Immediately released when returning to the browser so window resizes never OOM.
const MAX_VRAM_BYTES: usize = 384 * 1024 * 1024;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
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
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CasParams {
    out_w: u32,
    out_h: u32,
    sharpness: f32,
    alpha: f32,
    encode_srgb: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[derive(Clone, Copy, PartialEq)]
struct RenderCacheKey {
    image_id: u64,
    out_w: u32,
    out_h: u32,
    src_x0_bits: u32,
    src_y0_bits: u32,
    src_x1_bits: u32,
    src_y1_bits: u32,
    orientation: u32,
    nearest_mode: u32,
}

struct UploadedTexture {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    raw_w: u32,
    raw_h: u32,
    ori_w: u32,
    ori_h: u32,
    orientation: u8,
    vram_bytes: usize,
}

struct OffscreenTarget {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
}

/// Persistent GPU resources stored inside `egui_wgpu::CallbackResources`.
pub struct GpuViewerResources {
    lanczos_h_pipeline: wgpu::RenderPipeline,
    lanczos_v_pipeline: wgpu::RenderPipeline,
    cas_pipeline: wgpu::RenderPipeline,
    pass_bind_group_layout: wgpu::BindGroupLayout,
    target_is_srgb: bool,

    textures: HashMap<u64, UploadedTexture>,
    lru_order: VecDeque<u64>,
    current_vram_bytes: usize,

    inter_target: Option<OffscreenTarget>,
    final_target: Option<OffscreenTarget>,
    last_render_key: Option<RenderCacheKey>,

    cas_uniform_buffer: wgpu::Buffer,
    cas_bind_group: Option<wgpu::BindGroup>,
}

impl GpuViewerResources {
    pub fn init(render_state: &egui_wgpu::RenderState) {
        let device = &render_state.device;
        let target_format = render_state.target_format;
        let target_is_srgb = target_format.is_srgb();

        let lanczos_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("photo_viewer_lanczos_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/lanczos.wgsl").into()),
        });

        let cas_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("photo_viewer_cas_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/cas.wgsl").into()),
        });

        let pass_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("viewer_pass_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("viewer_pipeline_layout"),
            bind_group_layouts: &[Some(&pass_bind_group_layout)],
            immediate_size: 0,
        });

        let make_pipeline = |label: &str,
                             shader: &wgpu::ShaderModule,
                             fs_entry: &str,
                             format: wgpu::TextureFormat,
                             blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some(fs_entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let lanczos_h_pipeline = make_pipeline(
            "lanczos_h_pipeline",
            &lanczos_shader,
            "fs_lanczos_h",
            wgpu::TextureFormat::Rgba16Float,
            None,
        );
        let lanczos_v_pipeline = make_pipeline(
            "lanczos_v_pipeline",
            &lanczos_shader,
            "fs_lanczos_v",
            wgpu::TextureFormat::Rgba16Float,
            None,
        );
        let cas_pipeline = make_pipeline(
            "cas_pipeline",
            &cas_shader,
            "fs_cas",
            target_format,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );

        let cas_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cas_uniform_buffer"),
            contents: bytemuck::bytes_of(&CasParams {
                out_w: 1,
                out_h: 1,
                sharpness: 0.35,
                alpha: 1.0,
                encode_srgb: if target_is_srgb { 0 } else { 1 },
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let resources = Self {
            lanczos_h_pipeline,
            lanczos_v_pipeline,
            cas_pipeline,
            pass_bind_group_layout,
            target_is_srgb,
            textures: HashMap::new(),
            lru_order: VecDeque::new(),
            current_vram_bytes: 0,
            inter_target: None,
            final_target: None,
            last_render_key: None,
            cas_uniform_buffer,
            cas_bind_group: None,
        };

        render_state
            .renderer
            .write()
            .callback_resources
            .insert(resources);
    }

    pub fn clear_viewer_cache(render_state: &egui_wgpu::RenderState) {
        let mut renderer = render_state.renderer.write();
        if let Some(res) = renderer.callback_resources.get_mut::<Self>() {
            res.textures.clear();
            res.lru_order.clear();
            res.current_vram_bytes = 0;
            res.inter_target = None;
            res.final_target = None;
            res.last_render_key = None;
            res.cas_bind_group = None;
        }
    }

    fn ensure_uploaded(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image_id: u64,
        image: &DecodedImage,
        protect_id: u64,
    ) -> bool {
        if self.textures.contains_key(&image_id) {
            if let Some(pos) = self.lru_order.iter().position(|&id| id == image_id) {
                self.lru_order.remove(pos);
            }
            self.lru_order.push_back(image_id);
            return false;
        }

        let max_dim = device.limits().max_texture_dimension_2d;
        let (raw_w, raw_h, upload_bytes): (u32, u32, std::borrow::Cow<'_, [u8]>) =
            if image.width > max_dim || image.height > max_dim {
                match resize_rgba_fit(
                    &image.rgba,
                    image.width,
                    image.height,
                    max_dim,
                    fast_image_resize::FilterType::Lanczos3,
                ) {
                    Ok((nw, nh, vec)) => (nw, nh, std::borrow::Cow::Owned(vec)),
                    Err(_) => return false,
                }
            } else {
                (
                    image.width,
                    image.height,
                    std::borrow::Cow::Borrowed(&image.rgba),
                )
            };

        let tex_bytes = (raw_w as usize) * (raw_h as usize) * 4;

        while self.current_vram_bytes + tex_bytes > MAX_VRAM_BYTES {
            let evict_pos = self.lru_order.iter().position(|&id| id != protect_id);
            let Some(pos) = evict_pos else {
                break;
            };
            let oldest_id = self.lru_order.remove(pos).unwrap();
            if let Some(removed) = self.textures.remove(&oldest_id) {
                self.current_vram_bytes =
                    self.current_vram_bytes.saturating_sub(removed.vram_bytes);
            }
        }

        let size = wgpu::Extent3d {
            width: raw_w,
            height: raw_h,
            depth_or_array_layers: 1,
        };

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewer_source_srgb"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &upload_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(raw_w * 4),
                rows_per_image: Some(raw_h),
            },
            size,
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let (ori_w, ori_h) = if matches!(image.orientation, 5 | 6 | 7 | 8) {
            (raw_h, raw_w)
        } else {
            (raw_w, raw_h)
        };

        self.textures.insert(
            image_id,
            UploadedTexture {
                _texture: texture,
                view,
                raw_w,
                raw_h,
                ori_w,
                ori_h,
                orientation: image.orientation,
                vram_bytes: tex_bytes,
            },
        );
        self.lru_order.push_back(image_id);
        self.current_vram_bytes += tex_bytes;
        true
    }

    fn ensure_target(
        slot: &mut Option<OffscreenTarget>,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        label: &str,
    ) -> bool {
        let w = width.max(1);
        let h = height.max(1);
        let needs_alloc = match slot {
            Some(existing) => existing.width != w || existing.height != h,
            None => true,
        };
        if needs_alloc {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            *slot = Some(OffscreenTarget {
                _texture: texture,
                view,
                width: w,
                height: h,
            });
            true
        } else {
            false
        }
    }
}

pub struct GpuViewerCallback {
    pub image_id: u64,
    pub image: Arc<DecodedImage>,
    pub prefetch: Vec<(u64, Arc<DecodedImage>)>,
    pub ctx: egui::Context,
    pub src_rect: [f32; 4],
    pub out_size_px: [u32; 2],
    pub sharpness: f32,
    pub alpha: f32,
    pub nearest_mode: bool,
}

impl CallbackTrait for GpuViewerCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<GpuViewerResources>() else {
            return Vec::new();
        };

        let out_w = self.out_size_px[0].max(1);
        let out_h = self.out_size_px[1].max(1);

        let uploaded_active_now =
            res.ensure_uploaded(device, queue, self.image_id, &self.image, self.image_id);

        if !uploaded_active_now {
            let mut uploaded_one = false;
            let mut more_remaining = false;
            for (pid, pimg) in &self.prefetch {
                if !res.textures.contains_key(pid) {
                    if !uploaded_one {
                        res.ensure_uploaded(device, queue, *pid, pimg, self.image_id);
                        uploaded_one = true;
                    } else {
                        more_remaining = true;
                        break;
                    }
                }
            }
            if more_remaining {
                self.ctx.request_repaint();
            }
        } else if self
            .prefetch
            .iter()
            .any(|(pid, _)| !res.textures.contains_key(pid))
        {
            self.ctx.request_repaint();
        }

        let Some(uploaded) = res.textures.get(&self.image_id) else {
            return Vec::new();
        };
        let raw_w = uploaded.raw_w;
        let raw_h = uploaded.raw_h;
        let ori_w = uploaded.ori_w;
        let ori_h = uploaded.ori_h;
        let orientation = uploaded.orientation as u32;

        let (orig_ori_w, orig_ori_h) = self.image.oriented_dimensions();
        let sx = ori_w as f32 / orig_ori_w.max(1) as f32;
        let sy = ori_h as f32 / orig_ori_h.max(1) as f32;

        let src_x0 = self.src_rect[0] * sx;
        let src_y0 = self.src_rect[1] * sy;
        let src_x1 = self.src_rect[2] * sx;
        let src_y1 = self.src_rect[3] * sy;
        let nearest_u32 = if self.nearest_mode { 1 } else { 0 };

        let key = RenderCacheKey {
            image_id: self.image_id,
            out_w,
            out_h,
            src_x0_bits: src_x0.to_bits(),
            src_y0_bits: src_y0.to_bits(),
            src_x1_bits: src_x1.to_bits(),
            src_y1_bits: src_y1.to_bits(),
            orientation,
            nearest_mode: nearest_u32,
        };

        let cas_params = CasParams {
            out_w,
            out_h,
            sharpness: self.sharpness,
            alpha: self.alpha,
            encode_srgb: if res.target_is_srgb { 0 } else { 1 },
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        queue.write_buffer(&res.cas_uniform_buffer, 0, bytemuck::bytes_of(&cas_params));

        let final_reallocated = GpuViewerResources::ensure_target(
            &mut res.final_target,
            device,
            out_w,
            out_h,
            "lanczos_final",
        );

        if res.last_render_key != Some(key) || final_reallocated {
            let scale_y = ((src_y1 - src_y0).abs() / out_h as f32).clamp(1.0, 8.0);
            let pad_y = (3.0 * scale_y).ceil() as i32 + 2;
            let crop_y0 = (src_y0.floor() as i32 - pad_y).clamp(0, ori_h as i32 - 1);
            let crop_y1 = (src_y1.ceil() as i32 + pad_y).clamp(crop_y0 + 1, ori_h as i32);
            let crop_h = (crop_y1 - crop_y0) as u32;

            GpuViewerResources::ensure_target(
                &mut res.inter_target,
                device,
                out_w,
                crop_h,
                "lanczos_intermediate",
            );

            let lanczos_params = LanczosParams {
                raw_w,
                raw_h,
                ori_w,
                ori_h,
                out_w,
                out_h,
                crop_y0,
                crop_h,
                src_x0,
                src_y0,
                src_x1,
                src_y1,
                orientation,
                nearest_mode: nearest_u32,
                _pad0: 0,
                _pad1: 0,
            };

            let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lanczos_params_buf"),
                contents: bytemuck::bytes_of(&lanczos_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

            let uploaded_view = &res.textures.get(&self.image_id).unwrap().view;
            let inter_view = &res.inter_target.as_ref().unwrap().view;
            let final_view = &res.final_target.as_ref().unwrap().view;

            let bg_h = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lanczos_h_bg"),
                layout: &res.pass_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(uploaded_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params_buffer.as_entire_binding(),
                    },
                ],
            });

            let bg_v = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lanczos_v_bg"),
                layout: &res.pass_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(inter_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params_buffer.as_entire_binding(),
                    },
                ],
            });

            // Pass 1: Horizontal Lanczos3 -> inter_target
            {
                let mut rpass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("lanczos_h_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: inter_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&res.lanczos_h_pipeline);
                rpass.set_bind_group(0, &bg_h, &[]);
                rpass.draw(0..3, 0..1);
            }

            // Pass 2: Vertical Lanczos3 -> final_target
            {
                let mut rpass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("lanczos_v_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: final_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&res.lanczos_v_pipeline);
                rpass.set_bind_group(0, &bg_v, &[]);
                rpass.draw(0..3, 0..1);
            }

            res.last_render_key = Some(key);
        }

        if final_reallocated || res.cas_bind_group.is_none() {
            if let Some(final_target) = &res.final_target {
                res.cas_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("cas_bg"),
                    layout: &res.pass_bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&final_target.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: res.cas_uniform_buffer.as_entire_binding(),
                        },
                    ],
                }));
            }
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<GpuViewerResources>() else {
            return;
        };
        let Some(cas_bg) = &res.cas_bind_group else {
            return;
        };

        render_pass.set_pipeline(&res.cas_pipeline);
        render_pass.set_bind_group(0, cas_bg, &[]);
        render_pass.draw(0..3, 0..1);
    }
}
