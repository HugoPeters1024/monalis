use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    winit::{UpdateMode, WinitSettings},
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        gpu_readback::{Readback, ReadbackComplete},
        render_asset::RenderAssets,
        render_graph::{self, RenderGraph, RenderLabel},
        render_resource::{
            binding_types::{
                storage_buffer_read_only_sized, storage_buffer_sized, texture_2d, uniform_buffer,
            },
            *,
        },
        renderer::{RenderContext, RenderDevice, RenderQueue},
        storage::{GpuShaderStorageBuffer, ShaderStorageBuffer},
        texture::GpuImage,
    },
    shader::PipelineCacheError,
};
use bevy::shader::ShaderDefVal;
use bytemuck::{Pod, Zeroable};
use rand::Rng as _;
use std::borrow::Cow;
use std::time::Instant;

const COMPUTE_SHADER_PATH: &str = "shaders/anneal.wgsl";
const TRIANGLE_SHADER_PATH: &str = "shaders/triangles.wgsl";

// Constants that don't depend on image size
const NUM_TRIANGLES: u32 = 200;
const FLOATS_PER_TRIANGLE: u32 = 16;
const STATE_SIZE: u32 = 22;
const GRID_COLS: u32 = 6;
const GRID_ROWS: u32 = 4;
const NUM_INSTANCES: u32 = GRID_COLS * GRID_ROWS;
const INITIAL_ITERS_PER_FRAME: u32 = 50;
const TARGET_FPS: f64 = 30.0;
const MAX_ITERATIONS: u32 = 1_000_000;

#[derive(Resource, Clone, Copy, ExtractResource)]
struct ItersPerFrame(u32);

const DEFAULT_IMAGE: &str = "mona_lisa.png";

/// Image dimensions derived at startup from the actual target image.
#[derive(Resource, Clone, Copy, ExtractResource)]
struct ImageDims {
    img_w: u32,
    img_h: u32,
    total_w: u32,
    total_h: u32,
}

impl ImageDims {
    fn from_image_file(path: &std::path::Path) -> Self {
        let img = image::open(path).unwrap_or_else(|e| {
            panic!("Failed to open target image {}: {e}", path.display());
        });
        let img_w = img.width();
        let img_h = img.height();
        let total_w = img_w * GRID_COLS;
        let total_h = img_h * GRID_ROWS;
        println!("Target image: {}x{} -> grid {}x{}", img_w, img_h, total_w, total_h);
        Self { img_w, img_h, total_w, total_h }
    }
}

fn shader_defs(dims: &ImageDims) -> Vec<ShaderDefVal> {
    vec![
        ShaderDefVal::UInt("NUM_TRIANGLES".into(), NUM_TRIANGLES),
        ShaderDefVal::UInt("FLOATS_PER_TRIANGLE".into(), FLOATS_PER_TRIANGLE),
        ShaderDefVal::UInt("STATE_SIZE".into(), STATE_SIZE),
        ShaderDefVal::UInt("IMG_W".into(), dims.img_w),
        ShaderDefVal::UInt("IMG_H".into(), dims.img_h),
        ShaderDefVal::UInt("MAX_ITERATIONS".into(), MAX_ITERATIONS),
        ShaderDefVal::UInt("NUM_INSTANCES".into(), NUM_INSTANCES),
        ShaderDefVal::UInt("GRID_COLS".into(), GRID_COLS),
        ShaderDefVal::UInt("GRID_ROWS".into(), GRID_ROWS),
        ShaderDefVal::UInt("TOTAL_W".into(), dims.total_w),
        ShaderDefVal::UInt("TOTAL_H".into(), dims.total_h),
    ]
}

#[derive(Clone, Copy, Pod, Zeroable, ShaderType)]
#[repr(C)]
struct GpuParams {
    img_w: u32,
    img_h: u32,
    num_triangles: u32,
    num_instances: u32,
    grid_cols: u32,
    grid_rows: u32,
    total_w: u32,
    total_h: u32,
}

fn main() {
    // Determine which image to use (first CLI arg, or default)
    let image_name = std::env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_IMAGE.to_string());

    // Read image dimensions from the actual file before building the app
    let assets_dir = std::path::PathBuf::from("assets");
    let image_path = assets_dir.join(&image_name);
    let dims = ImageDims::from_image_file(&image_path);

    App::new()
        .insert_resource(WinitSettings {
            focused_mode: UpdateMode::Continuous,
            unfocused_mode: UpdateMode::Continuous,
        })
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(dims)
        .insert_resource(TargetImageName(image_name))
        .insert_resource(ItersPerFrame(INITIAL_ITERS_PER_FRAME))
        .add_plugins((
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Simulated Annealing with Triangles".into(),
                        resolution: (dims.total_w, dims.total_h).into(),
                        present_mode: bevy::window::PresentMode::Immediate,
                        ..default()
                    }),
                    ..default()
                })
                .set(ImagePlugin::default_nearest()),
            AnnealPlugin,
        ))
        .add_systems(Startup, setup)
        .run();
}

#[derive(Resource, Clone)]
struct TargetImageName(String);

fn setup(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut buffers: ResMut<Assets<ShaderStorageBuffer>>,
    asset_server: Res<AssetServer>,
    dims: Res<ImageDims>,
    image_name: Res<TargetImageName>,
) {
    let target_handle: Handle<Image> = asset_server.load(image_name.0.clone());

    // Output texture: used as render target AND read by compute score shader
    let mut output_image =
        Image::new_target_texture(dims.total_w, dims.total_h, TextureFormat::Rgba8UnormSrgb, None);
    output_image.asset_usage = RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD;
    output_image.texture_descriptor.usage =
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
    let output_handle = images.add(output_image);

    // Initialize triangle data
    let mut rng = rand::thread_rng();
    let total_triangle_floats = (NUM_INSTANCES * NUM_TRIANGLES * FLOATS_PER_TRIANGLE) as usize;
    let mut triangle_data = vec![0.0f32; total_triangle_floats];

    for i in 0..NUM_INSTANCES {
        for t in 0..NUM_TRIANGLES {
            let off = ((i * NUM_TRIANGLES + t) * FLOATS_PER_TRIANGLE) as usize;
            // Pick a random center and radius (squared random biases toward smaller triangles)
            let cx: f32 = rng.r#gen();
            let cy: f32 = rng.r#gen();
            let r: f32 = rng.r#gen::<f32>() * rng.r#gen::<f32>() * 0.5;
            for v in 0..3 {
                triangle_data[off + (v as usize) * 2] =
                    (cx + (rng.r#gen::<f32>() - 0.5) * r * 2.0).clamp(0.0, 1.0);
                triangle_data[off + (v as usize) * 2 + 1] =
                    (cy + (rng.r#gen::<f32>() - 0.5) * r * 2.0).clamp(0.0, 1.0);
            }
            // Per-vertex RGB colors
            for v in 0..3 {
                triangle_data[off + 6 + (v as usize) * 3] = rng.r#gen::<f32>();
                triangle_data[off + 6 + (v as usize) * 3 + 1] = rng.r#gen::<f32>();
                triangle_data[off + 6 + (v as usize) * 3 + 2] = rng.r#gen::<f32>();
            }
            // Shared alpha
            triangle_data[off + 15] = 0.02;
        }
    }

    // Triangle buffer as ShaderStorageBuffer (shared between render and compute)
    let mut tri_buf = ShaderStorageBuffer::from(triangle_data.clone());
    tri_buf.buffer_description.usage |= BufferUsages::COPY_SRC;
    let triangle_handle = buffers.add(tri_buf);

    // Initialize per-instance state
    let total_state_floats = (NUM_INSTANCES * STATE_SIZE) as usize;
    let mut state_data = vec![0.0f32; total_state_floats];
    for i in 0..NUM_INSTANCES {
        let off = (i * STATE_SIZE) as usize;
        let rng_seed: u32 = rng.r#gen();
        state_data[off] = f32::from_bits(rng_seed);
        state_data[off + 1] = f32::from_bits(0u32);
        state_data[off + 2] = f32::from_bits(u32::MAX);
        state_data[off + 3] = f32::from_bits(u32::MAX);
        state_data[off + 4] = 1.0;
    }

    let mut state_buf = ShaderStorageBuffer::from(state_data.clone());
    state_buf.buffer_description.usage |= BufferUsages::COPY_SRC;
    let state_handle = buffers.add(state_buf);

    // Score buffers
    let scores_data = vec![0u32; NUM_INSTANCES as usize];
    let mut scores_buf = ShaderStorageBuffer::from(scores_data);
    scores_buf.buffer_description.usage |= BufferUsages::COPY_SRC;
    let scores_handle = buffers.add(scores_buf);

    let prev_scores_data: Vec<u32> = vec![u32::MAX; NUM_INSTANCES as usize];
    let mut prev_scores_buf = ShaderStorageBuffer::from(prev_scores_data);
    prev_scores_buf.buffer_description.usage |= BufferUsages::COPY_SRC;
    let prev_scores_handle = buffers.add(prev_scores_buf);

    // Readback for scores
    commands
        .spawn(Readback::buffer(prev_scores_handle.clone()))
        .observe(
            |event: On<ReadbackComplete>, mut stats: ResMut<AnnealStats>| {
                let data: Vec<u32> = event.to_shader_type();
                if data.len() == NUM_INSTANCES as usize {
                    stats.latest_scores = data;
                }
            },
        );

    // Readback for state (iteration counts)
    commands
        .spawn(Readback::buffer(state_handle.clone()))
        .observe(
            |event: On<ReadbackComplete>, mut stats: ResMut<AnnealStats>| {
                let data: Vec<f32> = event.to_shader_type();
                let mut iters = Vec::with_capacity(NUM_INSTANCES as usize);
                for i in 0..NUM_INSTANCES as usize {
                    let off = i * STATE_SIZE as usize;
                    if off + 1 < data.len() {
                        iters.push(f32::to_bits(data[off + 1]));
                    }
                }
                if iters.len() == NUM_INSTANCES as usize {
                    stats.latest_iterations = iters;
                }
            },
        );

    // Display sprite
    commands.spawn((Sprite {
        image: output_handle.clone(),
        custom_size: Some(Vec2::new(dims.total_w as f32, dims.total_h as f32)),
        ..default()
    },));
    commands.spawn(Camera2d);

    commands.insert_resource(AnnealResources {
        output_image: output_handle,
        target_image: target_handle,
        triangle_handle,
        state_handle,
        scores_handle,
        prev_scores_handle,
    });
}

// ---- Stats ----

#[derive(Resource)]
struct AnnealStats {
    latest_scores: Vec<u32>,
    latest_iterations: Vec<u32>,
    last_print: Instant,
    frame_count: u64,
    last_fps_tick: Instant,
    avg_fps: f64,
}

impl Default for AnnealStats {
    fn default() -> Self {
        let now = Instant::now();
        Self {
            latest_scores: vec![],
            latest_iterations: vec![],
            last_print: now,
            frame_count: 0,
            last_fps_tick: now,
            avg_fps: 0.0,
        }
    }
}

fn print_stats(mut stats: ResMut<AnnealStats>, dims: Res<ImageDims>, mut iters: ResMut<ItersPerFrame>) {
    // Update FPS every frame
    stats.frame_count += 1;
    let fps_elapsed = stats.last_fps_tick.elapsed().as_secs_f64();
    if fps_elapsed >= 0.5 {
        let instant_fps = stats.frame_count as f64 / fps_elapsed;
        // Exponential moving average (smoothing factor 0.3)
        if stats.avg_fps == 0.0 {
            stats.avg_fps = instant_fps;
        } else {
            stats.avg_fps = 0.3 * instant_fps + 0.7 * stats.avg_fps;
        }
        stats.frame_count = 0;
        stats.last_fps_tick = Instant::now();

        // Adaptive iters_per_frame: scale proportionally to hit TARGET_FPS
        if stats.avg_fps > 0.0 {
            let ratio = stats.avg_fps / TARGET_FPS;
            let new_iters = (iters.0 as f64 * ratio).round() as u32;
            iters.0 = new_iters.clamp(1, 10_000);
        }
    }

    if stats.last_print.elapsed().as_secs_f32() < 2.0 {
        return;
    }
    if stats.latest_scores.is_empty() || stats.latest_iterations.is_empty() {
        return;
    }
    stats.last_print = Instant::now();

    let scores = &stats.latest_scores;
    let min = scores.iter().copied().min().unwrap_or(0);
    let max = scores.iter().copied().max().unwrap_or(0);
    let avg = scores.iter().copied().map(|s| s as f64).sum::<f64>() / scores.len() as f64;

    let pixels = (dims.img_w * dims.img_h) as f64;
    let min_n = min as f64 / (pixels * 10000.0);
    let max_n = max as f64 / (pixels * 10000.0);
    let avg_n = avg / (pixels * 10000.0);

    let iter_max = stats.latest_iterations.iter().copied().max().unwrap_or(0);
    let iters_per_sec = stats.avg_fps * iters.0 as f64;

    println!(
        "iter: {}/{} best: {:.8}  worst: {:.8}  avg: {:.8}  fps: {:.1}  iters/s: {:.0}  batch: {}",
        iter_max, MAX_ITERATIONS, min_n, max_n, avg_n, stats.avg_fps, iters_per_sec, iters.0
    );
    use std::io::Write;
    std::io::stdout().flush().ok();
}

// ---- Resources ----

#[derive(Resource, Clone, ExtractResource)]
struct AnnealResources {
    output_image: Handle<Image>,
    target_image: Handle<Image>,
    triangle_handle: Handle<ShaderStorageBuffer>,
    state_handle: Handle<ShaderStorageBuffer>,
    scores_handle: Handle<ShaderStorageBuffer>,
    prev_scores_handle: Handle<ShaderStorageBuffer>,
}

// ---- Plugin ----

struct AnnealPlugin;

impl Plugin for AnnealPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AnnealStats>();
        app.add_plugins(ExtractResourcePlugin::<AnnealResources>::default());
        app.add_plugins(ExtractResourcePlugin::<ImageDims>::default());
        app.add_plugins(ExtractResourcePlugin::<ItersPerFrame>::default());
        app.add_systems(Update, print_stats);

        // Insert ImageDims directly into the render world so it's available
        // for RenderStartup (before the first extraction has run).
        let dims = *app.world().resource::<ImageDims>();

        let render_app = app.sub_app_mut(RenderApp);
        render_app.insert_resource(dims);
        render_app
            .add_systems(RenderStartup, init_pipelines)
            .add_systems(
                Render,
                prepare_bind_groups.in_set(RenderSystems::PrepareBindGroups),
            );

        let mut render_graph = render_app.world_mut().resource_mut::<RenderGraph>();
        render_graph.add_node(AnnealLabel, AnnealNode::default());
        render_graph.add_node_edge(AnnealLabel, bevy::render::graph::CameraDriverLabel);
    }
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct AnnealLabel;

// ---- Pipelines ----

#[derive(Resource)]
struct AnnealPipelines {
    // Compute pipelines
    compute_bind_group_layout: BindGroupLayoutDescriptor,
    mutate_pipeline: CachedComputePipelineId,
    score_pipeline: CachedComputePipelineId,
    decide_pipeline: CachedComputePipelineId,
    // Render pipeline for triangle rasterization
    render_bind_group_layout: BindGroupLayoutDescriptor,
    triangle_pipeline: CachedRenderPipelineId,
}

fn init_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
    dims: Res<ImageDims>,
) {
    // ---- Compute bind group layout ----
    // 0: params, 1: triangles (rw), 2: state (rw), 3: target_tex, 4: rendered_tex, 5: scores (rw), 6: prev_scores (rw)
    let compute_bind_group_layout = BindGroupLayoutDescriptor::new(
        "AnnealComputeLayout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<GpuParams>(false),
                storage_buffer_sized(false, None), // triangles
                storage_buffer_sized(false, None), // state
                texture_2d(TextureSampleType::Float { filterable: true }), // target (sRGB)
                texture_2d(TextureSampleType::Float { filterable: true }), // rendered (sRGB)
                storage_buffer_sized(false, None), // scores
                storage_buffer_sized(false, None), // prev_scores
            ),
        ),
    );

    let compute_shader = asset_server.load(COMPUTE_SHADER_PATH);
    let defs = shader_defs(&dims);

    let mutate_pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("anneal_mutate".into()),
        layout: vec![compute_bind_group_layout.clone()],
        shader: compute_shader.clone(),
        shader_defs: defs.clone(),
        entry_point: Some(Cow::from("mutate")),
        ..default()
    });

    let score_pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("anneal_score".into()),
        layout: vec![compute_bind_group_layout.clone()],
        shader: compute_shader.clone(),
        shader_defs: defs.clone(),
        entry_point: Some(Cow::from("score")),
        ..default()
    });

    let decide_pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("anneal_decide".into()),
        layout: vec![compute_bind_group_layout.clone()],
        shader: compute_shader,
        shader_defs: defs.clone(),
        entry_point: Some(Cow::from("decide")),
        ..default()
    });

    // ---- Render bind group layout ----
    // 0: params, 1: triangles (read-only for vertex shader)
    let render_bind_group_layout = BindGroupLayoutDescriptor::new(
        "AnnealRenderLayout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX,
            (
                uniform_buffer::<GpuParams>(false),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    );

    let triangle_shader = asset_server.load(TRIANGLE_SHADER_PATH);

    let triangle_pipeline = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("anneal_triangle_render".into()),
        layout: vec![render_bind_group_layout.clone()],
        vertex: VertexState {
            shader: triangle_shader.clone(),
            entry_point: Some(Cow::from("vs_main")),
            shader_defs: defs.clone(),
            buffers: vec![], // No vertex buffers - we read from storage buffer
        },
        fragment: Some(FragmentState {
            shader: triangle_shader,
            entry_point: Some(Cow::from("fs_main")),
            shader_defs: defs,
            targets: vec![Some(ColorTargetState {
                format: TextureFormat::Rgba8UnormSrgb,
                blend: Some(BlendState {
                    color: BlendComponent {
                        src_factor: BlendFactor::SrcAlpha,
                        dst_factor: BlendFactor::OneMinusSrcAlpha,
                        operation: BlendOperation::Add,
                    },
                    alpha: BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::OneMinusSrcAlpha,
                        operation: BlendOperation::Add,
                    },
                }),
                write_mask: ColorWrites::ALL,
            })],
        }),
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            ..default()
        },
        depth_stencil: None,
        multisample: MultisampleState::default(),
        push_constant_ranges: vec![],
        zero_initialize_workgroup_memory: false,
    });

    commands.insert_resource(AnnealPipelines {
        compute_bind_group_layout,
        mutate_pipeline,
        score_pipeline,
        decide_pipeline,
        render_bind_group_layout,
        triangle_pipeline,
    });
}

// ---- Bind Groups ----

#[derive(Resource)]
struct AnnealBindGroups {
    compute_bind_group: BindGroup,
    render_bind_group: BindGroup,
    params_buffer: Buffer,
    output_texture_view: TextureView,
}

fn prepare_bind_groups(
    mut commands: Commands,
    pipelines: Res<AnnealPipelines>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    _render_queue: Res<RenderQueue>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    gpu_buffers: Res<RenderAssets<GpuShaderStorageBuffer>>,
    anneal_res: Res<AnnealResources>,
    existing: Option<Res<AnnealBindGroups>>,
    dims: Res<ImageDims>,
) {
    let Some(output_gpu) = gpu_images.get(&anneal_res.output_image) else {
        return;
    };
    let Some(target_gpu) = gpu_images.get(&anneal_res.target_image) else {
        return;
    };
    let Some(triangles_gpu) = gpu_buffers.get(&anneal_res.triangle_handle) else {
        return;
    };
    let Some(state_gpu) = gpu_buffers.get(&anneal_res.state_handle) else {
        return;
    };
    let Some(scores_gpu) = gpu_buffers.get(&anneal_res.scores_handle) else {
        return;
    };
    let Some(prev_scores_gpu) = gpu_buffers.get(&anneal_res.prev_scores_handle) else {
        return;
    };

    // Create or reuse params buffer
    let params_buffer = if let Some(ref existing) = existing {
        existing.params_buffer.clone()
    } else {
        let params = GpuParams {
            img_w: dims.img_w,
            img_h: dims.img_h,
            num_triangles: NUM_TRIANGLES,
            num_instances: NUM_INSTANCES,
            grid_cols: GRID_COLS,
            grid_rows: GRID_ROWS,
            total_w: dims.total_w,
            total_h: dims.total_h,
        };
        render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("anneal_params"),
            contents: bytemuck::bytes_of(&params),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        })
    };

    // Compute bind group
    let compute_bind_group = render_device.create_bind_group(
        Some("anneal_compute_bg"),
        &pipeline_cache.get_bind_group_layout(&pipelines.compute_bind_group_layout),
        &BindGroupEntries::sequential((
            params_buffer.as_entire_buffer_binding(),
            triangles_gpu.buffer.as_entire_buffer_binding(),
            state_gpu.buffer.as_entire_buffer_binding(),
            &target_gpu.texture_view,
            &output_gpu.texture_view,
            scores_gpu.buffer.as_entire_buffer_binding(),
            prev_scores_gpu.buffer.as_entire_buffer_binding(),
        )),
    );

    // Render bind group
    let render_bind_group = render_device.create_bind_group(
        Some("anneal_render_bg"),
        &pipeline_cache.get_bind_group_layout(&pipelines.render_bind_group_layout),
        &BindGroupEntries::sequential((
            params_buffer.as_entire_buffer_binding(),
            triangles_gpu.buffer.as_entire_buffer_binding(),
        )),
    );

    commands.insert_resource(AnnealBindGroups {
        compute_bind_group,
        render_bind_group,
        params_buffer,
        output_texture_view: output_gpu.texture_view.clone(),
    });
}

// ---- Render Graph Node ----

enum AnnealState {
    Loading,
    Running,
}

struct AnnealNode {
    state: AnnealState,
}

impl Default for AnnealNode {
    fn default() -> Self {
        Self {
            state: AnnealState::Loading,
        }
    }
}

impl render_graph::Node for AnnealNode {
    fn update(&mut self, world: &mut World) {
        let pipeline = world.resource::<AnnealPipelines>();
        let pipeline_cache = world.resource::<PipelineCache>();

        match self.state {
            AnnealState::Loading => {
                let all_compute_ready = [
                    pipeline.mutate_pipeline,
                    pipeline.score_pipeline,
                    pipeline.decide_pipeline,
                ]
                .iter()
                .all(|&pid| {
                    matches!(
                        pipeline_cache.get_compute_pipeline_state(pid),
                        CachedPipelineState::Ok(_)
                    )
                });

                let render_ready = matches!(
                    pipeline_cache.get_render_pipeline_state(pipeline.triangle_pipeline),
                    CachedPipelineState::Ok(_)
                );

                if all_compute_ready && render_ready {
                    self.state = AnnealState::Running;
                }

                // Check for errors
                for pid in [
                    pipeline.mutate_pipeline,
                    pipeline.score_pipeline,
                    pipeline.decide_pipeline,
                ] {
                    if let CachedPipelineState::Err(err) =
                        pipeline_cache.get_compute_pipeline_state(pid)
                    {
                        if !matches!(err, PipelineCacheError::ShaderNotLoaded(_)) {
                            panic!("Compute pipeline error: {err}");
                        }
                    }
                }
                if let CachedPipelineState::Err(err) =
                    pipeline_cache.get_render_pipeline_state(pipeline.triangle_pipeline)
                {
                    if !matches!(err, PipelineCacheError::ShaderNotLoaded(_)) {
                        panic!("Render pipeline error: {err}");
                    }
                }
            }
            AnnealState::Running => {}
        }
    }

    fn run(
        &self,
        _graph: &mut render_graph::RenderGraphContext,
        render_context: &mut RenderContext,
        world: &World,
    ) -> Result<(), render_graph::NodeRunError> {
        if !matches!(self.state, AnnealState::Running) {
            return Ok(());
        }

        let Some(bind_groups) = world.get_resource::<AnnealBindGroups>() else {
            return Ok(());
        };

        let pipeline_cache = world.resource::<PipelineCache>();
        let pipelines = world.resource::<AnnealPipelines>();

        let mutate_pl = pipeline_cache
            .get_compute_pipeline(pipelines.mutate_pipeline)
            .unwrap();
        let score_pl = pipeline_cache
            .get_compute_pipeline(pipelines.score_pipeline)
            .unwrap();
        let decide_pl = pipeline_cache
            .get_compute_pipeline(pipelines.decide_pipeline)
            .unwrap();
        let triangle_pl = pipeline_cache
            .get_render_pipeline(pipelines.triangle_pipeline)
            .unwrap();

        let dims = world.resource::<ImageDims>();
        let iters_per_frame = world
            .get_resource::<ItersPerFrame>()
            .map_or(INITIAL_ITERS_PER_FRAME, |r| r.0);
        let wg_x = (dims.img_w + 7) / 8;
        let wg_y = (dims.img_h + 7) / 8;
        let total_vertices = NUM_INSTANCES * NUM_TRIANGLES * 3;

        // Fused loop: we merge adjacent compute passes across iteration
        // boundaries to minimize pass transitions.
        //
        // Iteration structure:
        //   1. compute: mutate (first iter only, or fused with previous score+decide)
        //   2. render: rasterize all triangles
        //   3. compute: score + decide + mutate(next iter)
        //
        // This gives 2 pass transitions per iteration instead of 4.

        for i in 0..iters_per_frame {
            // Compute pass: mutate for this iteration
            // (For i==0 this is standalone; for i>0 it was already dispatched
            //  in the fused score+decide+mutate pass of the previous iteration)
            if i == 0 {
                let mut pass =
                    render_context
                        .command_encoder()
                        .begin_compute_pass(&ComputePassDescriptor {
                            label: Some("anneal_mutate"),
                            ..default()
                        });
                pass.set_bind_group(0, &bind_groups.compute_bind_group, &[]);
                pass.set_pipeline(mutate_pl);
                pass.dispatch_workgroups(NUM_INSTANCES, 1, 1);
            }

            // Render pass: rasterize all triangles
            {
                let mut pass =
                    render_context
                        .command_encoder()
                        .begin_render_pass(&RenderPassDescriptor {
                            label: Some("anneal_triangle_render"),
                            color_attachments: &[Some(RenderPassColorAttachment {
                                view: &bind_groups.output_texture_view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: Operations::default(),
                            })],
                            depth_stencil_attachment: None,
                            ..default()
                        });
                pass.set_pipeline(triangle_pl);
                pass.set_bind_group(0, &bind_groups.render_bind_group, &[]);
                pass.draw(0..total_vertices, 0..1);
            }

            // Fused compute pass: score + decide (+ mutate for next iteration)
            {
                let mut pass =
                    render_context
                        .command_encoder()
                        .begin_compute_pass(&ComputePassDescriptor {
                            label: Some("anneal_score_decide"),
                            ..default()
                        });
                pass.set_bind_group(0, &bind_groups.compute_bind_group, &[]);

                // Score
                pass.set_pipeline(score_pl);
                pass.dispatch_workgroups(wg_x, wg_y, NUM_INSTANCES);

                // Decide
                pass.set_pipeline(decide_pl);
                pass.dispatch_workgroups(NUM_INSTANCES, 1, 1);

                // Mutate for next iteration (skip on last iteration)
                if i + 1 < iters_per_frame {
                    pass.set_pipeline(mutate_pl);
                    pass.dispatch_workgroups(NUM_INSTANCES, 1, 1);
                }
            }
        }

        Ok(())
    }
}
