use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        gpu_readback::{Readback, ReadbackComplete},
        render_asset::RenderAssets,
        render_graph::{self, RenderGraph, RenderLabel},
        render_resource::{
            binding_types::{storage_buffer_sized, texture_2d, texture_storage_2d, uniform_buffer},
            *,
        },
        renderer::{RenderContext, RenderDevice, RenderQueue},
        storage::{GpuShaderStorageBuffer, ShaderStorageBuffer},
        texture::GpuImage,
    },
    shader::PipelineCacheError,
};
use bytemuck::{Pod, Zeroable};
use rand::Rng as _;
use std::borrow::Cow;
use std::time::Instant;

const SHADER_ASSET_PATH: &str = "shaders/anneal.wgsl";

// Must match shader constants
const NUM_TRIANGLES: u32 = 500;
const FLOATS_PER_TRIANGLE: u32 = 10;
const NUM_INSTANCES: u32 = 12;
const STATE_SIZE: u32 = 16; // per instance state floats
const IMG_W: u32 = 200;
const IMG_H: u32 = 298;
const GRID_COLS: u32 = 4;
const GRID_ROWS: u32 = 3;
const TOTAL_W: u32 = IMG_W * GRID_COLS;
const TOTAL_H: u32 = IMG_H * GRID_ROWS;
const ITERS_PER_FRAME: u32 = 10;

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
    App::new()
        .insert_resource(ClearColor(Color::BLACK))
        .add_plugins((
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Mona Lisa - Simulated Annealing with Triangles".into(),
                        resolution: (TOTAL_W, TOTAL_H).into(),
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

fn setup(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut buffers: ResMut<Assets<ShaderStorageBuffer>>,
    asset_server: Res<AssetServer>,
) {
    // Load the Mona Lisa target image
    let target_handle: Handle<Image> = asset_server.load("mona_lisa.png");

    // Create output texture for the full grid
    let mut output_image =
        Image::new_target_texture(TOTAL_W, TOTAL_H, TextureFormat::Rgba8Unorm, None);
    output_image.asset_usage = RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD;
    output_image.texture_descriptor.usage =
        TextureUsages::COPY_DST | TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING;
    let output_handle = images.add(output_image);

    // Initialize triangle data on CPU
    let mut rng = rand::thread_rng();
    let total_triangle_floats = (NUM_INSTANCES * NUM_TRIANGLES * FLOATS_PER_TRIANGLE) as usize;
    let mut triangle_data = vec![0.0f32; total_triangle_floats];

    for i in 0..NUM_INSTANCES {
        for t in 0..NUM_TRIANGLES {
            let off = ((i * NUM_TRIANGLES + t) * FLOATS_PER_TRIANGLE) as usize;
            // Random vertex positions [0, 1]
            for v in 0..3 {
                triangle_data[off + (v as usize) * 2] = rng.r#gen::<f32>();
                triangle_data[off + (v as usize) * 2 + 1] = rng.r#gen::<f32>();
            }
            // Random color [0, 1]
            triangle_data[off + 6] = rng.r#gen::<f32>();
            triangle_data[off + 7] = rng.r#gen::<f32>();
            triangle_data[off + 8] = rng.r#gen::<f32>();
            // Random alpha [0.02, 0.8]
            triangle_data[off + 9] = rng.r#gen::<f32>() * 0.78 + 0.02;
        }
    }

    // Initialize per-instance state
    let total_state_floats = (NUM_INSTANCES * STATE_SIZE) as usize;
    let mut state_data = vec![0.0f32; total_state_floats];
    for i in 0..NUM_INSTANCES {
        let off = (i * STATE_SIZE) as usize;
        // rng_state (as f32 bits)
        let rng_seed: u32 = rng.r#gen();
        state_data[off] = f32::from_bits(rng_seed);
        // iteration = 0
        state_data[off + 1] = f32::from_bits(0u32);
        // current_score = max
        state_data[off + 2] = f32::from_bits(u32::MAX);
        // best_score = max
        state_data[off + 3] = f32::from_bits(u32::MAX);
        // temperature = 1.0
        state_data[off + 4] = 1.0;
    }

    // Score buffers (one u32 per instance)
    let scores_data = vec![0u32; NUM_INSTANCES as usize];

    // prev_scores as a ShaderStorageBuffer so we can use Readback
    let prev_scores_data: Vec<u32> = vec![u32::MAX; NUM_INSTANCES as usize];
    let mut prev_scores_buf = ShaderStorageBuffer::from(prev_scores_data.clone());
    prev_scores_buf.buffer_description.usage |= BufferUsages::COPY_SRC;
    let prev_scores_handle = buffers.add(prev_scores_buf);

    // state as a ShaderStorageBuffer so we can use Readback
    let mut state_buf = ShaderStorageBuffer::from(state_data.clone());
    state_buf.buffer_description.usage |= BufferUsages::COPY_SRC;
    let state_handle = buffers.add(state_buf);

    // Spawn a readback entity for the prev_scores buffer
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

    // Spawn a readback entity for the state buffer (to read iteration counts)
    commands
        .spawn(Readback::buffer(state_handle.clone()))
        .observe(
            |event: On<ReadbackComplete>, mut stats: ResMut<AnnealStats>| {
                let data: Vec<f32> = event.to_shader_type();
                // Extract iteration (index 1) from each instance's state block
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

    // Display the output as a sprite
    commands.spawn((Sprite {
        image: output_handle.clone(),
        custom_size: Some(Vec2::new(TOTAL_W as f32, TOTAL_H as f32)),
        ..default()
    },));
    commands.spawn(Camera2d);

    commands.insert_resource(AnnealResources {
        output_image: output_handle,
        target_image: target_handle,
        triangle_data,
        scores_data,
        state_handle,
        prev_scores_handle,
    });
}

#[derive(Resource)]
struct AnnealStats {
    latest_scores: Vec<u32>,
    latest_iterations: Vec<u32>,
    last_print: Instant,
}

impl Default for AnnealStats {
    fn default() -> Self {
        Self {
            latest_scores: vec![],
            latest_iterations: vec![],
            last_print: Instant::now(),
        }
    }
}

const MAX_ITERATIONS: u32 = 100_000;

fn print_stats(mut stats: ResMut<AnnealStats>) {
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

    let pixels = (IMG_W * IMG_H) as f64;
    let min_n = min as f64 / (pixels * 1000.0);
    let max_n = max as f64 / (pixels * 1000.0);
    let avg_n = avg / (pixels * 1000.0);

    // Use the max iteration across instances as the progress indicator
    let iter_min = stats.latest_iterations.iter().copied().min().unwrap_or(0);
    let iter_max = stats.latest_iterations.iter().copied().max().unwrap_or(0);

    println!(
        "iter: {}/{} (min {})  best: {:.4}  worst: {:.4}  avg: {:.4}",
        iter_max, MAX_ITERATIONS, iter_min, min_n, max_n, avg_n
    );
}

#[derive(Resource, Clone, ExtractResource)]
struct AnnealResources {
    output_image: Handle<Image>,
    target_image: Handle<Image>,
    triangle_data: Vec<f32>,
    scores_data: Vec<u32>,
    state_handle: Handle<ShaderStorageBuffer>,
    prev_scores_handle: Handle<ShaderStorageBuffer>,
}

struct AnnealPlugin;

impl Plugin for AnnealPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<AnnealStats>();
        app.add_plugins(ExtractResourcePlugin::<AnnealResources>::default());
        app.add_systems(Update, print_stats);

        let render_app = app.sub_app_mut(RenderApp);
        render_app
            .add_systems(RenderStartup, init_anneal_pipeline)
            .add_systems(
                Render,
                prepare_anneal_bind_group.in_set(RenderSystems::PrepareBindGroups),
            );

        let mut render_graph = render_app.world_mut().resource_mut::<RenderGraph>();
        render_graph.add_node(AnnealLabel, AnnealNode::default());
        render_graph.add_node_edge(AnnealLabel, bevy::render::graph::CameraDriverLabel);
    }
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct AnnealLabel;

#[derive(Resource)]
struct AnnealPipeline {
    bind_group_layout: BindGroupLayoutDescriptor,
    mutate_pipeline: CachedComputePipelineId,
    render_pipeline: CachedComputePipelineId,
    decide_pipeline: CachedComputePipelineId,
}

fn init_anneal_pipeline(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let bind_group_layout = BindGroupLayoutDescriptor::new(
        "AnnealBindGroupLayout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                // 0: params uniform
                uniform_buffer::<GpuParams>(false),
                // 1: triangles storage buffer (read_write)
                storage_buffer_sized(false, None),
                // 2: state storage buffer (read_write)
                storage_buffer_sized(false, None),
                // 3: target texture (sampled)
                texture_2d(TextureSampleType::Float { filterable: false }),
                // 4: output texture (storage, write)
                texture_storage_2d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                // 5: scores storage buffer (read_write)
                storage_buffer_sized(false, None),
                // 6: prev_scores storage buffer (read_write)
                storage_buffer_sized(false, None),
            ),
        ),
    );

    let shader = asset_server.load(SHADER_ASSET_PATH);

    let mutate_pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("anneal_mutate".into()),
        layout: vec![bind_group_layout.clone()],
        shader: shader.clone(),
        entry_point: Some(Cow::from("mutate")),
        ..default()
    });

    let render_pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("anneal_render".into()),
        layout: vec![bind_group_layout.clone()],
        shader: shader.clone(),
        entry_point: Some(Cow::from("render_and_score")),
        ..default()
    });

    let decide_pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("anneal_decide".into()),
        layout: vec![bind_group_layout.clone()],
        shader,
        entry_point: Some(Cow::from("decide")),
        ..default()
    });

    commands.insert_resource(AnnealPipeline {
        bind_group_layout,
        mutate_pipeline,
        render_pipeline,
        decide_pipeline,
    });
}

#[derive(Resource)]
struct AnnealBindGroup(BindGroup);

#[derive(Resource)]
struct AnnealGpuBuffers {
    params_buffer: Buffer,
    triangle_buffer: Buffer,
    scores_buffer: Buffer,
}

fn prepare_anneal_bind_group(
    mut commands: Commands,
    pipeline: Res<AnnealPipeline>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    _render_queue: Res<RenderQueue>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    gpu_buffers: Res<RenderAssets<GpuShaderStorageBuffer>>,
    anneal_res: Res<AnnealResources>,
    existing_buffers: Option<Res<AnnealGpuBuffers>>,
) {
    // Get GPU images
    let Some(output_gpu) = gpu_images.get(&anneal_res.output_image) else {
        return;
    };
    let Some(target_gpu) = gpu_images.get(&anneal_res.target_image) else {
        return;
    };
    // Get the GPU buffers from assets
    let Some(prev_scores_gpu) = gpu_buffers.get(&anneal_res.prev_scores_handle) else {
        return;
    };
    let Some(state_gpu) = gpu_buffers.get(&anneal_res.state_handle) else {
        return;
    };

    // Create or reuse GPU buffers (except prev_scores and state which come from assets)
    let buffers = if let Some(existing) = existing_buffers {
        existing.into_inner().clone()
    } else {
        let params = GpuParams {
            img_w: IMG_W,
            img_h: IMG_H,
            num_triangles: NUM_TRIANGLES,
            num_instances: NUM_INSTANCES,
            grid_cols: GRID_COLS,
            grid_rows: GRID_ROWS,
            total_w: TOTAL_W,
            total_h: TOTAL_H,
        };

        let params_buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("anneal_params"),
            contents: bytemuck::bytes_of(&params),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });

        let triangle_buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("anneal_triangles"),
            contents: bytemuck::cast_slice(&anneal_res.triangle_data),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });

        let scores_buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("anneal_scores"),
            contents: bytemuck::cast_slice(&anneal_res.scores_data),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });

        let buffers = AnnealGpuBuffers {
            params_buffer,
            triangle_buffer,
            scores_buffer,
        };
        commands.insert_resource(buffers.clone());
        buffers
    };

    let bind_group = render_device.create_bind_group(
        Some("anneal_bind_group"),
        &pipeline_cache.get_bind_group_layout(&pipeline.bind_group_layout),
        &BindGroupEntries::sequential((
            buffers.params_buffer.as_entire_buffer_binding(),
            buffers.triangle_buffer.as_entire_buffer_binding(),
            state_gpu.buffer.as_entire_buffer_binding(),
            &target_gpu.texture_view,
            &output_gpu.texture_view,
            buffers.scores_buffer.as_entire_buffer_binding(),
            prev_scores_gpu.buffer.as_entire_buffer_binding(),
        )),
    );

    commands.insert_resource(AnnealBindGroup(bind_group));
}

impl Clone for AnnealGpuBuffers {
    fn clone(&self) -> Self {
        Self {
            params_buffer: self.params_buffer.clone(),
            triangle_buffer: self.triangle_buffer.clone(),
            scores_buffer: self.scores_buffer.clone(),
        }
    }
}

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
        let pipeline = world.resource::<AnnealPipeline>();
        let pipeline_cache = world.resource::<PipelineCache>();

        match self.state {
            AnnealState::Loading => {
                // Check if all three pipelines are ready
                let mutate_ready = matches!(
                    pipeline_cache.get_compute_pipeline_state(pipeline.mutate_pipeline),
                    CachedPipelineState::Ok(_)
                );
                let render_ready = matches!(
                    pipeline_cache.get_compute_pipeline_state(pipeline.render_pipeline),
                    CachedPipelineState::Ok(_)
                );
                let decide_ready = matches!(
                    pipeline_cache.get_compute_pipeline_state(pipeline.decide_pipeline),
                    CachedPipelineState::Ok(_)
                );

                if mutate_ready && render_ready && decide_ready {
                    self.state = AnnealState::Running;
                }

                // Check for errors
                for pid in [
                    pipeline.mutate_pipeline,
                    pipeline.render_pipeline,
                    pipeline.decide_pipeline,
                ] {
                    if let CachedPipelineState::Err(err) =
                        pipeline_cache.get_compute_pipeline_state(pid)
                    {
                        if !matches!(err, PipelineCacheError::ShaderNotLoaded(_)) {
                            panic!("Pipeline error: {err}");
                        }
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

        let Some(bind_group) = world.get_resource::<AnnealBindGroup>() else {
            return Ok(());
        };

        let pipeline_cache = world.resource::<PipelineCache>();
        let pipeline = world.resource::<AnnealPipeline>();

        let mutate_pl = pipeline_cache
            .get_compute_pipeline(pipeline.mutate_pipeline)
            .unwrap();
        let render_pl = pipeline_cache
            .get_compute_pipeline(pipeline.render_pipeline)
            .unwrap();
        let decide_pl = pipeline_cache
            .get_compute_pipeline(pipeline.decide_pipeline)
            .unwrap();

        let wg_x = (IMG_W + 7) / 8;
        let wg_y = (IMG_H + 7) / 8;

        for _ in 0..ITERS_PER_FRAME {
            // Pass 1: Mutate
            {
                let mut pass =
                    render_context
                        .command_encoder()
                        .begin_compute_pass(&ComputePassDescriptor {
                            label: Some("anneal_mutate_pass"),
                            ..default()
                        });
                pass.set_bind_group(0, &bind_group.0, &[]);
                pass.set_pipeline(mutate_pl);
                pass.dispatch_workgroups(NUM_INSTANCES, 1, 1);
            }

            // Pass 2: Render and Score
            {
                let mut pass =
                    render_context
                        .command_encoder()
                        .begin_compute_pass(&ComputePassDescriptor {
                            label: Some("anneal_render_pass"),
                            ..default()
                        });
                pass.set_bind_group(0, &bind_group.0, &[]);
                pass.set_pipeline(render_pl);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }

            // Pass 3: Decide
            {
                let mut pass =
                    render_context
                        .command_encoder()
                        .begin_compute_pass(&ComputePassDescriptor {
                            label: Some("anneal_decide_pass"),
                            ..default()
                        });
                pass.set_bind_group(0, &bind_group.0, &[]);
                pass.set_pipeline(decide_pl);
                pass.dispatch_workgroups(NUM_INSTANCES, 1, 1);
            }
        }

        Ok(())
    }
}
