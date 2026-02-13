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

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(target_arch = "wasm32")]
use web_time::Instant;

const COMPUTE_SHADER_PATH: &str = "shaders/anneal.wgsl";
const TRIANGLE_SHADER_PATH: &str = "shaders/triangles.wgsl";

// Constants that don't depend on image size
const DEFAULT_NUM_TRIANGLES: u32 = 100;
const FLOATS_PER_TRIANGLE: u32 = 16;
const STATE_SIZE: u32 = 22;
const GRID_COLS: u32 = 6;
const GRID_ROWS: u32 = 4;
const NUM_INSTANCES: u32 = GRID_COLS * GRID_ROWS;
const INITIAL_ITERS_PER_FRAME: u32 = 50;
const TARGET_FPS: f64 = 25.0;
const DEFAULT_MAX_ITERATIONS: u32 = 1_000_000;
const MAX_IMAGE_DIM: u32 = 192;
const PROGRESS_BAR_HEIGHT: f32 = 16.0;

#[derive(Resource, Clone, Copy, ExtractResource)]
struct MaxIterations(u32);

#[derive(Resource, Clone, Copy, ExtractResource)]
struct NumTriangles(u32);

#[derive(Resource, Clone, Copy, ExtractResource)]
struct ItersPerFrame(u32);

/// CPU-side iteration counter — incremented by iters_per_frame each frame.
#[derive(Resource, Default)]
struct IterationCount(u64);

const DEFAULT_IMAGE: &str = "mona_lisa.png";

const BUILTIN_IMAGES: &[(&str, &str)] = &[
    ("Mona Lisa", "mona_lisa.png"),
    ("Girl with a Pearl Earring", "pearl.png"),
];

/// Image dimensions derived at startup from the actual target image.
#[derive(Resource, Clone, Copy, ExtractResource)]
struct ImageDims {
    img_w: u32,
    img_h: u32,
    total_w: u32,
    total_h: u32,
}

impl ImageDims {
    fn from_size(img_w: u32, img_h: u32) -> Self {
        let total_w = img_w * GRID_COLS;
        let total_h = img_h * GRID_ROWS;
        info!("Target image: {}x{} -> grid {}x{}", img_w, img_h, total_w, total_h);
        Self { img_w, img_h, total_w, total_h }
    }
}

fn shader_defs(dims: &ImageDims, max_iters: u32, num_triangles: u32) -> Vec<ShaderDefVal> {
    vec![
        ShaderDefVal::UInt("NUM_TRIANGLES".into(), num_triangles),
        ShaderDefVal::UInt("FLOATS_PER_TRIANGLE".into(), FLOATS_PER_TRIANGLE),
        ShaderDefVal::UInt("STATE_SIZE".into(), STATE_SIZE),
        ShaderDefVal::UInt("IMG_W".into(), dims.img_w),
        ShaderDefVal::UInt("IMG_H".into(), dims.img_h),
        ShaderDefVal::UInt("MAX_ITERATIONS".into(), max_iters),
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

/// Decodes raw image bytes and downscales so neither dimension exceeds MAX_IMAGE_DIM.
fn decode_and_downscale(raw: &[u8]) -> image::DynamicImage {
    let img = image::load_from_memory(raw)
        .unwrap_or_else(|e| panic!("Failed to decode target image: {e}"));
    let w = img.width();
    let h = img.height();
    if w <= MAX_IMAGE_DIM && h <= MAX_IMAGE_DIM {
        return img;
    }
    let scale = (MAX_IMAGE_DIM as f64 / w as f64).min(MAX_IMAGE_DIM as f64 / h as f64);
    let new_w = (w as f64 * scale).round() as u32;
    let new_h = (h as f64 * scale).round() as u32;
    info!("Downscaling image from {}x{} to {}x{}", w, h, new_w, new_h);
    img.resize_exact(new_w, new_h, image::imageops::FilterType::Lanczos3)
}

/// Holds the processed (decoded + downscaled) RGBA image chosen by the user.
#[derive(Resource, Clone)]
#[allow(dead_code)]
struct ChosenImage {
    /// RGBA8 pixel data
    rgba: Vec<u8>,
    width: u32,
    height: u32,
    /// Original file name for display/debugging
    name: String,
}

impl ChosenImage {
    fn from_raw_bytes(raw: &[u8], name: String) -> Self {
        let img = decode_and_downscale(raw);
        let rgba_img = img.to_rgba8();
        let (w, h) = rgba_img.dimensions();
        Self {
            rgba: rgba_img.into_raw(),
            width: w,
            height: h,
            name,
        }
    }
}

/// Starts the Bevy app once we have the processed image.
fn run_app(chosen: ChosenImage, max_iterations: u32, num_triangles: u32) {
    let dims = ImageDims::from_size(chosen.width, chosen.height);

    App::new()
        .insert_resource(WinitSettings {
            focused_mode: UpdateMode::Continuous,
            unfocused_mode: UpdateMode::Continuous,
        })
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(dims)
        .insert_resource(chosen)
        .insert_resource(MaxIterations(max_iterations))
        .insert_resource(NumTriangles(num_triangles))
        .insert_resource(ItersPerFrame(INITIAL_ITERS_PER_FRAME))
        .add_plugins((
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Simulated Annealing with Triangles".into(),
                        resolution: (dims.total_w, dims.total_h + PROGRESS_BAR_HEIGHT as u32).into(),
                        present_mode: bevy::window::PresentMode::AutoNoVsync,
                        canvas: Some("#monalis-canvas".to_string()),
                        fit_canvas_to_parent: true,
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

// ---- Native entry point ----
#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use std::io::Write;

    // Check CLI args first
    let image_arg = std::env::args().nth(1);

    let chosen = if let Some(ref name) = image_arg {
        // User provided an image path as CLI argument
        let path = std::path::PathBuf::from("assets").join(name);
        if path.exists() {
            let bytes = std::fs::read(&path).unwrap_or_else(|e| {
                panic!("Failed to read {}: {e}", path.display());
            });
            ChosenImage::from_raw_bytes(&bytes, name.clone())
        } else {
            // Try as an absolute/relative path
            let bytes = std::fs::read(name).unwrap_or_else(|e| {
                panic!("Failed to read {name}: {e}");
            });
            let file_name = std::path::Path::new(name)
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            ChosenImage::from_raw_bytes(&bytes, file_name)
        }
    } else {
        // Show a menu of built-in images + custom file picker
        println!("Choose an image:");
        for (i, (label, _)) in BUILTIN_IMAGES.iter().enumerate() {
            println!("  {}) {label}", i + 1);
        }
        println!("  {}) Pick a custom file...", BUILTIN_IMAGES.len() + 1);
        print!("Choice [1]: ");
        std::io::stdout().flush().ok();

        let mut input = String::new();
        std::io::stdin().read_line(&mut input).ok();
        let trimmed = input.trim();
        let choice: usize = if trimmed.is_empty() {
            1
        } else {
            trimmed.parse().unwrap_or(1)
        };

        if choice >= 1 && choice <= BUILTIN_IMAGES.len() {
            let (label, filename) = BUILTIN_IMAGES[choice - 1];
            let path = std::path::PathBuf::from("assets").join(filename);
            let bytes = std::fs::read(&path).unwrap_or_else(|e| {
                panic!("Failed to read {}: {e}", path.display());
            });
            println!("Using: {label}");
            ChosenImage::from_raw_bytes(&bytes, filename.to_string())
        } else {
            // Custom file picker
            match pick_image_native() {
                Some(chosen) => chosen,
                None => {
                    println!("No file picked, using default (Mona Lisa).");
                    let path = std::path::PathBuf::from("assets").join(DEFAULT_IMAGE);
                    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
                        panic!("Failed to read default image {}: {e}", path.display());
                    });
                    ChosenImage::from_raw_bytes(&bytes, DEFAULT_IMAGE.to_string())
                }
            }
        }
    };

    let max_iterations = prompt_u32_native("Max iterations", DEFAULT_MAX_ITERATIONS);
    let num_triangles = prompt_u32_native("Number of triangles", DEFAULT_NUM_TRIANGLES);
    run_app(chosen, max_iterations, num_triangles);
}

#[cfg(not(target_arch = "wasm32"))]
fn prompt_u32_native(label: &str, default: u32) -> u32 {
    use std::io::Write;
    print!("{label} [{default}]: ");
    std::io::stdout().flush().ok();
    let mut input = String::new();
    std::io::stdin().read_line(&mut input).ok();
    let trimmed = input.trim();
    if trimmed.is_empty() {
        default
    } else {
        trimmed.replace(['_', ',', '.'], "").parse::<u32>().unwrap_or_else(|_| {
            eprintln!("Invalid number, using default ({default})");
            default
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn pick_image_native() -> Option<ChosenImage> {
    let file = rfd::FileDialog::new()
        .set_title("Choose a target image")
        .add_filter("Images", &["png", "jpg", "jpeg", "bmp", "gif", "webp"])
        .pick_file()?;

    let bytes = std::fs::read(&file).unwrap_or_else(|e| {
        panic!("Failed to read {}: {e}", file.display());
    });
    let name = file
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    Some(ChosenImage::from_raw_bytes(&bytes, name))
}

// ---- WASM entry point ----
#[cfg(target_arch = "wasm32")]
fn main() {
    // On wasm we need async for the file picker.
    // We spawn the async picker; when it resolves we start the Bevy app.
    wasm_bindgen_futures::spawn_local(async {
        let chosen = pick_image_web().await;
        let max_iterations = prompt_u32_web("Max iterations:", DEFAULT_MAX_ITERATIONS);
        let num_triangles = prompt_u32_web("Number of triangles:", DEFAULT_NUM_TRIANGLES);
        run_app(chosen, max_iterations, num_triangles);
    });
}

#[cfg(target_arch = "wasm32")]
fn prompt_u32_web(message: &str, default: u32) -> u32 {
    let window = web_sys::window().expect("no global window");
    let default_str = default.to_string();
    let result = window
        .prompt_with_message_and_default(message, &default_str)
        .ok()
        .flatten()
        .unwrap_or_default();
    let trimmed = result.trim().replace(['_', ',', '.'], "");
    if trimmed.is_empty() {
        default
    } else {
        trimmed.parse::<u32>().unwrap_or(default)
    }
}

#[cfg(target_arch = "wasm32")]
async fn pick_image_web() -> ChosenImage {
    let window = web_sys::window().expect("no global window");

    // Build a numbered menu string
    let mut menu = String::from("Choose an image:\n");
    for (i, (label, _)) in BUILTIN_IMAGES.iter().enumerate() {
        menu.push_str(&format!("  {}) {label}\n", i + 1));
    }
    menu.push_str(&format!("  {}) Pick a custom file...", BUILTIN_IMAGES.len() + 1));

    let result = window
        .prompt_with_message_and_default(&menu, "1")
        .ok()
        .flatten()
        .unwrap_or_default();
    let choice: usize = result.trim().parse().unwrap_or(1);

    if choice >= 1 && choice <= BUILTIN_IMAGES.len() {
        let (_label, filename) = BUILTIN_IMAGES[choice - 1];
        let bytes: &[u8] = match filename {
            "mona_lisa.png" => include_bytes!("../assets/mona_lisa.png"),
            "pearl.png" => include_bytes!("../assets/pearl.png"),
            _ => include_bytes!("../assets/mona_lisa.png"),
        };
        ChosenImage::from_raw_bytes(bytes, filename.to_string())
    } else {
        // Custom file picker
        use rfd::AsyncFileDialog;
        let file = AsyncFileDialog::new()
            .set_title("Choose a target image")
            .add_filter("Images", &["png", "jpg", "jpeg", "bmp", "gif", "webp"])
            .pick_file()
            .await;

        match file {
            Some(handle) => {
                let name = handle.file_name();
                let bytes = handle.read().await;
                ChosenImage::from_raw_bytes(&bytes, name)
            }
            None => {
                // No file picked — fall back to Mona Lisa
                let bytes = include_bytes!("../assets/mona_lisa.png");
                ChosenImage::from_raw_bytes(bytes, DEFAULT_IMAGE.to_string())
            }
        }
    }
}

fn setup(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut buffers: ResMut<Assets<ShaderStorageBuffer>>,
    dims: Res<ImageDims>,
    chosen: Res<ChosenImage>,
    num_tris: Res<NumTriangles>,
) {
    let num_triangles = num_tris.0;
    // Build the target texture from the already-decoded & downscaled RGBA data
    let mut target_image = Image::new(
        Extent3d { width: chosen.width, height: chosen.height, depth_or_array_layers: 1 },
        TextureDimension::D2,
        chosen.rgba.clone(),
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
    );
    target_image.texture_descriptor.usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
    let target_handle = images.add(target_image);

    // Output texture: used as render target AND read by compute score shader
    let mut output_image =
        Image::new_target_texture(dims.total_w, dims.total_h, TextureFormat::Rgba8UnormSrgb, None);
    output_image.asset_usage = RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD;
    output_image.texture_descriptor.usage =
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST;
    let output_handle = images.add(output_image);

    // Initialize triangle data
    let mut rng = rand::thread_rng();
    let total_triangle_floats = (NUM_INSTANCES * num_triangles * FLOATS_PER_TRIANGLE) as usize;
    let mut triangle_data = vec![0.0f32; total_triangle_floats];

    for i in 0..NUM_INSTANCES {
        for t in 0..num_triangles {
            let off = ((i * num_triangles + t) * FLOATS_PER_TRIANGLE) as usize;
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

    // Display sprite — offset up by half the progress bar height so the bar fits below
    commands.spawn((
        Sprite {
            image: output_handle.clone(),
            custom_size: Some(Vec2::new(dims.total_w as f32, dims.total_h as f32)),
            ..default()
        },
        Transform::from_translation(Vec3::new(0.0, PROGRESS_BAR_HEIGHT / 2.0, 0.0)),
    ));
    commands.spawn(Camera2d);

    // Progress bar UI
    commands.spawn(Node {
        position_type: PositionType::Absolute,
        bottom: Val::Px(0.0),
        left: Val::Px(0.0),
        width: Val::Percent(100.0),
        height: Val::Px(PROGRESS_BAR_HEIGHT),
        ..default()
    }).with_children(|parent| {
        parent.spawn((
            Node {
                width: Val::Percent(0.0),
                height: Val::Percent(100.0),
                ..default()
            },
            BackgroundColor(Color::srgb(0.2, 0.7, 0.3)),
            ProgressBar,
        ));
    });

    commands.insert_resource(AnnealResources {
        output_image: output_handle,
        target_image: target_handle,
        triangle_handle,
        state_handle,
        scores_handle,
        prev_scores_handle,
    });
}

// ---- Progress Bar ----

#[derive(Component)]
struct ProgressBar;

fn update_progress_bar(
    iter_count: Res<IterationCount>,
    max_iters: Res<MaxIterations>,
    mut query: Query<&mut Node, With<ProgressBar>>,
) {
    let progress = (iter_count.0 as f64 / max_iters.0 as f64).min(1.0);
    for mut node in &mut query {
        node.width = Val::Percent(progress as f32 * 100.0);
    }
}

// ---- Stats ----

#[derive(Resource)]
struct AnnealStats {
    latest_scores: Vec<u32>,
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
            last_print: now,
            frame_count: 0,
            last_fps_tick: now,
            avg_fps: 0.0,
        }
    }
}

fn print_stats(
    mut stats: ResMut<AnnealStats>,
    dims: Res<ImageDims>,
    mut iters: ResMut<ItersPerFrame>,
    max_iters: Res<MaxIterations>,
    mut iter_count: ResMut<IterationCount>,
) {
    // Advance the CPU-side iteration counter
    iter_count.0 += iters.0 as u64;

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
            // Blend toward the target slowly to avoid large jumps
            let target_iters = iters.0 as f64 * ratio;
            let new_iters = (0.1 * target_iters + 0.9 * iters.0 as f64).round() as u32;
            iters.0 = new_iters.clamp(1, 10_000);
        }
    }

    // Check if we've reached the target iteration count
    if iter_count.0 >= max_iters.0 as u64 {
        if iters.0 != 0 {
            iter_count.0 = max_iters.0 as u64; // clamp
            info!("Reached {} iterations — stopping.", max_iters.0);
            iters.0 = 0;
        }
        return;
    }

    if stats.last_print.elapsed().as_secs_f32() < 2.0 {
        return;
    }
    if stats.latest_scores.is_empty() {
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

    let iters_per_sec = stats.avg_fps * iters.0 as f64;

    info!(
        "iter: {}/{} best: {:.8}  worst: {:.8}  avg: {:.8}  fps: {:.1}  iters/s: {:.0}  batch: {}",
        iter_count.0, max_iters.0, min_n, max_n, avg_n, stats.avg_fps, iters_per_sec, iters.0
    );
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
        app.init_resource::<IterationCount>();
        app.add_plugins(ExtractResourcePlugin::<AnnealResources>::default());
        app.add_plugins(ExtractResourcePlugin::<ImageDims>::default());
        app.add_plugins(ExtractResourcePlugin::<ItersPerFrame>::default());
        app.add_plugins(ExtractResourcePlugin::<MaxIterations>::default());
        app.add_plugins(ExtractResourcePlugin::<NumTriangles>::default());
        app.add_systems(Update, (print_stats, update_progress_bar));

        // Insert resources directly into the render world so they're available
        // for RenderStartup (before the first extraction has run).
        let dims = *app.world().resource::<ImageDims>();
        let max_iters = *app.world().resource::<MaxIterations>();
        let num_tris = *app.world().resource::<NumTriangles>();

        let render_app = app.sub_app_mut(RenderApp);
        render_app.insert_resource(dims);
        render_app.insert_resource(max_iters);
        render_app.insert_resource(num_tris);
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
    max_iters: Res<MaxIterations>,
    num_tris: Res<NumTriangles>,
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
    let defs = shader_defs(&dims, max_iters.0, num_tris.0);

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
    num_tris: Res<NumTriangles>,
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
            num_triangles: num_tris.0,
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
        let num_triangles = world.resource::<NumTriangles>().0;
        let iters_per_frame = world
            .get_resource::<ItersPerFrame>()
            .map_or(INITIAL_ITERS_PER_FRAME, |r| r.0);

        if iters_per_frame == 0 {
            return Ok(());
        }

        let wg_x = (dims.img_w + 7) / 8;
        let wg_y = (dims.img_h + 7) / 8;
        let total_vertices = NUM_INSTANCES * num_triangles * 3;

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
