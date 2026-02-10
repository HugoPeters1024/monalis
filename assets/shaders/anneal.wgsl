// Simulated annealing shader for triangle-based image approximation
// Runs 12 independent instances in parallel

// Constants
const NUM_TRIANGLES: u32 = 100u;
const FLOATS_PER_TRIANGLE: u32 = 10u; // 3 vertices (x,y) + color (r,g,b,a) = 6 + 4 = 10
const IMG_W: u32 = 200u;
const IMG_H: u32 = 298u;
const MAX_ITERATIONS: u32 = 100000u;
const NUM_INSTANCES: u32 = 12u;
const WORKGROUP_SIZE: u32 = 8u;

// Triangle layout in buffer: [v0x, v0y, v1x, v1y, v2x, v2y, r, g, b, a]
// All values normalized to [0,1]

// Per-instance state: [rng_state, iteration, current_score, best_score, temperature, mutated_tri_idx, backup(10 floats)]
const STATE_SIZE: u32 = 16u;

struct Params {
    img_w: u32,
    img_h: u32,
    num_triangles: u32,
    num_instances: u32,
    grid_cols: u32,
    grid_rows: u32,
    total_w: u32,
    total_h: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
// Triangle data: NUM_INSTANCES * NUM_TRIANGLES * FLOATS_PER_TRIANGLE floats
@group(0) @binding(1) var<storage, read_write> triangles: array<f32>;
// Per-instance state
@group(0) @binding(2) var<storage, read_write> state: array<f32>;
// Target image (the Mona Lisa)
@group(0) @binding(3) var target_tex: texture_2d<f32>;
// Output texture (the full grid)
@group(0) @binding(4) var output_tex: texture_storage_2d<rgba8unorm, write>;
// Score accumulation buffer (one u32 per instance for atomic add)
@group(0) @binding(5) var<storage, read_write> scores: array<atomic<u32>>;
// Previous scores buffer
@group(0) @binding(6) var<storage, read_write> prev_scores: array<u32>;

// ---- RNG (PCG) ----
fn pcg_hash(input: u32) -> u32 {
    var state = input * 747796405u + 2891336453u;
    var word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_f32(rng: ptr<function, u32>) -> f32 {
    *rng = pcg_hash(*rng);
    return f32(*rng) / 4294967295.0;
}

fn rand_u32(rng: ptr<function, u32>) -> u32 {
    *rng = pcg_hash(*rng);
    return *rng;
}

// ---- Triangle helpers ----
fn get_triangle_offset(instance: u32, tri_idx: u32) -> u32 {
    return (instance * NUM_TRIANGLES + tri_idx) * FLOATS_PER_TRIANGLE;
}

fn get_state_offset(instance: u32) -> u32 {
    return instance * STATE_SIZE;
}

// Sign of cross product for point-in-triangle test
fn edge_sign(p: vec2<f32>, v0: vec2<f32>, v1: vec2<f32>) -> f32 {
    return (p.x - v1.x) * (v0.y - v1.y) - (v0.x - v1.x) * (p.y - v1.y);
}

fn point_in_triangle(p: vec2<f32>, v0: vec2<f32>, v1: vec2<f32>, v2: vec2<f32>) -> bool {
    let d1 = edge_sign(p, v0, v1);
    let d2 = edge_sign(p, v1, v2);
    let d3 = edge_sign(p, v2, v0);
    let has_neg = (d1 < 0.0) || (d2 < 0.0) || (d3 < 0.0);
    let has_pos = (d1 > 0.0) || (d2 > 0.0) || (d3 > 0.0);
    return !(has_neg && has_pos);
}

// Render a single pixel for a given instance
fn render_pixel(instance: u32, px: u32, py: u32) -> vec4<f32> {
    let uv = vec2<f32>(f32(px) / f32(IMG_W), f32(py) / f32(IMG_H));
    var color = vec4<f32>(0.0, 0.0, 0.0, 1.0);

    for (var t = 0u; t < NUM_TRIANGLES; t++) {
        let off = get_triangle_offset(instance, t);
        let v0 = vec2<f32>(triangles[off + 0u], triangles[off + 1u]);
        let v1 = vec2<f32>(triangles[off + 2u], triangles[off + 3u]);
        let v2 = vec2<f32>(triangles[off + 4u], triangles[off + 5u]);
        let tri_color = vec4<f32>(
            triangles[off + 6u],
            triangles[off + 7u],
            triangles[off + 8u],
            triangles[off + 9u]
        );

        if point_in_triangle(uv, v0, v1, v2) {
            // Alpha blending (over operator)
            let a = tri_color.a;
            color = vec4<f32>(
                color.r * (1.0 - a) + tri_color.r * a,
                color.g * (1.0 - a) + tri_color.g * a,
                color.b * (1.0 - a) + tri_color.b * a,
                1.0
            );
        }
    }

    return color;
}

// ---- PASS 1: Mutate one random triangle per instance ----
@compute @workgroup_size(1)
fn mutate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let instance = gid.x;
    if instance >= NUM_INSTANCES {
        return;
    }

    let s_off = get_state_offset(instance);
    var rng = bitcast<u32>(state[s_off + 0u]);
    let iteration = bitcast<u32>(state[s_off + 1u]);

    if iteration >= MAX_ITERATIONS {
        return;
    }

    // Pick a random triangle
    let tri_idx = rand_u32(&rng) % NUM_TRIANGLES;
    let t_off = get_triangle_offset(instance, tri_idx);

    // Save backup in state[s_off + 6..16]
    for (var i = 0u; i < FLOATS_PER_TRIANGLE; i++) {
        state[s_off + 6u + i] = triangles[t_off + i];
    }

    // Store which triangle we mutated
    state[s_off + 5u] = bitcast<f32>(tri_idx);

    // Temperature: exponential decay
    let t_frac = f32(iteration) / f32(MAX_ITERATIONS);
    let temperature = 1.0 - t_frac; // linear decay from 1.0 to 0.0
    state[s_off + 4u] = temperature;

    // Mutation strength proportional to temperature
    let mutation_strength = 0.1 * temperature + 0.005;

    // Mutate the triangle: pick a random property to change
    let mutation_type = rand_u32(&rng) % 3u;

    if mutation_type == 0u {
        // Mutate a vertex position
        let vertex = rand_u32(&rng) % 3u;
        let v_off = t_off + vertex * 2u;
        triangles[v_off + 0u] = clamp(triangles[v_off + 0u] + (rand_f32(&rng) - 0.5) * mutation_strength * 2.0, 0.0, 1.0);
        triangles[v_off + 1u] = clamp(triangles[v_off + 1u] + (rand_f32(&rng) - 0.5) * mutation_strength * 2.0, 0.0, 1.0);
    } else if mutation_type == 1u {
        // Mutate color
        let channel = rand_u32(&rng) % 3u;
        triangles[t_off + 6u + channel] = clamp(triangles[t_off + 6u + channel] + (rand_f32(&rng) - 0.5) * mutation_strength * 2.0, 0.0, 1.0);
    } else {
        // Mutate alpha
        triangles[t_off + 9u] = clamp(triangles[t_off + 9u] + (rand_f32(&rng) - 0.5) * mutation_strength, 0.02, 0.8);
    }

    // Save RNG state back
    state[s_off + 0u] = bitcast<f32>(rng);

    // Reset score accumulator for this instance
    atomicStore(&scores[instance], 0u);
}

// ---- PASS 2: Render all pixels and compute score ----
@compute @workgroup_size(8, 8)
fn render_and_score(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = gid.x;
    let py = gid.y;

    if px >= IMG_W || py >= IMG_H {
        return;
    }

    // Process all instances
    for (var instance = 0u; instance < NUM_INSTANCES; instance++) {
        let s_off = get_state_offset(instance);
        let iteration = bitcast<u32>(state[s_off + 1u]);
        if iteration >= MAX_ITERATIONS {
            // Still render the final result
            let color = render_pixel(instance, px, py);
            let grid_col = instance % params.grid_cols;
            let grid_row = instance / params.grid_cols;
            let out_x = grid_col * IMG_W + px;
            let out_y = grid_row * IMG_H + py;
            textureStore(output_tex, vec2<i32>(i32(out_x), i32(out_y)), color);
            continue;
        }

        let color = render_pixel(instance, px, py);

        // Write to output texture at the correct grid position
        let grid_col = instance % params.grid_cols;
        let grid_row = instance / params.grid_cols;
        let out_x = grid_col * IMG_W + px;
        let out_y = grid_row * IMG_H + py;
        textureStore(output_tex, vec2<i32>(i32(out_x), i32(out_y)), color);

        // Compare with target
        let target_color = textureLoad(target_tex, vec2<i32>(i32(px), i32(py)), 0);
        let dr = color.r - target_color.r;
        let dg = color.g - target_color.g;
        let db = color.b - target_color.b;
        let pixel_error = dr * dr + dg * dg + db * db;

        // Accumulate score (multiply by 1000 and convert to u32 for atomic add)
        let error_int = u32(pixel_error * 1000.0);
        atomicAdd(&scores[instance], error_int);
    }
}

// ---- PASS 3: Accept/reject and advance iteration ----
@compute @workgroup_size(1)
fn decide(@builtin(global_invocation_id) gid: vec3<u32>) {
    let instance = gid.x;
    if instance >= NUM_INSTANCES {
        return;
    }

    let s_off = get_state_offset(instance);
    var rng = bitcast<u32>(state[s_off + 0u]);
    let iteration = bitcast<u32>(state[s_off + 1u]);

    if iteration >= MAX_ITERATIONS {
        return;
    }

    let new_score = atomicLoad(&scores[instance]);
    let old_score = prev_scores[instance];
    let temperature = state[s_off + 4u];
    let tri_idx = bitcast<u32>(state[s_off + 5u]);

    var accept = false;

    if new_score <= old_score {
        // Always accept improvements
        accept = true;
    } else {
        // Accept worse solutions with probability based on temperature
        let delta = f32(new_score) - f32(old_score);
        // Scale delta for reasonable acceptance probabilities
        let prob = exp(-delta / (temperature * 5000.0 + 1.0));
        let r = rand_f32(&rng);
        if r < prob {
            accept = true;
        }
    }

    if accept {
        // Keep the mutation, update prev_scores
        prev_scores[instance] = new_score;
        state[s_off + 2u] = bitcast<f32>(new_score); // current score
        // Update best score
        let best_score = bitcast<u32>(state[s_off + 3u]);
        if new_score < best_score {
            state[s_off + 3u] = bitcast<f32>(new_score);
        }
    } else {
        // Revert the mutation
        let t_off = get_triangle_offset(instance, tri_idx);
        for (var i = 0u; i < FLOATS_PER_TRIANGLE; i++) {
            triangles[t_off + i] = state[s_off + 6u + i];
        }
    }

    // Advance iteration
    state[s_off + 1u] = bitcast<f32>(iteration + 1u);
    state[s_off + 0u] = bitcast<f32>(rng);
}
