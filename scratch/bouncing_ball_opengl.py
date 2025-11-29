#!/usr/bin/env python
"""
Warp + OpenGL demo - 64 worlds (8x8) with TILED RENDERING.

Each world uses LOCAL coordinates and gets its own viewport with clipping.
Physics runs in local space, body transforms position everything.
"""

import random
import numpy as np
import warp as wp
import warp.render
from pyglet.math import Mat4 as PyMat4, Vec3 as PyVec3

wp.init()

# Config
WIDTH = 1920
HEIGHT = 1080
NUM_WORLDS = 64
GRID_COLS = 8
GRID_ROWS = 8
TILE_WIDTH = WIDTH // GRID_COLS    # 240
TILE_HEIGHT = HEIGHT // GRID_ROWS  # 135
WALL_THICKNESS = 3.0
SCALE = 0.01  # 1 pixel = 0.01 world units

BALLS_PER_WORLD = 32
TOTAL_BALLS = NUM_WORLDS * BALLS_PER_WORLD

# Quantized ball radii (4 sizes to share sphere geometry)
BALL_RADII = [4.0, 6.0, 8.0, 10.0]

# Random scale factors for each world (0.4 to 0.9 of tile size)
WORLD_SCALE_MIN = 0.4
WORLD_SCALE_MAX = 0.9
world_scale_x = [random.uniform(WORLD_SCALE_MIN, WORLD_SCALE_MAX) for _ in range(NUM_WORLDS)]
world_scale_y = [random.uniform(WORLD_SCALE_MIN, WORLD_SCALE_MAX) for _ in range(NUM_WORLDS)]

# Per-world rotation speeds (radians/second)
ROTATION_SPEED_MIN = 0.3
ROTATION_SPEED_MAX = 1.5
world_rot_speed = [random.uniform(ROTATION_SPEED_MIN, ROTATION_SPEED_MAX) * random.choice([-1, 1])
                   for _ in range(NUM_WORLDS)]


# Ball-ball collision parameters
COLLISION_SPRING = 800.0   # Spring constant for repulsion
COLLISION_DAMPING = 0.2    # Velocity damping on collision
MAX_BALL_RADIUS = max(BALL_RADII)
HASH_GRID_RADIUS = MAX_BALL_RADIUS * 2.5  # Query radius (sum of max radii + margin)

# =============================================================================
# Warp Kernels for GPU Physics (LOCAL COORDINATES + ROTATION)
# =============================================================================

@wp.kernel
def pack_positions_2d_to_3d(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    out_pos: wp.array(dtype=wp.vec3),
    world_separation: float,
):
    """Pack 2D positions into vec3 for HashGrid. Z separates worlds."""
    tid = wp.tid()
    out_pos[tid] = wp.vec3(pos_x[tid], pos_y[tid], float(world_id[tid]) * world_separation)


@wp.kernel
def ball_ball_collision(
    grid: wp.uint64,
    positions: wp.array(dtype=wp.vec3),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    spring_k: float,
    damping: float,
    query_radius: float,
    dt: float,
):
    """Apply spring repulsion between overlapping balls."""
    tid = wp.tid()

    pos = positions[tid]
    r1 = radius[tid]
    wid1 = world_id[tid]
    vx1 = vel_x[tid]
    vy1 = vel_y[tid]

    # Accumulate velocity change
    dvx = float(0.0)
    dvy = float(0.0)

    # Query neighbors in hash grid
    query = wp.hash_grid_query(grid, pos, query_radius)
    index = int(0)

    while wp.hash_grid_query_next(query, index):
        if index != tid:
            wid2 = world_id[index]
            # Only interact within same world
            if wid1 == wid2:
                other_pos = positions[index]
                r2 = radius[index]

                # 2D distance (ignore Z which is world separation)
                dx = pos[0] - other_pos[0]
                dy = pos[1] - other_pos[1]
                dist_sq = dx * dx + dy * dy
                min_dist = r1 + r2

                if dist_sq < min_dist * min_dist and dist_sq > 0.0:
                    dist = wp.sqrt(dist_sq)
                    # Overlap amount
                    overlap = min_dist - dist

                    # Normalized direction (from other to self)
                    nx = dx / dist
                    ny = dy / dist

                    # Spring repulsion force
                    force = spring_k * overlap

                    # Relative velocity along collision normal
                    vx2 = vel_x[index]
                    vy2 = vel_y[index]
                    rel_vn = (vx1 - vx2) * nx + (vy1 - vy2) * ny

                    # Add damping if approaching
                    if rel_vn < 0.0:
                        force = force - damping * rel_vn * spring_k * 0.1

                    # Apply impulse (divide by 2 since both balls process this)
                    dvx = dvx + nx * force * dt * 0.5
                    dvy = dvy + ny * force * dt * 0.5

    vel_x[tid] = vx1 + dvx
    vel_y[tid] = vy1 + dvy


@wp.kernel
def physics_step_rotating(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    dt: float,
):
    """Physics with rotating boxes in LOCAL coordinates."""
    tid = wp.tid()

    vx = vel_x[tid]
    vy = vel_y[tid]
    r = radius[tid]
    wid = world_id[tid]

    px = pos_x[tid] + vx * dt
    py = pos_y[tid] + vy * dt

    hw = world_half_w[wid]
    hh = world_half_h[wid]
    cos_a = world_cos[wid]
    sin_a = world_sin[wid]

    # Transform to box-aligned space
    local_x = px * cos_a + py * sin_a
    local_y = -px * sin_a + py * cos_a
    local_vx = vx * cos_a + vy * sin_a
    local_vy = -vx * sin_a + vy * cos_a

    # Collision in axis-aligned space
    if local_x - r < -hw:
        local_x = -hw + r
        local_vx = -local_vx
    elif local_x + r > hw:
        local_x = hw - r
        local_vx = -local_vx

    if local_y - r < -hh:
        local_y = -hh + r
        local_vy = -local_vy
    elif local_y + r > hh:
        local_y = hh - r
        local_vy = -local_vy

    # Transform back
    px = local_x * cos_a - local_y * sin_a
    py = local_x * sin_a + local_y * cos_a
    vx = local_vx * cos_a - local_vy * sin_a
    vy = local_vx * sin_a + local_vy * cos_a

    pos_x[tid] = px
    pos_y[tid] = py
    vel_x[tid] = vx
    vel_y[tid] = vy


@wp.kernel
def update_rotation(
    world_angle: wp.array(dtype=float),
    world_rot_speed: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    dt: float,
):
    """Update per-world rotation angles."""
    wid = wp.tid()
    angle = world_angle[wid] + world_rot_speed[wid] * dt
    world_angle[wid] = angle
    world_cos[wid] = wp.cos(angle)
    world_sin[wid] = wp.sin(angle)


@wp.kernel
def compute_wall_transforms_local(
    world_angle: wp.array(dtype=float),
    wall_local_x: wp.array(dtype=float),
    wall_local_y: wp.array(dtype=float),
    scale: float,
    out_transforms: wp.array(dtype=wp.transform),
):
    """Compute wall transforms in LOCAL space. Writes to start of transforms array."""
    wall_id = wp.tid()
    wid = wall_id // 4

    angle = world_angle[wid]
    local_x = wall_local_x[wall_id]
    local_y = wall_local_y[wall_id]

    cos_a = wp.cos(angle)
    sin_a = wp.sin(angle)
    rotated_x = local_x * cos_a - local_y * sin_a
    rotated_y = local_x * sin_a + local_y * cos_a

    render_x = rotated_x * scale
    render_z = rotated_y * scale

    qw = wp.cos(-angle / 2.0)
    qy = wp.sin(-angle / 2.0)

    # Write at wall_id (walls are first in the array)
    out_transforms[wall_id] = wp.transform(
        wp.vec3(render_x, 0.0, render_z),
        wp.quat(0.0, qy, 0.0, qw)
    )


@wp.kernel
def compute_ball_transforms_local(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    scale: float,
    num_walls: int,
    out_transforms: wp.array(dtype=wp.transform),
):
    """Compute ball transforms in LOCAL space. Writes after walls in transforms array."""
    tid = wp.tid()
    render_x = pos_x[tid] * scale
    render_z = pos_y[tid] * scale

    # Write at num_walls + tid (balls come after walls)
    out_transforms[num_walls + tid] = wp.transform(
        wp.vec3(render_x, 0.0, render_z),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


# =============================================================================
# Create Renderer
# =============================================================================

renderer = warp.render.OpenGLRenderer(
    title="64 Worlds (8x8) - Tiled Rendering - 2048 balls",
    screen_width=WIDTH,
    screen_height=HEIGHT,
    vsync=False,
    draw_grid=False,
    draw_axis=False,
    show_info=True,
    background_color=(0.1, 0.1, 0.15),
)

print(f"{NUM_WORLDS} worlds ({GRID_COLS}x{GRID_ROWS}), {BALLS_PER_WORLD} balls each = {TOTAL_BALLS} total balls")
print("Using TILED RENDERING with per-tile viewports")


# =============================================================================
# Create Walls in LOCAL coordinates
# =============================================================================

wall_color = (0.4, 0.4, 0.5)
NUM_WALLS = NUM_WORLDS * 4

# Per-world physics data
np_world_half_w = np.zeros(NUM_WORLDS, dtype=np.float32)
np_world_half_h = np.zeros(NUM_WORLDS, dtype=np.float32)
np_world_angle = np.zeros(NUM_WORLDS, dtype=np.float32)
np_world_rot_speed = np.array(world_rot_speed, dtype=np.float32)

# Per-wall local offsets
np_wall_local_x = np.zeros(NUM_WALLS, dtype=np.float32)
np_wall_local_y = np.zeros(NUM_WALLS, dtype=np.float32)
wall_extents = []

# Track instance IDs for tiled rendering
wall_instance_ids = []  # Will store instance IDs after creation

for wid in range(NUM_WORLDS):
    box_w = TILE_WIDTH * world_scale_x[wid]
    box_h = TILE_HEIGHT * world_scale_y[wid]

    inner_half_w = (box_w - 2 * WALL_THICKNESS) / 2
    inner_half_h = (box_h - 2 * WALL_THICKNESS) / 2
    np_world_half_w[wid] = inner_half_w
    np_world_half_h[wid] = inner_half_h

    outer_half_w = box_w / 2
    outer_half_h = box_h / 2

    wall_specs = [
        (0.0, -outer_half_h + WALL_THICKNESS/2, box_w, WALL_THICKNESS),
        (0.0, outer_half_h - WALL_THICKNESS/2, box_w, WALL_THICKNESS),
        (-outer_half_w + WALL_THICKNESS/2, 0.0, WALL_THICKNESS, box_h),
        (outer_half_w - WALL_THICKNESS/2, 0.0, WALL_THICKNESS, box_h),
    ]

    for i, (lx, ly, w, h) in enumerate(wall_specs):
        wall_idx = wid * 4 + i
        np_wall_local_x[wall_idx] = lx
        np_wall_local_y[wall_idx] = ly
        wall_extents.append((w * SCALE / 2, 0.1, h * SCALE / 2))

# Register wall bodies and create shapes
for i in range(NUM_WALLS):
    renderer.register_body(f"wall_body_{i}")

renderer.begin_frame(0.0)
for i in range(NUM_WALLS):
    renderer.render_box(
        name=f"wall_{i}",
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        extents=wall_extents[i],
        color=wall_color,
        parent_body=f"wall_body_{i}",
    )
renderer.end_frame()

# Get wall instance IDs
for i in range(NUM_WALLS):
    instance_id = renderer._instances[f"wall_{i}"][0]
    wall_instance_ids.append(instance_id)


# =============================================================================
# Create Balls in LOCAL coordinates with body transforms
# =============================================================================

np_pos_x = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_pos_y = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_vel_x = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_vel_y = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_radius = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_world_id = np.zeros(TOTAL_BALLS, dtype=np.int32)
ball_colors = []
ball_instance_ids = []

for wid in range(NUM_WORLDS):
    hw = np_world_half_w[wid]
    hh = np_world_half_h[wid]

    for i in range(BALLS_PER_WORLD):
        idx = wid * BALLS_PER_WORLD + i
        r = random.choice(BALL_RADII)  # Quantized radius for geometry sharing
        np_pos_x[idx] = random.uniform(-hw + r, hw - r)
        np_pos_y[idx] = random.uniform(-hh + r, hh - r)
        np_vel_x[idx] = random.uniform(-200, 200)
        np_vel_y[idx] = random.uniform(-200, 200)
        np_radius[idx] = r
        np_world_id[idx] = wid
        ball_colors.append((random.uniform(0.3, 1.0), random.uniform(0.3, 1.0), random.uniform(0.3, 1.0)))

# Register ball bodies and create spheres
for i in range(TOTAL_BALLS):
    renderer.register_body(f"ball_body_{i}")

renderer.begin_frame(0.0)
for i in range(TOTAL_BALLS):
    renderer.render_sphere(
        name=f"ball_{i}",
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        radius=np_radius[i] * SCALE,
        color=ball_colors[i],
        parent_body=f"ball_body_{i}",
    )
renderer.end_frame()

# Get ball instance IDs
for i in range(TOTAL_BALLS):
    instance_id = renderer._instances[f"ball_{i}"][0]
    ball_instance_ids.append(instance_id)


# =============================================================================
# Setup Tiled Rendering
# =============================================================================

# Build per-tile instance lists
tile_instances = []
for wid in range(NUM_WORLDS):
    instances = []
    # Add 4 walls for this world
    for w in range(4):
        instances.append(wall_instance_ids[wid * 4 + w])
    # Add balls for this world
    for b in range(BALLS_PER_WORLD):
        instances.append(ball_instance_ids[wid * BALLS_PER_WORLD + b])
    tile_instances.append(instances)

# Compute view matrix (looking down at local origin)
# Camera at (0, height, 0) looking down -Y
cam_height = 5.0
view_matrix = np.array(PyMat4.look_at(
    position=PyVec3(0.0, cam_height, 0.001),  # Slight Z offset to avoid degenerate
    target=PyVec3(0.0, 0.0, 0.0),
    up=PyVec3(0.0, 0.0, 1.0)  # +Z is "down" on screen (maps to +Y in 2D)
)).flatten()

# Orthographic projection to see the tile area
# The local world spans roughly +/- TILE_WIDTH/2 * SCALE in X and +/- TILE_HEIGHT/2 * SCALE in Z
half_w = (TILE_WIDTH / 2) * SCALE * 1.1  # Slight margin
half_h = (TILE_HEIGHT / 2) * SCALE * 1.1
proj_matrix = np.array(PyMat4.orthogonal_projection(
    left=-half_w, right=half_w,
    bottom=-half_h, top=half_h,
    z_near=0.1, z_far=100.0
)).flatten()

# All tiles use the same view and projection
view_matrices = [view_matrix] * NUM_WORLDS
projection_matrices = [proj_matrix] * NUM_WORLDS

# Setup tiled rendering
renderer.setup_tiled_rendering(
    instances=tile_instances,
    tile_width=TILE_WIDTH,
    tile_height=TILE_HEIGHT,
    tile_ncols=GRID_COLS,
    tile_nrows=GRID_ROWS,
    view_matrices=view_matrices,
    projection_matrices=projection_matrices,
)

print(f"Tiled rendering: {GRID_COLS}x{GRID_ROWS} tiles, {TILE_WIDTH}x{TILE_HEIGHT} each")


# =============================================================================
# Tile Border Rendering
# =============================================================================

import pyglet
from pyglet import shapes

# Create a batch for efficient rendering
border_batch = pyglet.graphics.Batch()
border_lines = []

# Create border lines
border_color = (80, 80, 100)  # Dark gray-blue
line_thickness = 2

# Vertical lines
for col in range(GRID_COLS + 1):
    x = col * TILE_WIDTH
    line = shapes.Line(x, 0, x, HEIGHT, thickness=line_thickness, color=border_color, batch=border_batch)
    border_lines.append(line)

# Horizontal lines
for row in range(GRID_ROWS + 1):
    y = row * TILE_HEIGHT
    line = shapes.Line(0, y, WIDTH, y, thickness=line_thickness, color=border_color, batch=border_batch)
    border_lines.append(line)

def draw_tile_borders():
    """Draw borders around each tile viewport."""
    import pyglet.gl as gl
    # Reset viewport to full screen for 2D overlay
    gl.glViewport(0, 0, WIDTH, HEIGHT)
    border_batch.draw()

# Register the callback
renderer.render_2d_callbacks.append(draw_tile_borders)


# =============================================================================
# Create GPU arrays
# =============================================================================

gpu_world_half_w = wp.array(np_world_half_w, dtype=float, device="cuda")
gpu_world_half_h = wp.array(np_world_half_h, dtype=float, device="cuda")
gpu_world_angle = wp.array(np_world_angle, dtype=float, device="cuda")
gpu_world_rot_speed = wp.array(np_world_rot_speed, dtype=float, device="cuda")
gpu_world_cos = wp.ones(NUM_WORLDS, dtype=float, device="cuda")
gpu_world_sin = wp.zeros(NUM_WORLDS, dtype=float, device="cuda")

gpu_wall_local_x = wp.array(np_wall_local_x, dtype=float, device="cuda")
gpu_wall_local_y = wp.array(np_wall_local_y, dtype=float, device="cuda")

ball_pos_x = wp.array(np_pos_x, dtype=float, device="cuda")
ball_pos_y = wp.array(np_pos_y, dtype=float, device="cuda")
ball_vel_x = wp.array(np_vel_x, dtype=float, device="cuda")
ball_vel_y = wp.array(np_vel_y, dtype=float, device="cuda")
ball_radius = wp.array(np_radius, dtype=float, device="cuda")
ball_world_id = wp.array(np_world_id, dtype=int, device="cuda")

# Combined transforms array: walls first, then balls (in registration order)
TOTAL_BODIES = NUM_WALLS + TOTAL_BALLS
all_transforms = wp.zeros(TOTAL_BODIES, dtype=wp.transform, device="cuda")

# HashGrid for ball-ball collision detection
# World separation in Z ensures balls from different worlds don't collide
WORLD_SEPARATION = 1000.0  # Large Z gap between worlds
hash_grid = wp.HashGrid(dim_x=128, dim_y=128, dim_z=NUM_WORLDS, device="cuda")
ball_positions_3d = wp.zeros(TOTAL_BALLS, dtype=wp.vec3, device="cuda")


# =============================================================================
# Main Loop
# =============================================================================

import time

last_time = time.perf_counter()
t = 0.0
frame_count = 0
fps_timer = time.perf_counter()

while renderer.is_running():
    now = time.perf_counter()
    dt = now - last_time
    last_time = now

    # Update rotations
    wp.launch(update_rotation, dim=NUM_WORLDS,
              inputs=[gpu_world_angle, gpu_world_rot_speed, gpu_world_cos, gpu_world_sin, dt],
              device="cuda")

    # Physics - wall collisions
    wp.launch(physics_step_rotating, dim=TOTAL_BALLS,
              inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, ball_radius, ball_world_id,
                      gpu_world_half_w, gpu_world_half_h, gpu_world_cos, gpu_world_sin, dt],
              device="cuda")

    # Ball-ball collisions using HashGrid
    # Pack 2D positions into vec3 (Z = world_id * separation to isolate worlds)
    wp.launch(pack_positions_2d_to_3d, dim=TOTAL_BALLS,
              inputs=[ball_pos_x, ball_pos_y, ball_world_id, ball_positions_3d, WORLD_SEPARATION],
              device="cuda")

    # Build hash grid from current positions
    hash_grid.build(ball_positions_3d, HASH_GRID_RADIUS)

    # Apply spring repulsion between overlapping balls
    wp.launch(ball_ball_collision, dim=TOTAL_BALLS,
              inputs=[hash_grid.id, ball_positions_3d, ball_vel_x, ball_vel_y,
                      ball_radius, ball_world_id, COLLISION_SPRING, COLLISION_DAMPING,
                      HASH_GRID_RADIUS, dt],
              device="cuda")

    # Compute transforms in LOCAL space (walls first, then balls)
    wp.launch(compute_wall_transforms_local, dim=NUM_WALLS,
              inputs=[gpu_world_angle, gpu_wall_local_x, gpu_wall_local_y, SCALE, all_transforms],
              device="cuda")

    wp.launch(compute_ball_transforms_local, dim=TOTAL_BALLS,
              inputs=[ball_pos_x, ball_pos_y, SCALE, NUM_WALLS, all_transforms],
              device="cuda")

    # Update all body transforms in one call
    renderer.update_body_transforms(all_transforms)

    renderer.begin_frame(t)
    renderer.end_frame()
    t += 1.0 / 60.0

    frame_count += 1
    if now - fps_timer >= 1.0:
        print(f"FPS: {frame_count}")
        frame_count = 0
        fps_timer = now
