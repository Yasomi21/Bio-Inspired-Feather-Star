import argparse
import math

import taichi as ti


def parse_args():
    parser = argparse.ArgumentParser(
        description="3D Eulerian Navier-Stokes demo with a swinging underwater robot arm."
    )
    parser.add_argument("--n", type=int, default=48, help="Grid resolution per axis.")
    parser.add_argument("--arch", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument(
        "--headless-test",
        action="store_true",
        help="Run a few simulation steps without opening the GGUI window.",
    )
    return parser.parse_args()


ARGS = parse_args()

if ARGS.arch == "cpu":
    ti.init(arch=ti.cpu, default_fp=ti.f32)
else:
    try:
        ti.init(arch=ti.gpu, default_fp=ti.f32)
    except Exception:
        if ARGS.arch == "gpu":
            raise
        print("GPU backend unavailable, falling back to CPU.")
        ti.init(arch=ti.cpu, default_fp=ti.f32)


# ----------------------------- Simulation knobs -----------------------------

N = ARGS.n
DOMAIN_MIN = -1.0
DOMAIN_MAX = 1.0
DOMAIN_SIZE = DOMAIN_MAX - DOMAIN_MIN
DX = DOMAIN_SIZE / N
DT = 0.012
VISCOSITY = 7.5e-4
DAMPING = 0.998

DIFFUSE_ITERS = 10
PRESSURE_ITERS = 36
SUBSTEPS_PER_FRAME = 2

SPHERE_RADIUS = 0.18
ARM_RADIUS = 0.045
ARM_LENGTH = 0.78
STAMP_BAND = 2.25 * DX

SWING_AMPLITUDE = math.radians(55.0)
SWING_FREQUENCY = 0.45
SWING_OMEGA = 2.0 * math.pi * SWING_FREQUENCY

# The arm starts on +x and swings around this fixed 3D axis.
SWING_AXIS_X = 0.0
SWING_AXIS_Y = 0.0
SWING_AXIS_Z = 1.0


# ------------------------------- Render knobs --------------------------------

ARROW_STRIDE = max(2, N // 12)
ARROW_SAMPLES = (N + ARROW_STRIDE - 1) // ARROW_STRIDE
ARROW_COUNT = ARROW_SAMPLES**3
ARROW_VERT_COUNT = ARROW_COUNT * 2
ARROW_SCALE = 0.075
ARROW_MAX_LEN = 0.115

ROD_SIDES = 18
ROD_SEGMENTS = 18
ROD_VERT_COUNT = ROD_SIDES * ROD_SEGMENTS
ROD_INDEX_COUNT = (ROD_SEGMENTS - 1) * ROD_SIDES * 6

BOX_VERT_COUNT = 8
BOX_INDEX_COUNT = 24


# --------------------------------- Fields ------------------------------------

velocity = ti.Vector.field(3, dtype=ti.f32, shape=(N, N, N))
velocity_next = ti.Vector.field(3, dtype=ti.f32, shape=(N, N, N))
velocity_source = ti.Vector.field(3, dtype=ti.f32, shape=(N, N, N))

pressure = ti.field(dtype=ti.f32, shape=(N, N, N))
pressure_next = ti.field(dtype=ti.f32, shape=(N, N, N))
divergence = ti.field(dtype=ti.f32, shape=(N, N, N))

arrow_vertices = ti.Vector.field(3, dtype=ti.f32, shape=ARROW_VERT_COUNT)
arrow_colors = ti.Vector.field(3, dtype=ti.f32, shape=ARROW_VERT_COUNT)
arrow_indices = ti.field(dtype=ti.i32, shape=ARROW_VERT_COUNT)

rod_vertices = ti.Vector.field(3, dtype=ti.f32, shape=ROD_VERT_COUNT)
rod_indices = ti.field(dtype=ti.i32, shape=ROD_INDEX_COUNT)

sphere_center = ti.Vector.field(3, dtype=ti.f32, shape=1)
box_vertices = ti.Vector.field(3, dtype=ti.f32, shape=BOX_VERT_COUNT)
box_indices = ti.field(dtype=ti.i32, shape=BOX_INDEX_COUNT)


# ------------------------------- Small helpers -------------------------------


@ti.func
def clampf(x, lo, hi):
    return ti.min(ti.max(x, lo), hi)


@ti.func
def clampi(x, lo, hi):
    return ti.min(ti.max(x, lo), hi)


@ti.func
def smooth_stamp_weight(sdf):
    # 1 inside the solid, then C1 falloff through a thin layer outside it.
    w = 0.0
    if sdf <= 0.0:
        w = 1.0
    elif sdf < STAMP_BAND:
        x = sdf / STAMP_BAND
        w = 1.0 - x * x * (3.0 - 2.0 * x)
    return w


@ti.func
def safe_normalize(v):
    out = ti.Vector([0.0, 0.0, 0.0])
    n = v.norm()
    if n > 1.0e-6:
        out = v / n
    return out


@ti.func
def cell_center(i, j, k):
    return ti.Vector(
        [
            DOMAIN_MIN + (ti.cast(i, ti.f32) + 0.5) * DX,
            DOMAIN_MIN + (ti.cast(j, ti.f32) + 0.5) * DX,
            DOMAIN_MIN + (ti.cast(k, ti.f32) + 0.5) * DX,
        ]
    )


@ti.func
def rodrigues_rotation(axis, angle):
    c = ti.cos(angle)
    s = ti.sin(angle)
    one_c = 1.0 - c
    x, y, z = axis[0], axis[1], axis[2]

    return ti.Matrix(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ]
    )


@ti.func
def arm_state(t):
    axis = safe_normalize(ti.Vector([SWING_AXIS_X, SWING_AXIS_Y, SWING_AXIS_Z]))
    angle = SWING_AMPLITUDE * ti.sin(SWING_OMEGA * t)
    angle_dot = SWING_AMPLITUDE * SWING_OMEGA * ti.cos(SWING_OMEGA * t)
    rot = rodrigues_rotation(axis, angle)
    direction = rot @ ti.Vector([1.0, 0.0, 0.0])
    omega = axis * angle_dot
    return direction, omega, rot


@ti.func
def sample_velocity(pos):
    gx = clampf((pos[0] - DOMAIN_MIN) / DX - 0.5, 0.0, ti.cast(N - 1, ti.f32))
    gy = clampf((pos[1] - DOMAIN_MIN) / DX - 0.5, 0.0, ti.cast(N - 1, ti.f32))
    gz = clampf((pos[2] - DOMAIN_MIN) / DX - 0.5, 0.0, ti.cast(N - 1, ti.f32))

    i0 = clampi(ti.cast(ti.floor(gx), ti.i32), 0, N - 1)
    j0 = clampi(ti.cast(ti.floor(gy), ti.i32), 0, N - 1)
    k0 = clampi(ti.cast(ti.floor(gz), ti.i32), 0, N - 1)
    i1 = clampi(i0 + 1, 0, N - 1)
    j1 = clampi(j0 + 1, 0, N - 1)
    k1 = clampi(k0 + 1, 0, N - 1)

    fx = gx - ti.cast(i0, ti.f32)
    fy = gy - ti.cast(j0, ti.f32)
    fz = gz - ti.cast(k0, ti.f32)

    c00 = velocity[i0, j0, k0] * (1.0 - fx) + velocity[i1, j0, k0] * fx
    c10 = velocity[i0, j1, k0] * (1.0 - fx) + velocity[i1, j1, k0] * fx
    c01 = velocity[i0, j0, k1] * (1.0 - fx) + velocity[i1, j0, k1] * fx
    c11 = velocity[i0, j1, k1] * (1.0 - fx) + velocity[i1, j1, k1] * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fz) + c1 * fz


@ti.func
def neighbor_velocity(i, j, k):
    return velocity[clampi(i, 0, N - 1), clampi(j, 0, N - 1), clampi(k, 0, N - 1)]


@ti.func
def neighbor_pressure(i, j, k):
    return pressure[clampi(i, 0, N - 1), clampi(j, 0, N - 1), clampi(k, 0, N - 1)]


@ti.func
def apply_container_boundary(v, i, j, k):
    out = v
    if i <= 0 or i >= N - 1:
        out[0] = 0.0
    if j <= 0 or j >= N - 1:
        out[1] = 0.0
    if k <= 0 or k >= N - 1:
        out[2] = 0.0
    if i <= 0 or i >= N - 1 or j <= 0 or j >= N - 1 or k <= 0 or k >= N - 1:
        out *= 0.25
    return out


@ti.func
def speed_color(speed):
    s = clampf(speed / 1.45, 0.0, 1.0)
    return ti.Vector(
        [
            0.08 + 0.92 * s,
            0.36 + 0.40 * (1.0 - ti.abs(2.0 * s - 1.0)),
            0.95 - 0.72 * s,
        ]
    )


# ------------------------------ Simulation pass ------------------------------


@ti.kernel
def clear_all():
    for i, j, k in velocity:
        velocity[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
        velocity_next[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
        velocity_source[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
        pressure[i, j, k] = 0.0
        pressure_next[i, j, k] = 0.0
        divergence[i, j, k] = 0.0


@ti.kernel
def copy_velocity(dst: ti.template(), src: ti.template()):
    for i, j, k in dst:
        dst[i, j, k] = src[i, j, k]


@ti.kernel
def clear_pressure():
    for i, j, k in pressure:
        pressure[i, j, k] = 0.0
        pressure_next[i, j, k] = 0.0


@ti.kernel
def advect_velocity():
    for i, j, k in velocity:
        p = cell_center(i, j, k)
        backtrace = p - DT * velocity[i, j, k]
        backtrace[0] = clampf(backtrace[0], DOMAIN_MIN + 0.5 * DX, DOMAIN_MAX - 0.5 * DX)
        backtrace[1] = clampf(backtrace[1], DOMAIN_MIN + 0.5 * DX, DOMAIN_MAX - 0.5 * DX)
        backtrace[2] = clampf(backtrace[2], DOMAIN_MIN + 0.5 * DX, DOMAIN_MAX - 0.5 * DX)
        velocity_source[i, j, k] = DAMPING * sample_velocity(backtrace)


@ti.kernel
def diffuse_jacobi():
    a = DT * VISCOSITY / (DX * DX)
    inv_denom = 1.0 / (1.0 + 6.0 * a)
    for i, j, k in velocity:
        lap_sum = (
            neighbor_velocity(i - 1, j, k)
            + neighbor_velocity(i + 1, j, k)
            + neighbor_velocity(i, j - 1, k)
            + neighbor_velocity(i, j + 1, k)
            + neighbor_velocity(i, j, k - 1)
            + neighbor_velocity(i, j, k + 1)
        )
        v = (velocity_source[i, j, k] + a * lap_sum) * inv_denom
        velocity_next[i, j, k] = apply_container_boundary(v, i, j, k)


@ti.kernel
def compute_divergence():
    for i, j, k in velocity:
        vx = neighbor_velocity(i + 1, j, k)[0] - neighbor_velocity(i - 1, j, k)[0]
        vy = neighbor_velocity(i, j + 1, k)[1] - neighbor_velocity(i, j - 1, k)[1]
        vz = neighbor_velocity(i, j, k + 1)[2] - neighbor_velocity(i, j, k - 1)[2]
        divergence[i, j, k] = 0.5 * (vx + vy + vz) / DX


@ti.kernel
def pressure_jacobi():
    for i, j, k in pressure:
        p_sum = (
            neighbor_pressure(i - 1, j, k)
            + neighbor_pressure(i + 1, j, k)
            + neighbor_pressure(i, j - 1, k)
            + neighbor_pressure(i, j + 1, k)
            + neighbor_pressure(i, j, k - 1)
            + neighbor_pressure(i, j, k + 1)
        )
        pressure_next[i, j, k] = (p_sum - divergence[i, j, k] * DX * DX) / 6.0


@ti.kernel
def subtract_pressure_gradient():
    for i, j, k in velocity:
        grad_p = ti.Vector(
            [
                neighbor_pressure(i + 1, j, k) - neighbor_pressure(i - 1, j, k),
                neighbor_pressure(i, j + 1, k) - neighbor_pressure(i, j - 1, k),
                neighbor_pressure(i, j, k + 1) - neighbor_pressure(i, j, k - 1),
            ]
        ) * (0.5 / DX)
        velocity[i, j, k] = apply_container_boundary(velocity[i, j, k] - grad_p, i, j, k)


@ti.kernel
def stamp_robot_velocity(t: ti.f32):
    direction, omega, _ = arm_state(t)
    rod_a = direction * (SPHERE_RADIUS * 0.70)
    rod_b = direction * ARM_LENGTH
    rod_axis = rod_b - rod_a
    rod_len2 = ti.max(rod_axis.dot(rod_axis), 1.0e-6)

    for i, j, k in velocity:
        p = cell_center(i, j, k)
        v = velocity[i, j, k]

        sphere_sdf = p.norm() - SPHERE_RADIUS
        sphere_w = smooth_stamp_weight(sphere_sdf)
        v = v * (1.0 - sphere_w)

        h = clampf((p - rod_a).dot(rod_axis) / rod_len2, 0.0, 1.0)
        closest = rod_a + h * rod_axis
        rod_sdf = (p - closest).norm() - ARM_RADIUS
        rod_w = smooth_stamp_weight(rod_sdf)
        rod_velocity = omega.cross(closest)
        v = v * (1.0 - rod_w) + rod_velocity * rod_w

        velocity[i, j, k] = apply_container_boundary(v, i, j, k)


def project():
    compute_divergence()
    clear_pressure()
    for _ in range(PRESSURE_ITERS):
        pressure_jacobi()
        copy_scalar_pressure()
    subtract_pressure_gradient()


@ti.kernel
def copy_scalar_pressure():
    for i, j, k in pressure:
        pressure[i, j, k] = pressure_next[i, j, k]


def simulation_step(t):
    stamp_robot_velocity(t)
    advect_velocity()
    copy_velocity(velocity, velocity_source)

    for _ in range(DIFFUSE_ITERS):
        diffuse_jacobi()
        copy_velocity(velocity, velocity_next)

    stamp_robot_velocity(t)
    project()
    stamp_robot_velocity(t)


# ------------------------------ Render geometry ------------------------------


@ti.kernel
def init_render_fields():
    sphere_center[0] = ti.Vector([0.0, 0.0, 0.0])

    for i in arrow_indices:
        arrow_indices[i] = i

    box_vertices[0] = ti.Vector([DOMAIN_MIN, DOMAIN_MIN, DOMAIN_MIN])
    box_vertices[1] = ti.Vector([DOMAIN_MAX, DOMAIN_MIN, DOMAIN_MIN])
    box_vertices[2] = ti.Vector([DOMAIN_MAX, DOMAIN_MAX, DOMAIN_MIN])
    box_vertices[3] = ti.Vector([DOMAIN_MIN, DOMAIN_MAX, DOMAIN_MIN])
    box_vertices[4] = ti.Vector([DOMAIN_MIN, DOMAIN_MIN, DOMAIN_MAX])
    box_vertices[5] = ti.Vector([DOMAIN_MAX, DOMAIN_MIN, DOMAIN_MAX])
    box_vertices[6] = ti.Vector([DOMAIN_MAX, DOMAIN_MAX, DOMAIN_MAX])
    box_vertices[7] = ti.Vector([DOMAIN_MIN, DOMAIN_MAX, DOMAIN_MAX])

    edges = ti.Vector(
        [
            0,
            1,
            1,
            2,
            2,
            3,
            3,
            0,
            4,
            5,
            5,
            6,
            6,
            7,
            7,
            4,
            0,
            4,
            1,
            5,
            2,
            6,
            3,
            7,
        ]
    )
    for i in ti.static(range(BOX_INDEX_COUNT)):
        box_indices[i] = edges[i]


@ti.kernel
def update_velocity_arrows():
    for a in range(ARROW_COUNT):
        sx = a % ARROW_SAMPLES
        sy = (a // ARROW_SAMPLES) % ARROW_SAMPLES
        sz = a // (ARROW_SAMPLES * ARROW_SAMPLES)

        i = clampi(sx * ARROW_STRIDE + ARROW_STRIDE // 2, 0, N - 1)
        j = clampi(sy * ARROW_STRIDE + ARROW_STRIDE // 2, 0, N - 1)
        k = clampi(sz * ARROW_STRIDE + ARROW_STRIDE // 2, 0, N - 1)

        p = cell_center(i, j, k)
        v = velocity[i, j, k]
        speed = v.norm()
        arrow = v * ARROW_SCALE
        length = arrow.norm()
        if length > ARROW_MAX_LEN:
            arrow = arrow / length * ARROW_MAX_LEN

        color = speed_color(speed)
        arrow_vertices[2 * a] = p
        arrow_vertices[2 * a + 1] = p + arrow
        arrow_colors[2 * a] = color * 0.55
        arrow_colors[2 * a + 1] = color


@ti.kernel
def update_rod_mesh(t: ti.f32):
    _, _, rot = arm_state(t)
    for v in range(ROD_VERT_COUNT):
        seg = v // ROD_SIDES
        side = v % ROD_SIDES

        u = ti.cast(seg, ti.f32) / ti.cast(ROD_SEGMENTS - 1, ti.f32)
        theta = 2.0 * math.pi * ti.cast(side, ti.f32) / ti.cast(ROD_SIDES, ti.f32)
        x = SPHERE_RADIUS * 0.72 + u * (ARM_LENGTH - SPHERE_RADIUS * 0.72)
        local = ti.Vector([x, ARM_RADIUS * ti.cos(theta), ARM_RADIUS * ti.sin(theta)])
        rod_vertices[v] = rot @ local


def init_rod_indices():
    n = 0
    for seg in range(ROD_SEGMENTS - 1):
        for side in range(ROD_SIDES):
            a = seg * ROD_SIDES + side
            b = seg * ROD_SIDES + (side + 1) % ROD_SIDES
            c = (seg + 1) * ROD_SIDES + side
            d = (seg + 1) * ROD_SIDES + (side + 1) % ROD_SIDES

            rod_indices[n] = a
            rod_indices[n + 1] = c
            rod_indices[n + 2] = b
            rod_indices[n + 3] = b
            rod_indices[n + 4] = c
            rod_indices[n + 5] = d
            n += 6


# ----------------------------------- Main ------------------------------------


def initialize():
    clear_all()
    init_render_fields()
    init_rod_indices()
    update_rod_mesh(0.0)
    update_velocity_arrows()


def run_headless_test():
    initialize()
    t = 0.0
    for _ in range(4):
        simulation_step(t)
        t += DT
    update_rod_mesh(t)
    update_velocity_arrows()
    print(f"Headless Taichi test completed on {N}^3 grid.")


def run_gui():
    initialize()
    window = ti.ui.Window("3D Eulerian fluid: sphere + 1DOF arm", (1280, 760), vsync=True)
    canvas = window.get_canvas()
    scene = window.get_scene()
    camera = ti.ui.Camera()
    camera.position(2.35, 1.55, 2.15)
    camera.lookat(0.0, 0.0, 0.0)
    camera.up(0.0, 1.0, 0.0)

    t = 0.0
    paused = False

    while window.running:
        while window.get_event(ti.ui.PRESS):
            if window.event.key == ti.ui.ESCAPE:
                window.running = False
            elif window.event.key == ti.ui.SPACE:
                paused = not paused
            elif window.event.key in ("r", "R"):
                initialize()
                t = 0.0

        camera.track_user_inputs(window, movement_speed=0.035, hold_key=ti.ui.RMB)

        if not paused:
            for _ in range(SUBSTEPS_PER_FRAME):
                simulation_step(t)
                t += DT

        update_rod_mesh(t)
        update_velocity_arrows()

        scene.set_camera(camera)
        scene.ambient_light((0.22, 0.28, 0.34))
        scene.point_light(pos=(1.8, 2.4, 1.7), color=(1.0, 0.94, 0.82))
        scene.point_light(pos=(-1.5, -0.4, -1.2), color=(0.12, 0.35, 0.7))

        scene.lines(
            box_vertices,
            width=1.0,
            indices=box_indices,
            color=(0.24, 0.34, 0.42),
        )
        scene.lines(
            arrow_vertices,
            width=1.35,
            indices=arrow_indices,
            per_vertex_color=arrow_colors,
        )
        scene.particles(sphere_center, radius=SPHERE_RADIUS, color=(0.78, 0.83, 0.86))
        scene.mesh(rod_vertices, indices=rod_indices, color=(0.92, 0.62, 0.22), two_sided=True)

        canvas.set_background_color((0.015, 0.025, 0.035))
        canvas.scene(scene)
        window.show()


if __name__ == "__main__":
    if ARGS.headless_test:
        run_headless_test()
    else:
        run_gui()
