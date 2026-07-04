import argparse
import math

import taichi as ti


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "3D Eulerian Navier-Stokes demo with a spherical underwater robot "
            "and four 2DOF arms."
        )
    )
    parser.add_argument("--n", type=int, default=28, help="Grid resolution per axis.")
    parser.add_argument("--arch", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument(
        "--pressure-iters",
        type=int,
        default=18,
        help="Pressure projection Jacobi iterations. Raise for accuracy, lower for speed.",
    )
    parser.add_argument(
        "--diffuse-iters",
        type=int,
        default=5,
        help="Viscosity Jacobi iterations. Raise for smoother diffusion, lower for speed.",
    )
    parser.add_argument(
        "--substeps",
        type=int,
        default=1,
        help="Simulation substeps per rendered frame.",
    )
    parser.add_argument(
        "--headless-test",
        action="store_true",
        help="Run a few simulation steps without opening the GGUI window.",
    )
    return parser.parse_args()


ARGS = parse_args()


def init_taichi(arch):
    try:
        ti.init(arch=arch, default_fp=ti.f32, offline_cache=False)
    except TypeError:
        ti.init(arch=arch, default_fp=ti.f32)


if ARGS.arch == "cpu":
    init_taichi(ti.cpu)
else:
    try:
        init_taichi(ti.gpu)
    except Exception:
        if ARGS.arch == "gpu":
            raise
        print("GPU backend unavailable, falling back to CPU.")
        init_taichi(ti.cpu)


# ----------------------------- Simulation knobs -----------------------------

N = ARGS.n
DOMAIN_MIN = -1.0
DOMAIN_MAX = 1.0
DOMAIN_SIZE = DOMAIN_MAX - DOMAIN_MIN
DX = DOMAIN_SIZE / N
DT = 0.012
VISCOSITY = 7.5e-4
DAMPING = 0.998

DIFFUSE_ITERS = ARGS.diffuse_iters
PRESSURE_ITERS = ARGS.pressure_iters
SUBSTEPS_PER_FRAME = ARGS.substeps

ARM_COUNT = 4
LINKS_PER_ARM = 2
ROBOT_LINK_COUNT = ARM_COUNT * LINKS_PER_ARM

SPHERE_RADIUS = 0.18
ARM_RADIUS = 0.032
JOINT_RADIUS = 0.048
UPPER_ARM_LENGTH = 0.40
FOREARM_LENGTH = 0.36
SHOULDER_OFFSET = SPHERE_RADIUS * 0.98
STAMP_BAND = 2.35 * DX

SHOULDER_AMPLITUDE = math.radians(42.0)
ELBOW_AMPLITUDE = math.radians(58.0)
SHOULDER_FREQUENCY = 0.42
ELBOW_FREQUENCY = 0.68
SHOULDER_OMEGA = 2.0 * math.pi * SHOULDER_FREQUENCY
ELBOW_OMEGA = 2.0 * math.pi * ELBOW_FREQUENCY
ELBOW_PHASE_OFFSET = math.radians(105.0)


# ------------------------------- Render knobs --------------------------------

ARROW_STRIDE = max(2, N // 12)
ARROW_SAMPLES = (N + ARROW_STRIDE - 1) // ARROW_STRIDE
ARROW_COUNT = ARROW_SAMPLES**3
ARROW_VERT_COUNT = ARROW_COUNT * 2
ARROW_SCALE = 0.075
ARROW_MAX_LEN = 0.115

ROD_SIDES = 18
ROD_SEGMENTS = 18
ROD_VERTS_PER_LINK = ROD_SIDES * ROD_SEGMENTS
ROD_INDICES_PER_LINK = (ROD_SEGMENTS - 1) * ROD_SIDES * 6
ROD_VERT_COUNT = ROBOT_LINK_COUNT * ROD_VERTS_PER_LINK
ROD_INDEX_COUNT = ROBOT_LINK_COUNT * ROD_INDICES_PER_LINK

JOINT_MARKER_COUNT = ARM_COUNT * 3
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
joint_centers = ti.Vector.field(3, dtype=ti.f32, shape=JOINT_MARKER_COUNT)
joint_velocities = ti.Vector.field(3, dtype=ti.f32, shape=JOINT_MARKER_COUNT)
link_starts = ti.Vector.field(3, dtype=ti.f32, shape=ROBOT_LINK_COUNT)
link_ends = ti.Vector.field(3, dtype=ti.f32, shape=ROBOT_LINK_COUNT)
link_pivot0 = ti.Vector.field(3, dtype=ti.f32, shape=ROBOT_LINK_COUNT)
link_pivot1 = ti.Vector.field(3, dtype=ti.f32, shape=ROBOT_LINK_COUNT)
link_omega0 = ti.Vector.field(3, dtype=ti.f32, shape=ROBOT_LINK_COUNT)
link_omega1 = ti.Vector.field(3, dtype=ti.f32, shape=ROBOT_LINK_COUNT)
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
def frame_from_axes(x_axis, y_axis, z_axis):
    return ti.Matrix(
        [
            [x_axis[0], y_axis[0], z_axis[0]],
            [x_axis[1], y_axis[1], z_axis[1]],
            [x_axis[2], y_axis[2], z_axis[2]],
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
def arm_mount_frame(arm_id):
    x_axis = ti.Vector([1.0, 0.0, 0.0])
    if arm_id == 1:
        x_axis = ti.Vector([0.0, 1.0, 0.0])
    elif arm_id == 2:
        x_axis = ti.Vector([-1.0, 0.0, 0.0])
    elif arm_id == 3:
        x_axis = ti.Vector([0.0, -1.0, 0.0])

    z_axis = ti.Vector([0.0, 0.0, 1.0])
    y_axis = safe_normalize(z_axis.cross(x_axis))
    return frame_from_axes(x_axis, y_axis, z_axis)


@ti.func
def arm_joint_angles(arm_id, t):
    phase = ti.cast(arm_id, ti.f32) * 0.5 * math.pi

    shoulder_arg = SHOULDER_OMEGA * t + phase
    shoulder_angle = SHOULDER_AMPLITUDE * ti.sin(shoulder_arg)
    shoulder_dot = SHOULDER_AMPLITUDE * SHOULDER_OMEGA * ti.cos(shoulder_arg)

    elbow_arg = ELBOW_OMEGA * t - 0.55 * phase + ELBOW_PHASE_OFFSET
    elbow_angle = ELBOW_AMPLITUDE * ti.sin(elbow_arg)
    elbow_dot = ELBOW_AMPLITUDE * ELBOW_OMEGA * ti.cos(elbow_arg)
    return shoulder_angle, shoulder_dot, elbow_angle, elbow_dot


@ti.func
def arm_kinematics(arm_id, t):
    base = arm_mount_frame(arm_id)
    shoulder_angle, shoulder_dot, elbow_angle, elbow_dot = arm_joint_angles(arm_id, t)

    shoulder_rot = rodrigues_rotation(ti.Vector([0.0, 0.0, 1.0]), shoulder_angle)
    elbow_rot = rodrigues_rotation(ti.Vector([0.0, 1.0, 0.0]), elbow_angle)

    upper_frame = base @ shoulder_rot
    forearm_frame = upper_frame @ elbow_rot

    shoulder = base @ ti.Vector([SHOULDER_OFFSET, 0.0, 0.0])
    elbow = shoulder + upper_frame @ ti.Vector([UPPER_ARM_LENGTH, 0.0, 0.0])
    tip = elbow + forearm_frame @ ti.Vector([FOREARM_LENGTH, 0.0, 0.0])

    shoulder_axis_world = base @ ti.Vector([0.0, 0.0, 1.0])
    elbow_axis_world = upper_frame @ ti.Vector([0.0, 1.0, 0.0])
    shoulder_omega = shoulder_axis_world * shoulder_dot
    elbow_omega = elbow_axis_world * elbow_dot

    return shoulder, elbow, tip, upper_frame, forearm_frame, shoulder_omega, elbow_omega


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


@ti.func
def stamp_rotating_segment(v, p, a, b, pivot0, omega0, pivot1, omega1):
    axis = b - a
    axis_len2 = ti.max(axis.dot(axis), 1.0e-6)
    h = clampf((p - a).dot(axis) / axis_len2, 0.0, 1.0)
    closest = a + h * axis

    sdf = (p - closest).norm() - ARM_RADIUS
    w = smooth_stamp_weight(sdf)
    solid_v = omega0.cross(closest - pivot0) + omega1.cross(closest - pivot1)
    return v * (1.0 - w) + solid_v * w


@ti.func
def stamp_moving_sphere(v, p, center, radius, center_velocity):
    sdf = (p - center).norm() - radius
    w = smooth_stamp_weight(sdf)
    return v * (1.0 - w) + center_velocity * w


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
def copy_scalar_pressure():
    for i, j, k in pressure:
        pressure[i, j, k] = pressure_next[i, j, k]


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
def update_robot_state(t: ti.f32):
    zero = ti.Vector([0.0, 0.0, 0.0])

    for arm in range(ARM_COUNT):
        (
            shoulder,
            elbow,
            tip,
            upper_frame,
            forearm_frame,
            shoulder_omega,
            elbow_omega,
        ) = arm_kinematics(arm, t)

        elbow_velocity = shoulder_omega.cross(elbow - shoulder)
        tip_velocity = elbow_velocity + elbow_omega.cross(tip - elbow)

        joint_base = arm * 3
        joint_centers[joint_base] = shoulder
        joint_centers[joint_base + 1] = elbow
        joint_centers[joint_base + 2] = tip
        joint_velocities[joint_base] = zero
        joint_velocities[joint_base + 1] = elbow_velocity
        joint_velocities[joint_base + 2] = tip_velocity

        upper_link = arm * LINKS_PER_ARM
        forearm_link = upper_link + 1

        link_starts[upper_link] = shoulder
        link_ends[upper_link] = elbow
        link_pivot0[upper_link] = shoulder
        link_pivot1[upper_link] = shoulder
        link_omega0[upper_link] = shoulder_omega
        link_omega1[upper_link] = zero

        link_starts[forearm_link] = elbow
        link_ends[forearm_link] = tip
        link_pivot0[forearm_link] = shoulder
        link_pivot1[forearm_link] = elbow
        link_omega0[forearm_link] = shoulder_omega
        link_omega1[forearm_link] = elbow_omega


@ti.kernel
def stamp_robot_velocity():
    for i, j, k in velocity:
        p = cell_center(i, j, k)
        v = velocity[i, j, k]

        body_sdf = p.norm() - SPHERE_RADIUS
        body_w = smooth_stamp_weight(body_sdf)
        v = v * (1.0 - body_w)

        for link in ti.static(range(ROBOT_LINK_COUNT)):
            v = stamp_rotating_segment(
                v,
                p,
                link_starts[link],
                link_ends[link],
                link_pivot0[link],
                link_omega0[link],
                link_pivot1[link],
                link_omega1[link],
            )

        for arm in ti.static(range(ARM_COUNT)):
            joint_base = arm * 3
            v = stamp_moving_sphere(
                v,
                p,
                joint_centers[joint_base + 1],
                JOINT_RADIUS,
                joint_velocities[joint_base + 1],
            )
            v = stamp_moving_sphere(
                v,
                p,
                joint_centers[joint_base + 2],
                ARM_RADIUS * 1.15,
                joint_velocities[joint_base + 2],
            )

        velocity[i, j, k] = apply_container_boundary(v, i, j, k)


def project():
    compute_divergence()
    clear_pressure()
    for _ in range(PRESSURE_ITERS):
        pressure_jacobi()
        copy_scalar_pressure()
    subtract_pressure_gradient()


def simulation_step(t):
    update_robot_state(t)
    stamp_robot_velocity()
    advect_velocity()
    copy_velocity(velocity, velocity_source)

    for _ in range(DIFFUSE_ITERS):
        diffuse_jacobi()
        copy_velocity(velocity, velocity_next)

    project()
    stamp_robot_velocity()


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
def update_robot_mesh(t: ti.f32):
    for v in range(ROD_VERT_COUNT):
        link_id = v // ROD_VERTS_PER_LINK
        local_v = v - link_id * ROD_VERTS_PER_LINK
        arm = link_id // LINKS_PER_ARM
        link = link_id - arm * LINKS_PER_ARM

        seg = local_v // ROD_SIDES
        side = local_v - seg * ROD_SIDES

        u = ti.cast(seg, ti.f32) / ti.cast(ROD_SEGMENTS - 1, ti.f32)
        theta = 2.0 * math.pi * ti.cast(side, ti.f32) / ti.cast(ROD_SIDES, ti.f32)
        cross_section = ti.Vector([0.0, ARM_RADIUS * ti.cos(theta), ARM_RADIUS * ti.sin(theta)])

        (
            shoulder,
            elbow,
            tip,
            upper_frame,
            forearm_frame,
            shoulder_omega,
            elbow_omega,
        ) = arm_kinematics(arm, t)
        origin = shoulder
        frame = upper_frame
        length = UPPER_ARM_LENGTH
        if link == 1:
            origin = elbow
            frame = forearm_frame
            length = FOREARM_LENGTH

        local = ti.Vector([u * length, 0.0, 0.0]) + cross_section
        rod_vertices[v] = origin + frame @ local


@ti.kernel
def update_joint_markers(t: ti.f32):
    for arm in range(ARM_COUNT):
        (
            shoulder,
            elbow,
            tip,
            upper_frame,
            forearm_frame,
            shoulder_omega,
            elbow_omega,
        ) = arm_kinematics(arm, t)
        base = arm * 3
        joint_centers[base] = shoulder
        joint_centers[base + 1] = elbow
        joint_centers[base + 2] = tip


def init_rod_indices():
    for link_id in range(ROBOT_LINK_COUNT):
        vertex_offset = link_id * ROD_VERTS_PER_LINK
        index_offset = link_id * ROD_INDICES_PER_LINK
        n = index_offset

        for seg in range(ROD_SEGMENTS - 1):
            for side in range(ROD_SIDES):
                a = vertex_offset + seg * ROD_SIDES + side
                b = vertex_offset + seg * ROD_SIDES + (side + 1) % ROD_SIDES
                c = vertex_offset + (seg + 1) * ROD_SIDES + side
                d = vertex_offset + (seg + 1) * ROD_SIDES + (side + 1) % ROD_SIDES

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
    update_robot_state(0.0)
    update_robot_mesh(0.0)
    update_velocity_arrows()


def run_headless_test():
    initialize()
    t = 0.0
    for _ in range(4):
        simulation_step(t)
        t += DT
    update_robot_mesh(t)
    update_robot_state(t)
    update_velocity_arrows()
    print(f"Headless Taichi test completed on {N}^3 grid with 4 arms and 8 joints.")


def run_gui():
    print(
        f"Preparing Taichi kernels on {N}^3 grid "
        f"({PRESSURE_ITERS} pressure iterations, {DIFFUSE_ITERS} diffusion iterations)."
    )
    initialize()
    simulation_step(0.0)
    initialize()
    print("Opening GGUI window. Use right mouse drag to orbit, Space to pause, R to reset.")

    window = ti.ui.Window("3D Eulerian fluid: sphere + four 2DOF arms", (1280, 760), vsync=True)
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

        update_robot_state(t)
        update_robot_mesh(t)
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
        scene.mesh(rod_vertices, indices=rod_indices, color=(0.88, 0.56, 0.20), two_sided=True)
        scene.particles(joint_centers, radius=JOINT_RADIUS, color=(0.94, 0.78, 0.32))

        canvas.set_background_color((0.015, 0.025, 0.035))
        canvas.scene(scene)
        window.show()


if __name__ == "__main__":
    if ARGS.headless_test:
        run_headless_test()
    else:
        run_gui()
