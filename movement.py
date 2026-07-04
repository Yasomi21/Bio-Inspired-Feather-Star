import argparse
import math
import taichi as ti


# -----------------------------------------------------------------------------
# Function: parse_args
# Inputs:
#   - None directly. Reads command-line options from sys.argv through argparse.
# Outputs:
#   - argparse.Namespace containing grid size, backend choice, iteration counts,
#     substep count, headless/warmup flags, and cache option.
# Purpose:
#   - Defines user-configurable simulation parameters before Taichi fields and
#     constants are created.
# -----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "3D Eulerian Navier-Stokes swimmer demo with a spherical body, "
            "four vertical-flapping 2DOF arms, rubber fin sheets, and "
            "arm-driven body motion."
        )
    )
    parser.add_argument("--n", type=int, default=18, help="Grid resolution per axis.")
    parser.add_argument("--arch", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument(
        "--pressure-iters",
        type=int,
        default=8,
        help="Pressure projection Jacobi iterations. Raise for accuracy, lower for speed.",
    )
    parser.add_argument(
        "--diffuse-iters",
        type=int,
        default=2,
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
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Precompile simulation kernels before opening the window. Slower startup, smoother first frame.",
    )
    parser.add_argument(
        "--no-offline-cache",
        action="store_true",
        help="Disable Taichi's compiled-kernel cache.",
    )
    return parser.parse_args()


ARGS = parse_args()


# -----------------------------------------------------------------------------
# Function: init_taichi
# Inputs:
#   - arch: Taichi backend target, usually ti.gpu or ti.cpu.
# Outputs:
#   - None. Initializes the Taichi runtime as a side effect.
# Purpose:
#   - Starts Taichi using 32-bit floating point math and optionally enables the
#     offline kernel cache.
# Mathematics / theorem / principle:
#   - No simulation equation is solved here. This selects the computational
#     backend used by all later kernels.
# -----------------------------------------------------------------------------

def init_taichi(arch):
    try:
        ti.init(arch=arch, default_fp=ti.f32, offline_cache=not ARGS.no_offline_cache)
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

N = ARGS.n # Control the grid resolution, the higher the resolution the slower the compile time: Default - 18
domainMin = -2.2 # Tank ranges in x, y, and z
domainMax = 2.2 # Tank ranges in x, y, and z
domainSize = domainMax - domainMin # Tank width
dx = domainSize / N # The size of one grid cell
dt = 0.012
viscosity = 8.0e-4 # How much the fluid velocity diffuses/smooths out
damping = 0.997 # Multiplies velocity slightly below 1, so the fluid slowly loses energy instead of building infinite motion

diffuseIters = ARGS.diffuse_iters # Control how many iterations to solve for pressure, the higher the interation the smoother the fluid flow, but slower compile time: Default - 8
pressureIters = ARGS.pressure_iters # Control how many viscosity/diffusion iterations are used, the higher the interation the smoother the velocity, but slower compile time: Default - 2
substepsPerFrame = ARGS.substeps # Contrtol how many simulation updates pper rendered frame

armCount = 4 # Number of arms
linksPerArm = 2 # Number of joints per arm
robotLinkCount = armCount * linksPerArm

sphereRadius = 0.18
armRadius = 0.032
jointRadius = 0.048
upperArmLength = 0.40
forearmLength = 0.36
shoulderOffset = sphereRadius * 0.98
stampBand = 1.65 * dx

# Amplitude - how far each joints swing
# Frequency - how many cycle per seconds
# Omega - angular frequency
shoulderAmplitude = math.radians(42.0)
elbowAmplitude = math.radians(58.0)
shoulderFreq = 0.72
elbowFreq = 0.92
shoulderOmega = 2.0 * math.pi * shoulderFreq
elbowOmega = 2.0 * math.pi * elbowFreq
elbowPhaseOffset = math.radians(105.0)

fluidDensity = 997.0
dynamicViscosity = 1.00e-3
g = 9.81
bodyCoreMass = 23.6
upperLinkMass = 0.38
forearmLinkMass = 0.32
bodyMass = bodyCoreMass + armCount * (upperLinkMass + forearmLinkMass)
bodyDisplacedVolume = bodyMass / fluidDensity * 1.012 # Used for buoyancy force
bodyRefArea = math.pi * sphereRadius * sphereRadius
bodyShapeDrag = 0.62 # Used to resist body motion through water
bodyRotDamping = 2.25
rollPitchRestore = 1.65
swimThrust = 0.05
swimYawThrust = 0.35
bodyDrag = 0.26 # Used to resist body motion through water
bodyYawDrag = 0.70
maxBodySpeed = 0.55 # Body's linear speed
maxAngularSpeed = 1.35 # Body's angular speed
maxYawRate = maxAngularSpeed
bodyWallMargin = 0.42

# Target Spawn
targetMargin = bodyWallMargin + 0.22
targetMinZ = -0.72
targetMaxZ = 0.72
targetReachedRadius = 0.34
targetRefreshMinSec = 10.0
targetRefreshMaxSec = 16.0

finClosedWidth = 0.018
finOpenWidth = 0.155
finThickness = 0.010
finOpenSpeed = 0.22
finFloatGain = 0.18
finSinkGain = 0.10
finFloatDamping = 0.42
finDragCoupling = 0.38
finNormalPressure = 0.54
finVortexGain = 0.030
finVortexRadius = 0.13
finCamber = 0.026
finMaxImpluse = 0.34
waterCurrentAccel = 0.055
hydroLiftGain = 0.82
hydroDragGain = 0.78
hdroPressureGain = 0.20
maxLinkHydroForce = 22.0
turbulenceGain = 0.16
armBalanceGain = 0.34
buoyancCenterOffsetZ = 0.030
ballastOffsetZ = -0.045


# ------------------------------- Render knobs --------------------------------

arrowStride = max(2, N // 12)
arrowSamples = (N + arrowStride - 1) // arrowStride
arrowCount = arrowSamples**3
arrowVerticeCount = arrowCount * 2
arrowScale = 0.11
arrowMaxLength = 0.18

rodSide = 18
rodSegment = 18
rodVerticesPerLink = rodSide * rodSegment
rodIndicesPerLink = (rodSegment - 1) * rodSide * 6
rodVerticeCount = robotLinkCount * rodVerticesPerLink
rodIndexCount = robotLinkCount * rodIndicesPerLink

finSegments = 16
finPatchCount = robotLinkCount * 2
finVerticesPerPatch = finSegments * 2
finIndicesPerPatch = (finSegments - 1) * 6
finVerticeCount = finPatchCount * finVerticesPerPatch
finIndexCount = finPatchCount * finIndicesPerPatch

jointMarkerCount = armCount * 3
boxVerticeCount = 8
boxIndexCount = 24


# --------------------------------- Fields ------------------------------------

velocity = ti.Vector.field(3, dtype=ti.f32, shape=(N, N, N)) #  Water velocity of each cell in the grid
velocityNext = ti.Vector.field(3, dtype=ti.f32, shape=(N, N, N)) # Temp velocity values storage for diffusion
velocitySource = ti.Vector.field(3, dtype=ti.f32, shape=(N, N, N)) # Temp velocit values storage for advection

pressure = ti.field(dtype=ti.f32, shape=(N, N, N)) # Scalar pressure grid
pressureNext = ti.field(dtype=ti.f32, shape=(N, N, N)) # Temp scalar pressure values storage for Jacobi pressure solving
divergence = ti.field(dtype=ti.f32, shape=(N, N, N)) # Stores how much fluid is locally expanding or compressing

bodyPos = ti.Vector.field(3, dtype=ti.f32, shape=1)
bodyVelocity = ti.Vector.field(3, dtype=ti.f32, shape=1)
bodyOrientation = ti.Vector.field(3, dtype=ti.f32, shape=1)
bodyAngularVelocity = ti.Vector.field(3, dtype=ti.f32, shape=1)
bodyAngularMomentum = ti.Vector.field(3, dtype=ti.f32, shape=1)
bodyCenterOfMass = ti.Vector.field(3, dtype=ti.f32, shape=1)
bodyCenterOfBouyancy = ti.Vector.field(3, dtype=ti.f32, shape=1)
bodyInertiaDiag = ti.Vector.field(3, dtype=ti.f32, shape=1)
bodyYaw = ti.field(dtype=ti.f32, shape=1)
bodyYawRate = ti.field(dtype=ti.f32, shape=1)
bodyCruiseCommand = ti.field(dtype=ti.f32, shape=1)
bodyTurnCommand = ti.field(dtype=ti.f32, shape=1)
targetRefreshAt = ti.field(dtype=ti.f32, shape=1)

arrowVertices = ti.Vector.field(3, dtype=ti.f32, shape=arrowVerticeCount)
arrowColors = ti.Vector.field(3, dtype=ti.f32, shape=arrowVerticeCount)
arrowIndices = ti.field(dtype=ti.i32, shape=arrowVerticeCount)

rodVertices = ti.Vector.field(3, dtype=ti.f32, shape=rodVerticeCount)
rodIndices = ti.field(dtype=ti.i32, shape=rodIndexCount)

sphereCenter = ti.Vector.field(3, dtype=ti.f32, shape=1)
targetMarker = ti.Vector.field(3, dtype=ti.f32, shape=1)
jointCenter = ti.Vector.field(3, dtype=ti.f32, shape=jointMarkerCount)
jointVelocities = ti.Vector.field(3, dtype=ti.f32, shape=jointMarkerCount)
linkStart = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkEnd = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkBaseVelocity = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkPivot0 = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkPivot1 = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkPivot2 = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkOmega0 = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkOmega1 = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkOmega2 = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkSideAxis = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkNormalAxis = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkHydroForce = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkHydroTorque = ti.Vector.field(3, dtype=ti.f32, shape=robotLinkCount)
linkAngleOfAttack = ti.field(dtype=ti.f32, shape=robotLinkCount)
linkReynolds = ti.field(dtype=ti.f32, shape=robotLinkCount)
linkPressureDelta = ti.field(dtype=ti.f32, shape=robotLinkCount)
finOpen = ti.field(dtype=ti.f32, shape=robotLinkCount)
finVertices = ti.Vector.field(3, dtype=ti.f32, shape=finVerticeCount)
finColors = ti.Vector.field(3, dtype=ti.f32, shape=finVerticeCount)
finIndices = ti.field(dtype=ti.i32, shape=finIndexCount)
boxVertices = ti.Vector.field(3, dtype=ti.f32, shape=boxVerticeCount)
boxIndices = ti.field(dtype=ti.i32, shape=boxIndexCount)


# ------------------------------- Small helpers -------------------------------


# -----------------------------------------------------------------------------
# Function: clampf
# Inputs:
#   - x: floating-point value to restrict.
#   - lo: lower bound.
#   - hi: upper bound.
# Outputs:
#   - x clamped to the interval [lo, hi].
# Purpose:
#   - For floats values
#   - Prevents continuous values from leaving the numerical ranges.
# Mathematics / theorem / principle:
#   - Saturation function: clamp(x, lo, hi) = min(max(x, lo), hi).
# -----------------------------------------------------------------------------

@ti.func
def clampf(x, lo, hi):
    return ti.min(ti.max(x, lo), hi)


# -----------------------------------------------------------------------------
# Function: clampi
# Inputs:
#   - x: integer index to restrict.
#   - lo: minimum valid index.
#   - hi: maximum valid index.
# Outputs:
#   - x clamped to the integer interval [lo, hi].
# Purpose:
#   - For integer values
#   - Keeps grid lookups inside the simulation domain.
# Mathematics / theorem / principle:
#   - Discrete saturation: clamp(i, lo, hi) = min(max(i, lo), hi).
# -----------------------------------------------------------------------------

@ti.func
def clampi(x, lo, hi):
    return ti.min(ti.max(x, lo), hi)


# -----------------------------------------------------------------------------
# Function: smooth_stamp_weight
# Inputs:
#   - sdf: signed distance from a grid point to a solid surface. Negative means
#     inside the object, positive means outside.
# Outputs:
#   - Smooth blending weight in [0, 1].
# Purpose:
#   - Blends fluid velocity into solid/object velocity near robot geometry.
#   - 0 being far away and 1 being inside the object
# Mathematics / theorem / principle:
#   - Uses a cubic smoothstep falloff: 1 - x^2(3 - 2x), where x = sdf / band.
#   - Principle: signed-distance-field stamping with smooth interpolation avoids
#     hard velocity discontinuities at immersed boundaries.
# -----------------------------------------------------------------------------

@ti.func
def smooth_stamp_weight(sdf):
    w = 0.0
    if sdf <= 0.0:
        w = 1.0
    elif sdf < stampBand:
        x = sdf / stampBand
        w = 1.0 - x * x * (3.0 - 2.0 * x)
    return w


# -----------------------------------------------------------------------------
# Function: safe_normalize
# Inputs:
#   - v: 3D vector.
# Outputs:
#   - Unit vector v / ||v|| when ||v|| is large enough; otherwise zero vector.
# Purpose:
#   - Prevents division-by-zero errors during vector normalization.
# Mathematics / theorem / principle:
#   - Euclidean normalization: v_hat = v / sqrt(v dot v).
# -----------------------------------------------------------------------------

@ti.func
def safe_normalize(v):
    out = ti.Vector([0.0, 0.0, 0.0])
    n = v.norm()
    if n > 1.0e-6:
        out = v / n
    return out


# -----------------------------------------------------------------------------
# Function: smoothstep01
# Inputs:
#   - x: scalar value, usually expected near [0, 1].
# Outputs:
#   - Smooth value in [0, 1].
# Purpose:
#   - Creates gradual transitions for fins, turbulence, and interpolation weights.
# Mathematics / theorem / principle:
#   - Cubic Hermite smoothstep: s(x) = x^2(3 - 2x), with x clamped to [0, 1].
# -----------------------------------------------------------------------------

@ti.func
def smoothstep01(x):
    s = clampf(x, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


# -----------------------------------------------------------------------------
# Function: sign_nonzero
# Inputs:
#   - x: scalar value.
# Outputs:
#   - -1.0 when x < 0, otherwise +1.0.
# Purpose:
#   - Provides a stable sign value without returning zero.
# Mathematics / theorem / principle:
#   - Sign function variant: sign_nonzero(x) in {-1, +1}.
# -----------------------------------------------------------------------------

@ti.func
def sign_nonzero(x):
    out = 1.0
    if x < 0.0:
        out = -1.0
    return out


# -----------------------------------------------------------------------------
# Function: random_target_point
# Inputs:
#   - None directly. Uses Taichi random number generation.
# Outputs:
#   - Random 3D target position inside the safe tank region.
# Purpose:
#   - Gives the swimmer a new point to move toward while staying away from walls.
# Mathematics / theorem / principle:
#   - Uniform random sampling inside bounded x-y ranges and a bounded z range.
# -----------------------------------------------------------------------------

@ti.func
def random_target_point():
    low_xy = domainMin + targetMargin
    high_xy = domainMax - targetMargin
    span_xy = high_xy - low_xy
    return ti.Vector(
        [
            low_xy + ti.random(ti.f32) * span_xy,
            low_xy + ti.random(ti.f32) * span_xy,
            targetMinZ + ti.random(ti.f32) * (targetMaxZ - targetMinZ),
        ]
    )


# -----------------------------------------------------------------------------
# Function: random_target_refresh_delay
# Inputs:
#   - None directly. Uses Taichi random number generation.
# Outputs:
#   - Random delay in seconds before the target refreshes.
# Purpose:
#   - Prevents target changes from happening at a fixed, artificial interval.
# Mathematics / theorem / principle:
#   - Uniform distribution: delay = min_delay + rand() * (max_delay - min_delay).
# -----------------------------------------------------------------------------

@ti.func
def random_target_refresh_delay():
    return targetRefreshMinSec + ti.random(ti.f32) * (
        targetRefreshMaxSec - targetRefreshMinSec
    )


# -----------------------------------------------------------------------------
# Function: cell_center
# Inputs:
#   - i, j, k: integer grid indices.
# Outputs:
#   - 3D world-space position of the center of that grid cell.
# Purpose:
#   - Converts discrete Eulerian grid indices into continuous coordinates.
# Mathematics / theorem / principle:
#   - Grid mapping: x = domainMin + (i + 0.5) * dx.
# -----------------------------------------------------------------------------

@ti.func
def cell_center(i, j, k):
    return ti.Vector(
        [
            domainMin + (ti.cast(i, ti.f32) + 0.5) * dx,
            domainMin + (ti.cast(j, ti.f32) + 0.5) * dx,
            domainMin + (ti.cast(k, ti.f32) + 0.5) * dx,
        ]
    )


# -----------------------------------------------------------------------------
# Function: frame_from_axes
# Inputs:
#   - x_axis, y_axis, z_axis: basis vectors for a local coordinate frame.
# Outputs:
#   - 3x3 matrix whose columns are the given axes.
# Purpose:
#   - Builds a rotation/orientation frame from orthogonal basis directions.
# Mathematics / theorem / principle:
#   - Change-of-basis matrix: world_vector = frame @ local_vector.
# -----------------------------------------------------------------------------

@ti.func
def frame_from_axes(x_axis, y_axis, z_axis):
    return ti.Matrix(
        [
            [x_axis[0], y_axis[0], z_axis[0]],
            [x_axis[1], y_axis[1], z_axis[1]],
            [x_axis[2], y_axis[2], z_axis[2]],
        ]
    )


# -----------------------------------------------------------------------------
# Function: rodrigues_rotation
# Inputs:
#   - axis: unit axis of rotation.
#   - angle: rotation angle in radians.
# Outputs:
#   - 3x3 rotation matrix.
# Purpose:
#   - Rotates arm segments around their hinge axes.
# Mathematics / theorem / principle:
#   - Rodrigues' rotation formula:
#     R = I cos(theta) + (1 - cos(theta)) a a^T + [a]_x sin(theta).
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# Function: rotation_from_euler
# Inputs:
#   - angles: vector [roll, pitch, yaw] in radians.
# Outputs:
#   - 3x3 body-to-world rotation matrix.
# Purpose:
#   - Converts the robot body's Euler orientation into a rotation matrix.
# Mathematics / theorem / principle:
#   - Euler-angle rotation composition using roll, pitch, and yaw trigonometry.
# -----------------------------------------------------------------------------

@ti.func
def rotation_from_euler(angles):
    roll = angles[0]
    pitch = angles[1]
    yaw = angles[2]

    cr = ti.cos(roll)
    sr = ti.sin(roll)
    cp = ti.cos(pitch)
    sp = ti.sin(pitch)
    cy = ti.cos(yaw)
    sy = ti.sin(yaw)

    return ti.Matrix(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


# -----------------------------------------------------------------------------
# Function: body_rotation
# Inputs:
#   - None directly. Reads bodyOrientation[0].
# Outputs:
#   - Current body-to-world rotation matrix.
# Purpose:
#   - Convenience wrapper for converting the stored body Euler angles to a frame.
# Mathematics / theorem / principle:
#   - Applies the Euler-angle rotation matrix from rotation_from_euler().
# -----------------------------------------------------------------------------

@ti.func
def body_rotation():
    return rotation_from_euler(bodyOrientation[0])


# -----------------------------------------------------------------------------
# Function: world_to_body
# Inputs:
#   - v: vector expressed in world coordinates.
# Outputs:
#   - Same vector expressed in body-local coordinates.
# Purpose:
#   - Converts angular velocities, torques, and directions into the robot frame.
# Mathematics / theorem / principle:
#   - Inverse rotation for orthonormal matrices: R^-1 = R^T, so v_body = R^T v.
# -----------------------------------------------------------------------------

@ti.func
def world_to_body(v):
    return body_rotation().transpose() @ v


# -----------------------------------------------------------------------------
# Function: body_to_world
# Inputs:
#   - v: vector expressed in body-local coordinates.
# Outputs:
#   - Same vector expressed in world coordinates.
# Purpose:
#   - Converts local robot directions into the simulation/world frame.
# Mathematics / theorem / principle:
#   - Rotation transform: v_world = R v_body.
# -----------------------------------------------------------------------------

@ti.func
def body_to_world(v):
    return body_rotation() @ v


# -----------------------------------------------------------------------------
# Function: local_arm_mount_frame
# Inputs:
#   - arm_id: integer arm index from 0 to 3.
# Outputs:
#   - Local 3x3 frame defining that arm's mount direction.
# Purpose:
#   - Places four arms around the spherical body along +x, +y, -x, and -y.
# Mathematics / theorem / principle:
#   - Orthonormal frame construction using cross product: y = normalize(z cross x).
# -----------------------------------------------------------------------------

@ti.func
def local_arm_mount_frame(arm_id):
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


# -----------------------------------------------------------------------------
# Function: arm_mount_side_y
# Inputs:
#   - arm_id: integer arm index.
# Outputs:
#   - Side sign: +1 for +y arm, -1 for -y arm, 0 for front/back arms.
# Purpose:
#   - Gives side arms different balance/yaw behavior.
# Mathematics / theorem / principle:
#   - Discrete symmetry mapping for a four-arm body layout.
# -----------------------------------------------------------------------------

@ti.func
def arm_mount_side_y(arm_id):
    side_y = 0.0
    if arm_id == 1:
        side_y = 1.0
    elif arm_id == 3:
        side_y = -1.0
    return side_y


# -----------------------------------------------------------------------------
# Function: arm_mount_forward_x
# Inputs:
#   - arm_id: integer arm index.
# Outputs:
#   - Forward sign: +1 for +x arm, -1 for -x arm, 0 for side arms.
# Purpose:
#   - Gives front/back arms different pitch and forward-control behavior.
# Mathematics / theorem / principle:
#   - Discrete symmetry mapping for front/back body axes.
# -----------------------------------------------------------------------------

@ti.func
def arm_mount_forward_x(arm_id):
    forward_x = 0.0
    if arm_id == 0:
        forward_x = 1.0
    elif arm_id == 2:
        forward_x = -1.0
    return forward_x


# -----------------------------------------------------------------------------
# Function: arm_base_phase
# Inputs:
#   - arm_id: integer arm index.
# Outputs:
#   - Phase offset in radians for that arm's flapping cycle.
# Purpose:
#   - Offsets arm strokes so all arms do not flap identically at the same time.
# Mathematics / theorem / principle:
#   - Phase-shifted sinusoidal motion: sin(omega t + phase).
# -----------------------------------------------------------------------------

@ti.func
def arm_base_phase(arm_id):
    phase = 0.0
    if arm_id == 1:
        phase = 1.35
    elif arm_id == 2:
        phase = 2.85
    elif arm_id == 3:
        phase = 4.15
    return phase


# -----------------------------------------------------------------------------
# Function: arm_effort_scale
# Inputs:
#   - arm_id: integer arm index.
#   - cruise_cmd: forward swimming effort command.
#   - turn_cmd: yaw/turning command.
# Outputs:
#   - Clamped effort multiplier for that arm.
# Purpose:
#   - Adjusts stroke strength based on target tracking and body stabilization.
# Mathematics / theorem / principle:
#   - Proportional feedback control: effort depends on roll, pitch, yaw-rate, and
#     command terms, then is clamped to a safe range.
# -----------------------------------------------------------------------------

@ti.func
def arm_effort_scale(arm_id, cruise_cmd, turn_cmd):
    angles = bodyOrientation[0]
    omega_body = world_to_body(bodyAngularVelocity[0])
    side_y = arm_mount_side_y(arm_id)
    forward_x = arm_mount_forward_x(arm_id)
    roll_balance = -1.10 * angles[0] - 0.48 * omega_body[0]
    pitch_balance = -1.10 * angles[1] - 0.48 * omega_body[1]
    yaw_balance = 0.55 * turn_cmd - 0.35 * omega_body[2]
    front_rear_boost = 0.0
    if arm_id == 0 or arm_id == 2:
        front_rear_boost = 0.08
    balance_boost = armBalanceGain * (
        side_y * roll_balance + forward_x * pitch_balance + side_y * yaw_balance
    )
    return clampf(cruise_cmd * (1.0 + front_rear_boost + balance_boost), 0.18, 1.85)


# -----------------------------------------------------------------------------
# Function: arm_joint_angles_cmd
# Inputs:
#   - arm_id: arm index.
#   - t: simulation time.
#   - cruise_cmd: forward-motion command.
#   - turn_cmd: turning command.
# Outputs:
#   - shoulder_angle, shoulder_dot, elbow_angle, elbow_dot.
# Purpose:
#   - Produces commanded 2DOF arm motion for a flapping swimmer stroke.
# Mathematics / theorem / principle:
#   - Harmonic oscillator motion: theta(t) = A sin(omega t + phi), with angular
#     velocity theta_dot(t) = A omega cos(omega t + phi).
# -----------------------------------------------------------------------------

@ti.func
def arm_joint_angles_cmd(arm_id, t, cruise_cmd, turn_cmd):
    angles = bodyOrientation[0]
    omega_body = world_to_body(bodyAngularVelocity[0])
    side_y = arm_mount_side_y(arm_id)
    forward_x = arm_mount_forward_x(arm_id)
    phase = arm_base_phase(arm_id)
    phase += 0.22 * side_y * (-angles[0] - 0.35 * omega_body[0])
    phase += 0.22 * forward_x * (-angles[1] - 0.35 * omega_body[1])
    phase += 0.18 * side_y * turn_cmd
    effort = arm_effort_scale(arm_id, cruise_cmd, turn_cmd)

    shoulder_arg = shoulderOmega * t + phase
    elbow_arg = elbowOmega * t + elbowPhaseOffset

    shoulder_amp = shoulderAmplitude * effort
    elbow_amp = elbowAmplitude * (0.72 + 0.28 * effort)

    shoulder_angle = shoulder_amp * ti.sin(shoulder_arg)
    shoulder_dot = shoulder_amp * shoulderOmega * ti.cos(shoulder_arg)
    elbow_angle = elbow_amp * ti.sin(elbow_arg)
    elbow_dot = elbow_amp * elbowOmega * ti.cos(elbow_arg)
    return shoulder_angle, shoulder_dot, elbow_angle, elbow_dot


# -----------------------------------------------------------------------------
# Function: arm_joint_angles
# Inputs:
#   - arm_id: arm index.
#   - t: simulation time.
# Outputs:
#   - shoulder and elbow angles plus their time derivatives.
# Purpose:
#   - Convenience wrapper using the current global cruise/turn commands.
# Mathematics / theorem / principle:
#   - Reuses the sinusoidal joint command model from arm_joint_angles_cmd().
# -----------------------------------------------------------------------------

@ti.func
def arm_joint_angles(arm_id, t):
    return arm_joint_angles_cmd(arm_id, t, bodyCruiseCommand[0], bodyTurnCommand[0])


# -----------------------------------------------------------------------------
# Function: arm_kinematics
# Inputs:
#   - arm_id: arm index.
#   - t: simulation time.
# Outputs:
#   - shoulder, elbow, tip positions; upper/forearm frames; shoulder/elbow
#     angular velocity vectors.
# Purpose:
#   - Computes forward kinematics for each 2-link arm attached to the body.
# Mathematics / theorem / principle:
#   - Forward kinematics: link_endpoint = joint_origin + R * [link_length,0,0].
#   - Uses rotation matrices and angular velocity omega = hinge_axis * theta_dot.
# -----------------------------------------------------------------------------

@ti.func
def arm_kinematics(arm_id, t):
    body_rot = body_rotation()
    base = body_rot @ local_arm_mount_frame(arm_id)
    shoulder_angle, shoulder_dot, elbow_angle, elbow_dot = arm_joint_angles(arm_id, t)

    shoulder_rot = rodrigues_rotation(ti.Vector([0.0, 1.0, 0.0]), shoulder_angle)
    elbow_rot = rodrigues_rotation(ti.Vector([0.0, 1.0, 0.0]), elbow_angle)

    upper_frame = base @ shoulder_rot
    forearm_frame = upper_frame @ elbow_rot

    body_pos = bodyPos[0]
    shoulder = body_pos + base @ ti.Vector([shoulderOffset, 0.0, 0.0])
    elbow = shoulder + upper_frame @ ti.Vector([upperArmLength, 0.0, 0.0])
    tip = elbow + forearm_frame @ ti.Vector([forearmLength, 0.0, 0.0])

    shoulder_axis_world = base @ ti.Vector([0.0, 1.0, 0.0])
    elbow_axis_world = upper_frame @ ti.Vector([0.0, 1.0, 0.0])
    shoulder_omega = shoulder_axis_world * shoulder_dot
    elbow_omega = elbow_axis_world * elbow_dot

    return shoulder, elbow, tip, upper_frame, forearm_frame, shoulder_omega, elbow_omega


# -----------------------------------------------------------------------------
# Function: sample_velocity
# Inputs:
#   - pos: continuous 3D world-space sample position.
# Outputs:
#   - Interpolated fluid velocity at pos.
# Purpose:
#   - Samples the Eulerian velocity grid at arbitrary positions.
# Mathematics / theorem / principle:
#   - Trilinear interpolation: interpolate along x, then y, then z between the
#     eight neighboring grid-cell values.
# -----------------------------------------------------------------------------

@ti.func
def sample_velocity(pos):
    gx = clampf((pos[0] - domainMin) / dx - 0.5, 0.0, ti.cast(N - 1, ti.f32))
    gy = clampf((pos[1] - domainMin) / dx - 0.5, 0.0, ti.cast(N - 1, ti.f32))
    gz = clampf((pos[2] - domainMin) / dx - 0.5, 0.0, ti.cast(N - 1, ti.f32))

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


# -----------------------------------------------------------------------------
# Function: sample_pressure
# Inputs:
#   - pos: continuous 3D world-space sample position.
# Outputs:
#   - Interpolated scalar pressure at pos.
# Purpose:
#   - Samples the pressure grid at arbitrary positions for pressure-force terms.
# Mathematics / theorem / principle:
#   - Trilinear interpolation over the eight nearest scalar grid samples.
# -----------------------------------------------------------------------------

@ti.func
def sample_pressure(pos):
    gx = clampf((pos[0] - domainMin) / dx - 0.5, 0.0, ti.cast(N - 1, ti.f32))
    gy = clampf((pos[1] - domainMin) / dx - 0.5, 0.0, ti.cast(N - 1, ti.f32))
    gz = clampf((pos[2] - domainMin) / dx - 0.5, 0.0, ti.cast(N - 1, ti.f32))

    i0 = clampi(ti.cast(ti.floor(gx), ti.i32), 0, N - 1)
    j0 = clampi(ti.cast(ti.floor(gy), ti.i32), 0, N - 1)
    k0 = clampi(ti.cast(ti.floor(gz), ti.i32), 0, N - 1)
    i1 = clampi(i0 + 1, 0, N - 1)
    j1 = clampi(j0 + 1, 0, N - 1)
    k1 = clampi(k0 + 1, 0, N - 1)

    fx = gx - ti.cast(i0, ti.f32)
    fy = gy - ti.cast(j0, ti.f32)
    fz = gz - ti.cast(k0, ti.f32)

    c00 = pressure[i0, j0, k0] * (1.0 - fx) + pressure[i1, j0, k0] * fx
    c10 = pressure[i0, j1, k0] * (1.0 - fx) + pressure[i1, j1, k0] * fx
    c01 = pressure[i0, j0, k1] * (1.0 - fx) + pressure[i1, j0, k1] * fx
    c11 = pressure[i0, j1, k1] * (1.0 - fx) + pressure[i1, j1, k1] * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fz) + c1 * fz


# -----------------------------------------------------------------------------
# Function: neighbor_velocity
# Inputs:
#   - i, j, k: integer grid coordinates, possibly outside valid bounds.
# Outputs:
#   - Velocity at the clamped neighbor cell.
# Purpose:
#   - Supports finite-difference stencils without indexing outside the array.
# Mathematics / theorem / principle:
#   - Boundary clamping for finite-difference grid methods.
# -----------------------------------------------------------------------------

@ti.func
def neighbor_velocity(i, j, k):
    return velocity[clampi(i, 0, N - 1), clampi(j, 0, N - 1), clampi(k, 0, N - 1)]


# -----------------------------------------------------------------------------
# Function: neighbor_pressure
# Inputs:
#   - i, j, k: integer grid coordinates, possibly outside valid bounds.
# Outputs:
#   - Pressure at the clamped neighbor cell.
# Purpose:
#   - Supports pressure stencils at boundaries safely.
# Mathematics / theorem / principle:
#   - Boundary clamping for finite-difference Poisson/Jacobi updates.
# -----------------------------------------------------------------------------

@ti.func
def neighbor_pressure(i, j, k):
    return pressure[clampi(i, 0, N - 1), clampi(j, 0, N - 1), clampi(k, 0, N - 1)]


# -----------------------------------------------------------------------------
# Function: apply_container_boundary
# Inputs:
#   - v: candidate velocity vector.
#   - i, j, k: grid-cell indices.
# Outputs:
#   - Velocity modified near the tank boundary.
# Purpose:
#   - Enforces simple no-through-wall behavior and damping at domain edges.
# Mathematics / theorem / principle:
#   - Boundary condition approximation: normal velocity component is set to zero
#     and boundary-cell velocity is damped.
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# Function: speed_color
# Inputs:
#   - speed: scalar fluid speed magnitude.
# Outputs:
#   - RGB color vector used for velocity arrows.
# Purpose:
#   - Maps low/high speeds into a visible color gradient.
# Mathematics / theorem / principle:
#   - Linear interpolation/color mapping after normalizing speed to [0, 1].
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# Function: stamp_rotating_segment
# Inputs:
#   - v: current fluid velocity at grid point p.
#   - p: grid point position.
#   - a, b: segment endpoints.
#   - base_v: translational velocity of the link base.
#   - pivot0/pivot1/pivot2 and omega0/omega1/omega2: rotation centers and angular
#     velocities contributing to the link's solid-body motion.
# Outputs:
#   - Blended velocity after imposing the moving link's velocity.
# Purpose:
#   - Couples rotating robot arm segments to nearby fluid cells.
# Mathematics / theorem / principle:
#   - Closest point projection onto a line segment.
#   - Rigid body velocity: v_solid = v_base + omega cross (r - pivot).
#   - Immersed-boundary style velocity blending using signed distance weights.
# -----------------------------------------------------------------------------

@ti.func
def stamp_rotating_segment(v, p, a, b, base_v, pivot0, omega0, pivot1, omega1, pivot2, omega2):
    axis = b - a
    axis_len2 = ti.max(axis.dot(axis), 1.0e-6)
    h = clampf((p - a).dot(axis) / axis_len2, 0.0, 1.0)
    closest = a + h * axis

    sdf = (p - closest).norm() - armRadius
    w = smooth_stamp_weight(sdf)
    solid_v = (
        base_v
        + omega0.cross(closest - pivot0)
        + omega1.cross(closest - pivot1)
        + omega2.cross(closest - pivot2)
    )
    return v * (1.0 - w) + solid_v * w


# -----------------------------------------------------------------------------
# Function: stamp_moving_sphere
# Inputs:
#   - v: current fluid velocity.
#   - p: grid point position.
#   - center: sphere center.
#   - radius: sphere radius.
#   - center_velocity: sphere translational velocity.
# Outputs:
#   - Velocity blended toward the moving sphere velocity near/inside the sphere.
# Purpose:
#   - Couples spherical robot parts, like joints, to the fluid.
# Mathematics / theorem / principle:
#   - Sphere signed distance: sdf = ||p - center|| - radius.
#   - Velocity blend: v_new = (1 - w) v + w v_solid.
# -----------------------------------------------------------------------------

@ti.func
def stamp_moving_sphere(v, p, center, radius, center_velocity):
    sdf = (p - center).norm() - radius
    w = smooth_stamp_weight(sdf)
    return v * (1.0 - w) + center_velocity * w


# -----------------------------------------------------------------------------
# Function: link_solid_velocity
# Inputs:
#   - link: link index.
#   - point: world-space point on/near that link.
# Outputs:
#   - Solid-body velocity of that point on the link.
# Purpose:
#   - Computes the velocity used for hydrodynamic force and fluid stamping.
# Mathematics / theorem / principle:
#   - Rigid body kinematics: v = v_base + sum(omega_i cross (point - pivot_i)).
# -----------------------------------------------------------------------------

@ti.func
def link_solid_velocity(link, point):
    return (
        linkBaseVelocity[link]
        + linkOmega0[link].cross(point - linkPivot0[link])
        + linkOmega1[link].cross(point - linkPivot1[link])
        + linkOmega2[link].cross(point - linkPivot2[link])
    )


# -----------------------------------------------------------------------------
# Function: link_mass
# Inputs:
#   - link: link index.
# Outputs:
#   - Mass of that link, choosing upper-arm or forearm mass.
# Purpose:
#   - Provides mass values for center-of-mass and inertia calculations.
# Mathematics / theorem / principle:
#   - Piecewise parameter lookup based on link type.
# -----------------------------------------------------------------------------

@ti.func
def link_mass(link):
    mass = upperLinkMass
    if link % linksPerArm == 1:
        mass = forearmLinkMass
    return mass


# -----------------------------------------------------------------------------
# Function: link_length
# Inputs:
#   - link: link index.
# Outputs:
#   - Length of that link, choosing upper-arm or forearm length.
# Purpose:
#   - Provides geometry values for arm calculations.
# Mathematics / theorem / principle:
#   - Piecewise parameter lookup based on link type.
# -----------------------------------------------------------------------------

@ti.func
def link_length(link):
    length = upperArmLength
    if link % linksPerArm == 1:
        length = forearmLength
    return length


# -----------------------------------------------------------------------------
# Function: hydrodynamic_surface_force
# Inputs:
#   - point: surface sample point.
#   - solid_v: velocity of the robot surface at that point.
#   - axis_dir: direction along the link.
#   - side_axis: sideways direction of the fin/link frame.
#   - normal_axis: surface normal direction.
#   - area: effective wetted area.
#   - chord: characteristic length used for Reynolds number.
#   - t: simulation time.
# Outputs:
#   - force: approximate hydrodynamic force vector.
#   - alpha: angle of attack.
#   - reynolds: Reynolds number estimate.
#   - pressure_delta: sampled pressure difference across the surface normal.
# Purpose:
#   - Estimates lift, drag, pressure force, and turbulence-like forcing on fins.
# Mathematics / theorem / principle:
#   - Relative velocity: v_rel = v_solid - v_water.
#   - Reynolds number: Re = rho * |v| * L / mu.
#   - Dynamic pressure: q = 1/2 rho |v|^2.
#   - Drag: F_D = -v_hat * q * A * C_D.
#   - Lift approximation: C_L ≈ 2π alpha, clamped to avoid unrealistic forces.
#   - Uses Bernoulli-style pressure difference sampling for pressure force.
# -----------------------------------------------------------------------------

@ti.func
def hydrodynamic_surface_force(point, solid_v, axis_dir, side_axis, normal_axis, area, chord, t):
    water_v = sample_velocity(point)
    rel_v = solid_v - water_v
    speed = rel_v.norm()
    force = ti.Vector([0.0, 0.0, 0.0])
    alpha = 0.0
    reynolds = 0.0
    pressure_delta = sample_pressure(point + normal_axis * dx) - sample_pressure(point - normal_axis * dx)

    if speed > 1.0e-5:
        vhat = rel_v / speed
        n_dot = clampf(vhat.dot(normal_axis), -1.0, 1.0)
        alpha = ti.asin(n_dot)
        reynolds = fluidDensity * speed * ti.max(chord, 1.0e-4) / dynamicViscosity
        reynolds_transition = smoothstep01((reynolds - 2300.0) / 6000.0)
        skin_cf = 0.074 / ti.pow(ti.max(reynolds, 1.0), 0.20)
        sin_a = ti.abs(n_dot)
        cd = 0.09 + skin_cf + 1.85 * sin_a * sin_a + turbulenceGain * reynolds_transition
        cl = clampf(6.28318 * alpha, -1.35, 1.35) * (1.0 - 0.38 * reynolds_transition)
        q = 0.5 * fluidDensity * speed * speed

        drag = -vhat * (q * area * cd * hydroDragGain)
        lift_dir = safe_normalize(normal_axis - vhat * n_dot) * -sign_nonzero(n_dot)
        lift = lift_dir * (q * area * ti.abs(cl) * hydroLiftGain)
        pressure_force = -normal_axis * (pressure_delta * area * hdroPressureGain)

        turbulent_axis = safe_normalize(axis_dir.cross(vhat) + 0.45 * side_axis.cross(vhat))
        turbulent_phase = ti.sin(13.0 * point[0] + 17.0 * point[1] + 11.0 * point[2] + 5.0 * t)
        turbulent_force = turbulent_axis * (q * area * 0.045 * reynolds_transition * turbulent_phase)
        force = drag + lift + pressure_force + turbulent_force

    return force, alpha, reynolds, pressure_delta


# -----------------------------------------------------------------------------
# Function: stamp_fin_sheet
# Inputs:
#   - v: current fluid velocity at grid point p.
#   - p: grid point position.
#   - link: link index that owns the fin sheet.
#   - side_sign: +1 or -1, selecting one side of the link.
# Outputs:
#   - Fluid velocity after adding fin-induced impulse and vortex swirl.
# Purpose:
#   - Models flexible rubber fins pushing fluid, producing drag, pressure impulse,
#     vertical push, and edge/tip vortices.
# Mathematics / theorem / principle:
#   - Projection of p into a local fin sheet coordinate system.
#   - Reynolds-number-based turbulent boost.
#   - Impulse clamping: |impulse| <= finMaxImpluse.
#   - Vortex direction estimated by cross products around fin edges/tips.
# -----------------------------------------------------------------------------

@ti.func
def stamp_fin_sheet(v, p, link, side_sign):
    a = linkStart[link]
    b = linkEnd[link]
    axis = b - a
    length = ti.max(axis.norm(), 1.0e-5)
    axis_dir = axis / length
    side_axis = linkSideAxis[link]
    normal_axis = linkNormalAxis[link]
    open_amt = finOpen[link]

    rel = p - a
    x_raw = rel.dot(axis_dir)
    x_c = clampf(x_raw, 0.0, length)
    u = x_c / length
    taper = ti.sin(math.pi * u)
    width = finClosedWidth + finOpenWidth * open_amt * taper

    y_raw = side_sign * rel.dot(side_axis) - armRadius
    z_raw = rel.dot(normal_axis)
    y_c = clampf(y_raw, 0.0, width)
    z_c = clampf(z_raw, -finThickness, finThickness)

    closest = (
        a
        + axis_dir * x_c
        + side_axis * side_sign * (armRadius + y_c)
        + normal_axis * z_c
    )
    sdf = (p - closest).norm()
    w = smooth_stamp_weight(sdf)

    solid_v = link_solid_velocity(link, closest)
    rel_v = solid_v - v
    rel_speed = rel_v.norm()
    normal_speed = rel_v.dot(normal_axis)
    down_speed = ti.max(0.0, -solid_v[2])
    active_open = 0.15 + 0.85 * open_amt
    reynolds = fluidDensity * rel_speed * ti.max(width, finClosedWidth) / dynamicViscosity
    turbulent_boost = smoothstep01((reynolds - 2300.0) / 6000.0)
    pressure_delta = sample_pressure(closest + normal_axis * dx) - sample_pressure(closest - normal_axis * dx)

    drag_impulse = rel_v * finDragCoupling * (1.0 + 0.22 * turbulent_boost)
    pressure_impulse = normal_axis * (normal_speed * finNormalPressure * active_open)
    pressure_impulse += -normal_axis * (pressure_delta * hdroPressureGain * 0.08)
    vertical_push = ti.Vector([0.0, 0.0, -down_speed]) * (finNormalPressure * open_amt)
    impulse = (drag_impulse + pressure_impulse + vertical_push) * w * active_open
    impulse_len = impulse.norm()
    if impulse_len > finMaxImpluse:
        impulse = impulse / impulse_len * finMaxImpluse

    edge_center = (
        a
        + axis_dir * x_c
        + side_axis * side_sign * (armRadius + width)
    )
    edge_delta = p - edge_center
    edge_distance = edge_delta.norm()
    edge_w = smooth_stamp_weight(edge_distance - finVortexRadius) * open_amt
    swirl_dir = safe_normalize(axis_dir.cross(edge_delta))
    swirl = swirl_dir * (side_sign * finVortexGain * down_speed * edge_w)

    x_tip = 0.0
    if ti.abs(x_raw - length) < ti.abs(x_raw):
        x_tip = length
    tip_center = (
        a
        + axis_dir * x_tip
        + side_axis * side_sign * (armRadius + y_c)
    )
    tip_delta = p - tip_center
    tip_w = smooth_stamp_weight(tip_delta.norm() - finVortexRadius) * open_amt
    tip_swirl_dir = safe_normalize((side_axis * side_sign).cross(tip_delta))
    swirl += tip_swirl_dir * (finVortexGain * 0.75 * down_speed * tip_w)

    return v + impulse + swirl


# ------------------------------ Simulation pass ------------------------------


# -----------------------------------------------------------------------------
# Function / kernel: clear_all
# Inputs:
#   - None directly. Iterates over all grid cells.
# Outputs:
#   - None. Zeros velocity, pressure, source, and divergence fields in place.
# Purpose:
#   - Resets the fluid state before starting or restarting the simulation.
# Mathematics / theorem / principle:
#   - Initializes all state fields to the zero vector/scalar; no PDE is solved.
# -----------------------------------------------------------------------------

@ti.kernel
def clear_all():
    for i, j, k in velocity:
        velocity[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
        velocityNext[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
        velocitySource[i, j, k] = ti.Vector([0.0, 0.0, 0.0])
        pressure[i, j, k] = 0.0
        pressureNext[i, j, k] = 0.0
        divergence[i, j, k] = 0.0


# -----------------------------------------------------------------------------
# Function / kernel: reset_body_state
# Inputs:
#   - None directly.
# Outputs:
#   - None. Writes initial body, target, mass/inertia, and command fields.
# Purpose:
#   - Places the robot at its starting pose and creates the first target.
# Mathematics / theorem / principle:
#   - Solid sphere inertia approximation: I = 2/5 m r^2.
#   - Center of mass and buoyancy offsets create restoring torque later.
# -----------------------------------------------------------------------------

@ti.kernel
def reset_body_state():
    bodyPos[0] = ti.Vector([-1.10, -0.70, 0.0])
    bodyVelocity[0] = ti.Vector([0.0, 0.0, 0.0])
    bodyOrientation[0] = ti.Vector([0.0, 0.0, 0.0])
    bodyAngularVelocity[0] = ti.Vector([0.0, 0.0, 0.0])
    bodyAngularMomentum[0] = ti.Vector([0.0, 0.0, 0.0])
    bodyCenterOfMass[0] = bodyPos[0] + ti.Vector([0.0, 0.0, ballastOffsetZ])
    bodyCenterOfBouyancy[0] = bodyPos[0] + ti.Vector([0.0, 0.0, buoyancCenterOffsetZ])
    core_i = 0.4 * bodyCoreMass * sphereRadius * sphereRadius
    bodyInertiaDiag[0] = ti.Vector([core_i, core_i, core_i])
    bodyYaw[0] = 0.0
    bodyYawRate[0] = 0.0
    bodyCruiseCommand[0] = 0.85
    bodyTurnCommand[0] = 0.0
    sphereCenter[0] = bodyPos[0]
    targetMarker[0] = random_target_point()
    targetRefreshAt[0] = random_target_refresh_delay()


# -----------------------------------------------------------------------------
# Function / kernel: copy_velocity
# Inputs:
#   - dst: destination vector field.
#   - src: source vector field.
# Outputs:
#   - None. Copies src into dst in place.
# Purpose:
#   - Swaps or stores intermediate velocity fields during advection/diffusion.
# Mathematics / theorem / principle:
#   - Field assignment; supports iterative numerical schemes.
# -----------------------------------------------------------------------------

@ti.kernel
def copy_velocity(dst: ti.template(), src: ti.template()):
    for i, j, k in dst:
        dst[i, j, k] = src[i, j, k]


# -----------------------------------------------------------------------------
# Function / kernel: clear_pressure
# Inputs:
#   - None directly.
# Outputs:
#   - None. Sets pressure and pressureNext fields to zero.
# Purpose:
#   - Resets pressure before solving the projection step.
# Mathematics / theorem / principle:
#   - Initializes the pressure Poisson solver to a zero initial guess.
# -----------------------------------------------------------------------------

@ti.kernel
def clear_pressure():
    for i, j, k in pressure:
        pressure[i, j, k] = 0.0
        pressureNext[i, j, k] = 0.0


# -----------------------------------------------------------------------------
# Function / kernel: advect_velocity
# Inputs:
#   - None directly. Reads velocity field and writes velocitySource.
# Outputs:
#   - None. Stores semi-Lagrangian advected velocity in velocitySource.
# Purpose:
#   - Moves velocity through the fluid according to the velocity field itself.
# Mathematics / theorem / principle:
#   - Navier-Stokes advection term: Dv/Dt = partial v/partial t + (v dot grad)v.
#   - Semi-Lagrangian backtrace: x_prev = x - dt * v(x).
#   - Then sample v(x_prev) using interpolation and damping.
# -----------------------------------------------------------------------------

@ti.kernel
def advect_velocity():
    for i, j, k in velocity:
        p = cell_center(i, j, k)
        backtrace = p - dt * velocity[i, j, k]
        backtrace[0] = clampf(backtrace[0], domainMin + 0.5 * dx, domainMax - 0.5 * dx)
        backtrace[1] = clampf(backtrace[1], domainMin + 0.5 * dx, domainMax - 0.5 * dx)
        backtrace[2] = clampf(backtrace[2], domainMin + 0.5 * dx, domainMax - 0.5 * dx)
        velocitySource[i, j, k] = damping * sample_velocity(backtrace)


# -----------------------------------------------------------------------------
# Function / kernel: diffuse_jacobi
# Inputs:
#   - None directly. Reads velocitySource and neighboring velocity values.
# Outputs:
#   - None. Writes diffused velocity to velocityNext.
# Purpose:
#   - Applies viscosity by smoothing velocity over neighboring cells.
# Mathematics / theorem / principle:
#   - Viscous diffusion from Navier-Stokes: partial v/partial t = nu ∇²v.
#   - Implicit Jacobi update: v_new = (v_source + a * neighbor_sum)/(1 + 6a),
#     where a = dt * viscosity / dx^2.
# -----------------------------------------------------------------------------

@ti.kernel
def diffuse_jacobi():
    a = dt * viscosity / (dx * dx)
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
        v = (velocitySource[i, j, k] + a * lap_sum) * inv_denom
        velocityNext[i, j, k] = apply_container_boundary(v, i, j, k)


# -----------------------------------------------------------------------------
# Function / kernel: compute_divergence
# Inputs:
#   - None directly. Reads velocity field.
# Outputs:
#   - None. Writes scalar divergence field.
# Purpose:
#   - Measures how much fluid locally expands or compresses before projection.
# Mathematics / theorem / principle:
#   - Incompressible flow requires ∇ · v = 0.
#   - Central finite difference: div(v) ≈ (vx[i+1]-vx[i-1] + ...)/(2 dx).
# -----------------------------------------------------------------------------

@ti.kernel
def compute_divergence():
    for i, j, k in velocity:
        vx = neighbor_velocity(i + 1, j, k)[0] - neighbor_velocity(i - 1, j, k)[0]
        vy = neighbor_velocity(i, j + 1, k)[1] - neighbor_velocity(i, j - 1, k)[1]
        vz = neighbor_velocity(i, j, k + 1)[2] - neighbor_velocity(i, j, k - 1)[2]
        divergence[i, j, k] = 0.5 * (vx + vy + vz) / dx


# -----------------------------------------------------------------------------
# Function / kernel: pressure_jacobi
# Inputs:
#   - None directly. Reads pressure and divergence.
# Outputs:
#   - None. Writes next pressure estimate to pressureNext.
# Purpose:
#   - Iteratively solves pressure so velocity can be projected to divergence-free.
# Mathematics / theorem / principle:
#   - Pressure Poisson equation: ∇²p = divergence.
#   - 3D Jacobi stencil: p = (sum(neighbor pressures) - div * dx^2) / 6.
# -----------------------------------------------------------------------------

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
        pressureNext[i, j, k] = (p_sum - divergence[i, j, k] * dx * dx) / 6.0


# -----------------------------------------------------------------------------
# Function / kernel: copy_scalar_pressure
# Inputs:
#   - None directly. Reads pressureNext.
# Outputs:
#   - None. Copies pressureNext into pressure.
# Purpose:
#   - Advances the pressure Jacobi iteration.
# Mathematics / theorem / principle:
#   - Fixed-point iteration storage update for the Poisson solver.
# -----------------------------------------------------------------------------

@ti.kernel
def copy_scalar_pressure():
    for i, j, k in pressure:
        pressure[i, j, k] = pressureNext[i, j, k]


# -----------------------------------------------------------------------------
# Function / kernel: subtract_pressure_gradient
# Inputs:
#   - None directly. Reads velocity and pressure fields.
# Outputs:
#   - None. Updates velocity field in place.
# Purpose:
#   - Removes compressive/divergent velocity components from the fluid.
# Mathematics / theorem / principle:
#   - Helmholtz-Hodge projection: v_projected = v - ∇p.
#   - Central finite difference gradient: ∇p ≈ (p[i+1] - p[i-1])/(2 dx).
# -----------------------------------------------------------------------------

@ti.kernel
def subtract_pressure_gradient():
    for i, j, k in velocity:
        grad_p = ti.Vector(
            [
                neighbor_pressure(i + 1, j, k) - neighbor_pressure(i - 1, j, k),
                neighbor_pressure(i, j + 1, k) - neighbor_pressure(i, j - 1, k),
                neighbor_pressure(i, j, k + 1) - neighbor_pressure(i, j, k - 1),
            ]
        ) * (0.5 / dx)
        velocity[i, j, k] = apply_container_boundary(velocity[i, j, k] - grad_p, i, j, k)


# -----------------------------------------------------------------------------
# Function / kernel: update_body_dynamics
# Inputs:
#   - t: current simulation time.
# Outputs:
#   - None. Updates body position, velocity, orientation, angular velocity,
#     angular momentum, target commands, COM/COB, and link force diagnostics.
# Purpose:
#   - Computes robot motion from gravity, buoyancy, drag, arm/fin hydrodynamic
#     forces, target tracking, and rotational stabilization.
# Mathematics / theorem / principle:
#   - Newton's 2nd law: F = m a, so v += (F/m) dt and x += v dt.
#   - Rotational dynamics: torque = I alpha + omega cross (I omega).
#   - Buoyancy: F_b = rho_water * g * displaced_volume.
#   - Weight: F_g = m g downward.
#   - Quadratic drag: F_D = -1/2 rho |v|^2 C_D A v_hat.
#   - Parallel-axis theorem: I_total = I_cm + m d^2 for shifted link masses.
#   - Euler-angle rate mapping converts body angular velocity to roll/pitch/yaw
#     derivatives.
#   - Feedback control: heading error, distance error, and damping create cruise
#     and turn commands.
# -----------------------------------------------------------------------------

@ti.kernel
def update_body_dynamics(t: ti.f32):
    pos = bodyPos[0]
    vel = bodyVelocity[0]
    angles = bodyOrientation[0]
    rot = body_rotation()
    omega_world = bodyAngularVelocity[0]
    omega_body = rot.transpose() @ omega_world

    target = targetMarker[0]
    to_current_target = target - pos
    reroll_target = 0
    if to_current_target.norm() < targetReachedRadius:
        reroll_target = 1
    if t >= targetRefreshAt[0]:
        reroll_target = 1
    if reroll_target == 1:
        target = random_target_point()
        targetMarker[0] = target
        targetRefreshAt[0] = t + random_target_refresh_delay()

    to_target = target - pos
    desired_yaw = ti.atan2(to_target[1], to_target[0])
    heading_error = ti.atan2(ti.sin(desired_yaw - angles[2]), ti.cos(desired_yaw - angles[2]))
    target_distance = to_target.norm()
    turn_cmd = clampf(1.05 * heading_error - 0.42 * omega_body[2], -1.0, 1.0)
    cruise_cmd = clampf(0.42 + 0.35 * target_distance, 0.35, 1.08)

    bodyTurnCommand[0] = turn_cmd
    bodyCruiseCommand[0] = cruise_cmd

    total_mass = bodyCoreMass
    com_local_accum = ti.Vector([0.0, 0.0, ballastOffsetZ]) * bodyCoreMass
    average_flap_open = 0.0
    for link in ti.static(range(robotLinkCount)):
        center = 0.5 * (linkStart[link] + linkEnd[link])
        mass = link_mass(link)
        total_mass += mass
        com_local_accum += (rot.transpose() @ (center - pos)) * mass
        average_flap_open += finOpen[link]
    com_local = com_local_accum / total_mass
    average_flap_open *= 1.0 / robotLinkCount
    com_world = pos + rot @ com_local
    buoy_world = pos + rot @ ti.Vector([0.0, 0.0, buoyancCenterOffsetZ])

    core_i = 0.4 * bodyCoreMass * sphereRadius * sphereRadius
    core_d = ti.Vector([0.0, 0.0, ballastOffsetZ]) - com_local
    inertia = ti.Vector(
        [
            core_i + bodyCoreMass * (core_d[1] * core_d[1] + core_d[2] * core_d[2]),
            core_i + bodyCoreMass * (core_d[0] * core_d[0] + core_d[2] * core_d[2]),
            core_i + bodyCoreMass * (core_d[0] * core_d[0] + core_d[1] * core_d[1]),
        ]
    )
    for link in ti.static(range(robotLinkCount)):
        center = 0.5 * (linkStart[link] + linkEnd[link])
        axis = linkEnd[link] - linkStart[link]
        axis_len = ti.max(axis.norm(), 1.0e-5)
        axis_body = rot.transpose() @ (axis / axis_len)
        d = (rot.transpose() @ (center - pos)) - com_local
        mass = link_mass(link)
        rod_i = mass * axis_len * axis_len / 12.0
        inertia[0] += rod_i * (1.0 - axis_body[0] * axis_body[0]) + mass * (d[1] * d[1] + d[2] * d[2])
        inertia[1] += rod_i * (1.0 - axis_body[1] * axis_body[1]) + mass * (d[0] * d[0] + d[2] * d[2])
        inertia[2] += rod_i * (1.0 - axis_body[2] * axis_body[2]) + mass * (d[0] * d[0] + d[1] * d[1])
    inertia[0] = ti.max(inertia[0], 0.045)
    inertia[1] = ti.max(inertia[1], 0.045)
    inertia[2] = ti.max(inertia[2], 0.045)

    forward = rot @ ti.Vector([1.0, 0.0, 0.0])
    local_water = sample_velocity(pos)
    relative_body_velocity = vel - local_water
    total_force = ti.Vector([0.0, 0.0, -g * total_mass])
    buoyancy_force = ti.Vector([0.0, 0.0, fluidDensity * g * bodyDisplacedVolume])
    total_force += buoyancy_force
    total_torque = (buoy_world - com_world).cross(buoyancy_force)

    body_speed = relative_body_velocity.norm()
    if body_speed > 1.0e-5:
        body_vhat = relative_body_velocity / body_speed
        body_re = fluidDensity * body_speed * (2.0 * sphereRadius) / dynamicViscosity
        body_turbulence = smoothstep01((body_re - 2300.0) / 7000.0)
        body_cd = bodyShapeDrag + 0.20 * body_turbulence
        body_q = 0.5 * fluidDensity * body_speed * body_speed
        total_force += -body_vhat * (body_q * bodyRefArea * body_cd)
    total_force += -bodyDrag * total_mass * relative_body_velocity
    flap_float_force = total_mass * g * (
        finFloatGain * average_flap_open
        - finSinkGain * (1.0 - average_flap_open)
    )
    flap_float_force += (
        -finFloatDamping * total_mass * relative_body_velocity[2] * average_flap_open
    )
    total_force += ti.Vector([0.0, 0.0, flap_float_force])

    forward_control = smoothstep01(target_distance / 0.55)
    lateral_control = 0.40 * (target[1] - pos[1]) - 0.65 * relative_body_velocity[1]
    vertical_control = 0.34 * (target[2] - pos[2]) - 0.55 * relative_body_velocity[2]
    total_force += forward * (swimThrust * total_mass * cruise_cmd * forward_control)
    total_force += ti.Vector([0.0, lateral_control * total_mass, vertical_control * total_mass])

    for link in ti.static(range(robotLinkCount)):
        center = 0.5 * (linkStart[link] + linkEnd[link])
        axis = linkEnd[link] - linkStart[link]
        axis_len = ti.max(axis.norm(), 1.0e-5)
        axis_dir = axis / axis_len
        side_axis = linkSideAxis[link]
        normal_axis = linkNormalAxis[link]
        solid_v = link_solid_velocity(link, center)
        water_v = sample_velocity(center)
        rel_v = solid_v - water_v

        average_fin_width = finClosedWidth + 0.64 * finOpenWidth * finOpen[link]
        fin_area = 2.0 * axis_len * average_fin_width
        rod_area = 2.0 * armRadius * axis_len
        fin_force, alpha, re, pressure_delta = hydrodynamic_surface_force(
            center,
            solid_v,
            axis_dir,
            side_axis,
            normal_axis,
            fin_area,
            ti.max(average_fin_width, finClosedWidth),
            t,
        )

        rod_force = ti.Vector([0.0, 0.0, 0.0])
        rel_speed = rel_v.norm()
        if rel_speed > 1.0e-5:
            vhat = rel_v / rel_speed
            cross_flow = (rel_v - axis_dir * rel_v.dot(axis_dir)).norm() / rel_speed
            rod_re = fluidDensity * rel_speed * (2.0 * armRadius) / dynamicViscosity
            rod_turbulence = smoothstep01((rod_re - 2300.0) / 6000.0)
            rod_cd = 0.42 + 0.72 * cross_flow + 0.18 * rod_turbulence
            rod_q = 0.5 * fluidDensity * rel_speed * rel_speed
            rod_force = -vhat * (rod_q * rod_area * rod_cd * hydroDragGain)
            re = ti.max(re, rod_re)

        link_force = fin_force + rod_force
        force_len = link_force.norm()
        if force_len > maxLinkHydroForce:
            link_force = link_force / force_len * maxLinkHydroForce
        link_torque = (center - com_world).cross(link_force)

        linkHydroForce[link] = link_force
        linkHydroTorque[link] = link_torque
        linkAngleOfAttack[link] = alpha
        linkReynolds[link] = re
        linkPressureDelta[link] = pressure_delta

        total_force += link_force
        total_torque += link_torque

    roll_pitch_torque_body = ti.Vector(
        [
            -rollPitchRestore * angles[0] - bodyRotDamping * omega_body[0],
            -rollPitchRestore * angles[1] - bodyRotDamping * omega_body[1],
            swimYawThrust * turn_cmd - bodyYawDrag * omega_body[2],
        ]
    )
    torque_body = rot.transpose() @ total_torque + roll_pitch_torque_body
    angular_momentum_body = ti.Vector(
        [
            inertia[0] * omega_body[0],
            inertia[1] * omega_body[1],
            inertia[2] * omega_body[2],
        ]
    )
    gyro_torque = omega_body.cross(angular_momentum_body)
    angular_accel_body = ti.Vector(
        [
            (torque_body[0] - gyro_torque[0]) / inertia[0],
            (torque_body[1] - gyro_torque[1]) / inertia[1],
            (torque_body[2] - gyro_torque[2]) / inertia[2],
        ]
    )
    omega_body += angular_accel_body * dt
    omega_len = omega_body.norm()
    if omega_len > maxAngularSpeed:
        omega_body = omega_body / omega_len * maxAngularSpeed

    roll = angles[0]
    pitch = angles[1]
    cp = ti.cos(pitch)
    if ti.abs(cp) < 0.18:
        cp = sign_nonzero(cp) * 0.18
    tan_pitch = ti.sin(pitch) / cp
    roll_dot = omega_body[0] + ti.sin(roll) * tan_pitch * omega_body[1] + ti.cos(roll) * tan_pitch * omega_body[2]
    pitch_dot = ti.cos(roll) * omega_body[1] - ti.sin(roll) * omega_body[2]
    yaw_dot = (ti.sin(roll) * omega_body[1] + ti.cos(roll) * omega_body[2]) / cp
    angles += ti.Vector([roll_dot, pitch_dot, yaw_dot]) * dt
    angles[0] = clampf(angles[0], -0.85, 0.85)
    angles[1] = clampf(angles[1], -0.85, 0.85)

    accel = total_force / total_mass
    vel += accel * dt
    speed = vel.norm()
    if speed > maxBodySpeed:
        vel = vel / speed * maxBodySpeed

    pos += vel * dt

    low = domainMin + bodyWallMargin
    high = domainMax - bodyWallMargin
    for d in ti.static(range(3)):
        if pos[d] < low:
            pos[d] = low
            vel[d] = ti.abs(vel[d]) * 0.25
        elif pos[d] > high:
            pos[d] = high
            vel[d] = -ti.abs(vel[d]) * 0.25

    new_rot = rotation_from_euler(angles)
    bodyPos[0] = pos
    bodyVelocity[0] = vel
    bodyOrientation[0] = angles
    bodyAngularVelocity[0] = new_rot @ omega_body
    bodyAngularMomentum[0] = new_rot @ ti.Vector(
        [
            inertia[0] * omega_body[0],
            inertia[1] * omega_body[1],
            inertia[2] * omega_body[2],
        ]
    )
    bodyCenterOfMass[0] = pos + new_rot @ com_local
    bodyCenterOfBouyancy[0] = pos + new_rot @ ti.Vector([0.0, 0.0, buoyancCenterOffsetZ])
    bodyInertiaDiag[0] = inertia
    bodyYaw[0] = angles[2]
    bodyYawRate[0] = omega_body[2]
    sphereCenter[0] = pos


# -----------------------------------------------------------------------------
# Function / kernel: update_robot_state
# Inputs:
#   - t: current simulation time.
# Outputs:
#   - None. Updates joint positions, joint velocities, link endpoints, link axes,
#     link angular velocities, and fin opening amounts.
# Purpose:
#   - Converts commanded arm kinematics into the current robot geometry used by
#     hydrodynamics, collision/stamping, and rendering.
# Mathematics / theorem / principle:
#   - Rigid-body velocity: v_point = v_body + omega_body cross r + joint terms.
#   - Forward kinematics for a two-link serial chain.
#   - Fin open amount uses smoothstep based on downward link velocity.
# -----------------------------------------------------------------------------

@ti.kernel
def update_robot_state(t: ti.f32):
    zero = ti.Vector([0.0, 0.0, 0.0])
    body_pos = bodyPos[0]
    body_vel = bodyVelocity[0]
    body_omega = bodyAngularVelocity[0]
    sphereCenter[0] = body_pos

    for arm in range(armCount):
        (
            shoulder,
            elbow,
            tip,
            upper_frame,
            forearm_frame,
            shoulder_omega,
            elbow_omega,
        ) = arm_kinematics(arm, t)

        shoulder_velocity = body_vel + body_omega.cross(shoulder - body_pos)
        elbow_velocity = (
            body_vel
            + body_omega.cross(elbow - body_pos)
            + shoulder_omega.cross(elbow - shoulder)
        )
        tip_velocity = (
            body_vel
            + body_omega.cross(tip - body_pos)
            + shoulder_omega.cross(tip - shoulder)
            + elbow_omega.cross(tip - elbow)
        )
        upper_mid = 0.5 * (shoulder + elbow)
        forearm_mid = 0.5 * (elbow + tip)
        upper_mid_velocity = (
            body_vel
            + body_omega.cross(upper_mid - body_pos)
            + shoulder_omega.cross(upper_mid - shoulder)
        )
        forearm_mid_velocity = (
            body_vel
            + body_omega.cross(forearm_mid - body_pos)
            + shoulder_omega.cross(forearm_mid - shoulder)
            + elbow_omega.cross(forearm_mid - elbow)
        )

        joint_base = arm * 3
        jointCenter[joint_base] = shoulder
        jointCenter[joint_base + 1] = elbow
        jointCenter[joint_base + 2] = tip
        jointVelocities[joint_base] = shoulder_velocity
        jointVelocities[joint_base + 1] = elbow_velocity
        jointVelocities[joint_base + 2] = tip_velocity

        upper_link = arm * linksPerArm
        forearm_link = upper_link + 1

        linkStart[upper_link] = shoulder
        linkEnd[upper_link] = elbow
        linkBaseVelocity[upper_link] = body_vel
        linkPivot0[upper_link] = body_pos
        linkPivot1[upper_link] = shoulder
        linkPivot2[upper_link] = shoulder
        linkOmega0[upper_link] = body_omega
        linkOmega1[upper_link] = shoulder_omega
        linkOmega2[upper_link] = zero
        linkSideAxis[upper_link] = upper_frame @ ti.Vector([0.0, 1.0, 0.0])
        linkNormalAxis[upper_link] = upper_frame @ ti.Vector([0.0, 0.0, 1.0])
        finOpen[upper_link] = smoothstep01((-upper_mid_velocity[2] + 0.015) / finOpenSpeed)

        linkStart[forearm_link] = elbow
        linkEnd[forearm_link] = tip
        linkBaseVelocity[forearm_link] = body_vel
        linkPivot0[forearm_link] = body_pos
        linkPivot1[forearm_link] = shoulder
        linkPivot2[forearm_link] = elbow
        linkOmega0[forearm_link] = body_omega
        linkOmega1[forearm_link] = shoulder_omega
        linkOmega2[forearm_link] = elbow_omega
        linkSideAxis[forearm_link] = forearm_frame @ ti.Vector([0.0, 1.0, 0.0])
        linkNormalAxis[forearm_link] = forearm_frame @ ti.Vector([0.0, 0.0, 1.0])
        finOpen[forearm_link] = smoothstep01((-forearm_mid_velocity[2] + 0.015) / finOpenSpeed)


# -----------------------------------------------------------------------------
# Function / kernel: stamp_robot_velocity
# Inputs:
#   - None directly. Reads body, link, and joint state fields.
# Outputs:
#   - None. Modifies the velocity field in place.
# Purpose:
#   - Imposes robot body, arms, and joints onto nearby fluid cells so the swimmer
#     drives the surrounding water.
# Mathematics / theorem / principle:
#   - Immersed-boundary / solid-velocity stamping.
#   - Rigid body velocity: v = v_body + omega cross r.
#   - Signed-distance blending between fluid velocity and solid velocity.
# -----------------------------------------------------------------------------

@ti.kernel
def stamp_robot_velocity():
    body_pos = bodyPos[0]
    body_vel = bodyVelocity[0]
    body_omega = bodyAngularVelocity[0]

    for i, j, k in velocity:
        p = cell_center(i, j, k)
        v = velocity[i, j, k]

        body_sdf = (p - body_pos).norm() - sphereRadius
        body_w = smooth_stamp_weight(body_sdf)
        body_solid_v = body_vel + body_omega.cross(p - body_pos)
        v = v * (1.0 - body_w) + body_solid_v * body_w

        for link in ti.static(range(robotLinkCount)):
            v = stamp_rotating_segment(
                v,
                p,
                linkStart[link],
                linkEnd[link],
                linkBaseVelocity[link],
                linkPivot0[link],
                linkOmega0[link],
                linkPivot1[link],
                linkOmega1[link],
                linkPivot2[link],
                linkOmega2[link],
            )

        for arm in ti.static(range(armCount)):
            joint_base = arm * 3
            v = stamp_moving_sphere(
                v,
                p,
                jointCenter[joint_base + 1],
                jointRadius,
                jointVelocities[joint_base + 1],
            )
            v = stamp_moving_sphere(
                v,
                p,
                jointCenter[joint_base + 2],
                armRadius * 1.15,
                jointVelocities[joint_base + 2],
            )

        velocity[i, j, k] = apply_container_boundary(v, i, j, k)


# -----------------------------------------------------------------------------
# Function / kernel: apply_water_currents
# Inputs:
#   - t: current simulation time.
# Outputs:
#   - None. Adds procedural current acceleration to velocity field.
# Purpose:
#   - Creates background water motion/disturbance in the tank.
# Mathematics / theorem / principle:
#   - Time-varying sinusoidal forcing field added by explicit Euler integration:
#     v += current_acceleration * dt.
# -----------------------------------------------------------------------------

@ti.kernel
def apply_water_currents(t: ti.f32):
    for i, j, k in velocity:
        p = cell_center(i, j, k)
        current = ti.Vector(
            [
                0.70 * ti.sin(1.35 * p[1] + 0.62 * t)
                + 0.30 * ti.cos(1.10 * p[2] - 0.48 * t),
                0.42 * ti.sin(1.20 * p[2] + 0.55 * t)
                * ti.cos(1.10 * p[0] - 0.35 * t),
                0.36 * ti.sin(1.15 * p[0] + 0.75 * p[1] + 0.40 * t),
            ]
        ) * waterCurrentAccel
        velocity[i, j, k] = apply_container_boundary(velocity[i, j, k] + current * dt, i, j, k)


# -----------------------------------------------------------------------------
# Function / kernel: stamp_fin_hydrodynamics
# Inputs:
#   - None directly. Reads fin/link state and velocity field.
# Outputs:
#   - None. Updates velocity field with fin impulses.
# Purpose:
#   - Applies fluid momentum changes caused by all fin sheets.
# Mathematics / theorem / principle:
#   - Momentum impulse approximation from fin relative velocity and pressure.
#   - Calls stamp_fin_sheet() for both sides of each link.
# -----------------------------------------------------------------------------

@ti.kernel
def stamp_fin_hydrodynamics():
    for i, j, k in velocity:
        p = cell_center(i, j, k)
        v = velocity[i, j, k]

        for link in ti.static(range(robotLinkCount)):
            v = stamp_fin_sheet(v, p, link, 1.0)
            v = stamp_fin_sheet(v, p, link, -1.0)

        velocity[i, j, k] = apply_container_boundary(v, i, j, k)


# -----------------------------------------------------------------------------
# Function: project
# Inputs:
#   - None directly. Uses global fluid fields.
# Outputs:
#   - None. Updates velocity so it is approximately divergence-free.
# Purpose:
#   - Performs the pressure projection stage of an incompressible fluid solve.
# Mathematics / theorem / principle:
#   - Helmholtz-Hodge decomposition: any velocity field can be decomposed into a
#     divergence-free part plus a gradient field.
#   - Workflow: compute divergence -> solve ∇²p = div(v) -> subtract ∇p.
# -----------------------------------------------------------------------------

def project():
    compute_divergence()
    clear_pressure()
    for _ in range(pressureIters):
        pressure_jacobi()
        copy_scalar_pressure()
    subtract_pressure_gradient()


# -----------------------------------------------------------------------------
# Function: simulation_step
# Inputs:
#   - t: current simulation time.
# Outputs:
#   - None. Advances robot and fluid fields by one time step.
# Purpose:
#   - Runs one full coupled robot-fluid update including kinematics, body motion,
#     currents, robot/fin stamping, advection, diffusion, and projection.
# Mathematics / theorem / principle:
#   - Operator splitting for Navier-Stokes: external forces/coupling, advection,
#     diffusion, then pressure projection.
#   - Explicit time stepping is used for body dynamics and forcing.
# -----------------------------------------------------------------------------

def simulation_step(t):
    update_robot_state(t)
    update_body_dynamics(t)
    update_robot_state(t)
    apply_water_currents(t)
    stamp_robot_velocity()
    stamp_fin_hydrodynamics()
    advect_velocity()
    copy_velocity(velocity, velocitySource)

    for _ in range(diffuseIters):
        diffuse_jacobi()
        copy_velocity(velocity, velocityNext)

    apply_water_currents(t)
    stamp_fin_hydrodynamics()
    project()
    stamp_robot_velocity()


# ------------------------------ Render geometry ------------------------------


# -----------------------------------------------------------------------------
# Function / kernel: init_render_fields
# Inputs:
#   - None directly.
# Outputs:
#   - None. Initializes arrow indices and tank boundary box geometry.
# Purpose:
#   - Prepares static rendering buffers for velocity arrows and the simulation box.
# Mathematics / theorem / principle:
#   - Defines vertices and edge-index pairs for an axis-aligned bounding box.
# -----------------------------------------------------------------------------

@ti.kernel
def init_render_fields():
    for i in arrowIndices:
        arrowIndices[i] = i

    boxVertices[0] = ti.Vector([domainMin, domainMin, domainMin])
    boxVertices[1] = ti.Vector([domainMax, domainMin, domainMin])
    boxVertices[2] = ti.Vector([domainMax, domainMax, domainMin])
    boxVertices[3] = ti.Vector([domainMin, domainMax, domainMin])
    boxVertices[4] = ti.Vector([domainMin, domainMin, domainMax])
    boxVertices[5] = ti.Vector([domainMax, domainMin, domainMax])
    boxVertices[6] = ti.Vector([domainMax, domainMax, domainMax])
    boxVertices[7] = ti.Vector([domainMin, domainMax, domainMax])

    edges = ti.Vector(
        [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6,
         6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7,]
    )
    for i in ti.static(range(boxIndexCount)):
        boxIndices[i] = edges[i]


# -----------------------------------------------------------------------------
# Function / kernel: update_velocity_arrows
# Inputs:
#   - None directly. Reads velocity field.
# Outputs:
#   - None. Writes arrow vertices and colors for rendering.
# Purpose:
#   - Converts sampled fluid velocities into line segments shown in the GUI.
# Mathematics / theorem / principle:
#   - Vector visualization: arrow_end = cell_center + scaled_velocity.
#   - Magnitudes are capped to avoid overly long arrows.
# -----------------------------------------------------------------------------

@ti.kernel
def update_velocity_arrows():
    for a in range(arrowCount):
        sx = a % arrowSamples
        sy = (a // arrowSamples) % arrowSamples
        sz = a // (arrowSamples * arrowSamples)

        i = clampi(sx * arrowStride + arrowStride // 2, 0, N - 1)
        j = clampi(sy * arrowStride + arrowStride // 2, 0, N - 1)
        k = clampi(sz * arrowStride + arrowStride // 2, 0, N - 1)

        p = cell_center(i, j, k)
        v = velocity[i, j, k]
        speed = v.norm()
        arrow = v * arrowScale
        length = arrow.norm()
        if length > arrowMaxLength:
            arrow = arrow / length * arrowMaxLength

        color = speed_color(speed)
        arrowVertices[2 * a] = p
        arrowVertices[2 * a + 1] = p + arrow
        arrowColors[2 * a] = color * 0.55
        arrowColors[2 * a + 1] = color


# -----------------------------------------------------------------------------
# Function / kernel: update_robot_mesh
# Inputs:
#   - t: current simulation time.
# Outputs:
#   - None. Writes rodVertices for the arm mesh.
# Purpose:
#   - Builds cylindrical arm geometry around each simulated link for rendering.
# Mathematics / theorem / principle:
#   - Parametric cylinder surface: local = [u*length, r*cos(theta), r*sin(theta)].
#   - Transforms local cylinder points by the link frame into world space.
# -----------------------------------------------------------------------------

@ti.kernel
def update_robot_mesh(t: ti.f32):
    for v in range(rodVerticeCount):
        link_id = v // rodVerticesPerLink
        local_v = v - link_id * rodVerticesPerLink
        arm = link_id // linksPerArm
        link = link_id - arm * linksPerArm

        seg = local_v // rodSide
        side = local_v - seg * rodSide

        u = ti.cast(seg, ti.f32) / ti.cast(rodSegment - 1, ti.f32)
        theta = 2.0 * math.pi * ti.cast(side, ti.f32) / ti.cast(rodSide, ti.f32)
        cross_section = ti.Vector([0.0, armRadius * ti.cos(theta), armRadius * ti.sin(theta)])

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
        length = upperArmLength
        if link == 1:
            origin = elbow
            frame = forearm_frame
            length = forearmLength

        local = ti.Vector([u * length, 0.0, 0.0]) + cross_section
        rodVertices[v] = origin + frame @ local


# -----------------------------------------------------------------------------
# Function / kernel: update_fin_mesh
# Inputs:
#   - None directly. Reads link endpoints, axes, fin opening, and force diagnostics.
# Outputs:
#   - None. Writes finVertices and finColors.
# Purpose:
#   - Builds visible fin sheet geometry and colors it based on hydrodynamic load.
# Mathematics / theorem / principle:
#   - Fin width tapers as sin(pi*u), making the sheet wider near the middle.
#   - Load color blends pressure, angle-of-attack, and Reynolds-number indicators.
# -----------------------------------------------------------------------------

@ti.kernel
def update_fin_mesh():
    for v in range(finVerticeCount):
        patch_id = v // finVerticesPerPatch
        local_v = v - patch_id * finVerticesPerPatch
        link_id = patch_id // 2
        side_id = patch_id - link_id * 2

        seg = local_v // 2
        across = local_v - seg * 2
        side_sign = 1.0
        if side_id == 0:
            side_sign = -1.0

        a = linkStart[link_id]
        b = linkEnd[link_id]
        axis = b - a
        length = ti.max(axis.norm(), 1.0e-5)
        axis_dir = axis / length
        side_axis = linkSideAxis[link_id]
        normal_axis = linkNormalAxis[link_id]

        u = ti.cast(seg, ti.f32) / ti.cast(finSegments - 1, ti.f32)
        taper = ti.sin(math.pi * u)
        open_amt = finOpen[link_id]
        width = finClosedWidth + finOpenWidth * open_amt * taper
        span = 0.0
        camber = 0.0
        if across == 1:
            span = width
            camber = -finCamber * open_amt * taper
        else:
            camber = -0.18 * finCamber * open_amt * taper

        finVertices[v] = (
            a
            + axis_dir * (u * length)
            + side_axis * side_sign * (armRadius + span)
            + normal_axis * camber
        )
        pressure_heat = clampf(ti.abs(linkPressureDelta[link_id]) * 4.5, 0.0, 1.0)
        attack_heat = clampf(ti.abs(linkAngleOfAttack[link_id]) / 0.85, 0.0, 1.0)
        reynolds_heat = clampf(linkReynolds[link_id] / 9000.0, 0.0, 1.0)
        load_heat = clampf(0.45 * pressure_heat + 0.35 * attack_heat + 0.20 * reynolds_heat, 0.0, 1.0)
        open_color = ti.Vector([1.0, 0.62, 0.08]) * (1.0 - load_heat) + ti.Vector([1.0, 0.08, 0.03]) * load_heat
        closed_color = ti.Vector([0.02, 0.58, 0.92])
        finColors[v] = closed_color * (1.0 - open_amt) + open_color * open_amt


# -----------------------------------------------------------------------------
# Function: init_rod_indices
# Inputs:
#   - None directly. Uses rod mesh constants.
# Outputs:
#   - None. Fills rodIndices with triangle indices.
# Purpose:
#   - Creates triangle connectivity for cylindrical arm link meshes.
# Mathematics / theorem / principle:
#   - Quad-to-two-triangles tessellation on adjacent cylinder rings.
# -----------------------------------------------------------------------------

def init_rod_indices():
    for link_id in range(robotLinkCount):
        vertex_offset = link_id * rodVerticesPerLink
        index_offset = link_id * rodIndicesPerLink
        n = index_offset

        for seg in range(rodSegment - 1):
            for side in range(rodSide):
                a = vertex_offset + seg * rodSide + side
                b = vertex_offset + seg * rodSide + (side + 1) % rodSide
                c = vertex_offset + (seg + 1) * rodSide + side
                d = vertex_offset + (seg + 1) * rodSide + (side + 1) % rodSide

                rodIndices[n] = a
                rodIndices[n + 1] = c
                rodIndices[n + 2] = b
                rodIndices[n + 3] = b
                rodIndices[n + 4] = c
                rodIndices[n + 5] = d
                n += 6


# -----------------------------------------------------------------------------
# Function: init_fin_indices
# Inputs:
#   - None directly. Uses fin mesh constants.
# Outputs:
#   - None. Fills finIndices with triangle indices.
# Purpose:
#   - Creates triangle connectivity for rectangular/ribbon fin sheet meshes.
# Mathematics / theorem / principle:
#   - Strip tessellation: each segment quad becomes two triangles.
# -----------------------------------------------------------------------------

def init_fin_indices():
    for patch_id in range(finPatchCount):
        vertex_offset = patch_id * finVerticesPerPatch
        index_offset = patch_id * finIndicesPerPatch
        n = index_offset

        for seg in range(finSegments - 1):
            a = vertex_offset + seg * 2
            b = vertex_offset + seg * 2 + 1
            c = vertex_offset + (seg + 1) * 2
            d = vertex_offset + (seg + 1) * 2 + 1

            finIndices[n] = a
            finIndices[n + 1] = c
            finIndices[n + 2] = b
            finIndices[n + 3] = b
            finIndices[n + 4] = c
            finIndices[n + 5] = d
            n += 6


# ----------------------------------- Main ------------------------------------


# -----------------------------------------------------------------------------
# Function: initialize
# Inputs:
#   - None directly.
# Outputs:
#   - None. Initializes simulation, robot state, and render buffers.
# Purpose:
#   - Performs full startup/reset sequence used by GUI and headless test.
# Mathematics / theorem / principle:
#   - No new equation; organizes initialization of fluid fields, body state,
#     geometry indices, and first render buffers.
# -----------------------------------------------------------------------------

def initialize():
    clear_all()
    reset_body_state()
    init_render_fields()
    init_rod_indices()
    init_fin_indices()
    update_robot_state(0.0)
    update_robot_mesh(0.0)
    update_fin_mesh()
    update_velocity_arrows()


# -----------------------------------------------------------------------------
# Function: run_headless_test
# Inputs:
#   - None directly. Uses global settings from ARGS.
# Outputs:
#   - None returned. Prints body position, speed, roll, and pitch after test steps.
# Purpose:
#   - Runs a short non-graphical simulation to verify kernels and dynamics compile.
# Mathematics / theorem / principle:
#   - Advances the same coupled simulation_step() equations for a small number of
#     time steps and reports summary state values.
# -----------------------------------------------------------------------------

def run_headless_test():
    initialize()
    t = 0.0
    for _ in range(8):
        simulation_step(t)
        t += dt
    update_robot_state(t)
    update_robot_mesh(t)
    update_fin_mesh()
    update_velocity_arrows()
    pos = bodyPos.to_numpy()[0]
    vel = bodyVelocity.to_numpy()[0]
    angles = bodyOrientation.to_numpy()[0]
    print(
        f"Headless swimmer test completed on {N}^3 grid. "
        f"body_pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}), "
        f"speed={math.sqrt(float(vel.dot(vel))):.3f}, "
        f"roll={math.degrees(float(angles[0])):.1f} deg, "
        f"pitch={math.degrees(float(angles[1])):.1f} deg"
    )


# -----------------------------------------------------------------------------
# Function: run_gui
# Inputs:
#   - None directly. Uses global settings and Taichi UI.
# Outputs:
#   - None returned. Opens an interactive rendering window.
# Purpose:
#   - Runs the main visual simulation loop with camera controls, pause, reset,
#     scene lighting, body/fin meshes, particles, and velocity arrows.
# Mathematics / theorem / principle:
#   - Repeated explicit time integration: for each rendered frame, call
#     simulation_step(t) one or more times and advance t by dt.
# -----------------------------------------------------------------------------

def run_gui():
    print(
        f"Preparing Taichi kernels on {N}^3 grid in a {domainSize:.1f}^3 field "
        f"({pressureIters} pressure iterations, {diffuseIters} diffusion iterations)."
    )
    initialize()
    if ARGS.warmup:
        simulation_step(0.0)
        initialize()
    print("Opening GGUI window. Use right mouse drag to orbit, Space to pause, R to reset.")

    window = ti.ui.Window("3D Eulerian fluid: arm-driven swimmer", (1280, 760), vsync=True)
    canvas = window.get_canvas()
    scene = window.get_scene()
    camera = ti.ui.Camera()
    camera.position(4.0, 2.8, 4.0)
    camera.lookat(0.0, 0.0, 0.0)
    camera.up(0.0, 0.0, 1.0)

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

        camera.track_user_inputs(window, movement_speed=0.055, hold_key=ti.ui.RMB)

        if not paused:
            for _ in range(substepsPerFrame):
                simulation_step(t)
                t += dt

        update_robot_state(t)
        update_robot_mesh(t)
        update_fin_mesh()
        update_velocity_arrows()

        scene.set_camera(camera)
        scene.ambient_light((0.22, 0.28, 0.34))
        scene.point_light(pos=(2.3, 3.0, 2.6), color=(1.0, 0.94, 0.82))
        scene.point_light(pos=(-2.3, -1.2, -1.8), color=(0.12, 0.35, 0.7))

        scene.lines(
            boxVertices,
            width=1.0,
            indices=boxIndices,
            color=(0.24, 0.34, 0.42),
        )
        scene.lines(
            arrowVertices,
            width=1.25,
            indices=arrowIndices,
            per_vertex_color=arrowColors,
        )
        scene.particles(targetMarker, radius=0.055, color=(0.25, 0.95, 0.65))
        scene.particles(sphereCenter, radius=sphereRadius, color=(0.78, 0.83, 0.86))
        scene.particles(bodyCenterOfMass, radius=0.035, color=(1.0, 0.18, 0.12))
        scene.particles(bodyCenterOfBouyancy, radius=0.030, color=(0.20, 0.72, 1.0))
        scene.mesh(rodVertices, indices=rodIndices, color=(0.88, 0.56, 0.20), two_sided=True)
        scene.mesh(finVertices, indices=finIndices, per_vertex_color=finColors, two_sided=True)
        scene.particles(jointCenter, radius=jointRadius, color=(0.94, 0.78, 0.32))

        canvas.set_background_color((0.015, 0.025, 0.035))
        canvas.scene(scene)
        window.show()


if __name__ == "__main__":
    if ARGS.headless_test:
        run_headless_test()
    else:
        run_gui()
