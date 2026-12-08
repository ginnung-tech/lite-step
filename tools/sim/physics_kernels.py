"""The kernels of ``ginnung.physics`` (sim-solver 1.14): NVIDIA Warp, the same code on a CUDA GPU or the CPU.

One lattice of cubes of side ``h``. Every cell holds a temperature; a cell is air (``kind`` 0), a solved
solid (1) or a solid held at a temperature (2). The air's velocity lives on the cells' faces (a staggered
grid): ``u`` on the x faces, shape (nx+1, ny, nz), ``v`` on the y faces, ``w`` on the z faces. Positions
inside a kernel are in cells: the cell (i, j, k) spans [i, i+1) x [j, j+1) x [k, k+1).

Every step is unconditionally stable: semi-Lagrangian advection, implicit diffusion by Jacobi sweeps (each
sweep a weighted mean, so it never overshoots), a pressure projection by conjugate gradients, and an
implicit surface layer. A long step loses detail, never the run.

Face directions: 0 is -x, 1 +x, 2 -y, 3 +y, 4 -z, 5 +z (``2 * axis + (1 if positive)``).
"""
from __future__ import annotations

import warp as wp

SIGMA = 5.670374419e-8
LAYER = 8                    # nodes in a face's surface layer
RAYS = 64                    # rays per face for radiation

vec8 = wp.types.vector(length=LAYER, dtype=wp.float32)


@wp.func
def inside(i: int, j: int, k: int, nx: int, ny: int, nz: int) -> bool:
    return i >= 0 and j >= 0 and k >= 0 and i < nx and j < ny and k < nz


@wp.func
def step_of(d: int) -> wp.vec3i:
    if d == 0:
        return wp.vec3i(-1, 0, 0)
    if d == 1:
        return wp.vec3i(1, 0, 0)
    if d == 2:
        return wp.vec3i(0, -1, 0)
    if d == 3:
        return wp.vec3i(0, 1, 0)
    if d == 4:
        return wp.vec3i(0, 0, -1)
    return wp.vec3i(0, 0, 1)


# ------------------------------------------------------------------------------------------ sampling

@wp.func
def sample_face(a: wp.array3d(dtype=float), x: float, y: float, z: float, axis: int, outside: float) -> float:
    """Trilinear value of a face array at a point (in cells). ``axis`` is the face array's own axis: its
    values sit at integer coordinates along it and at half-integers across. Beyond the array's ends the
    value is ``outside`` (the wind coming in, or still air)."""
    nx = a.shape[0]
    ny = a.shape[1]
    nz = a.shape[2]
    fx = x - 0.5
    fy = y - 0.5
    fz = z - 0.5
    if axis == 0:
        fx = x
    if axis == 1:
        fy = y
    if axis == 2:
        fz = z
    if fx < -0.5 or fy < -0.5 or fx > float(nx) - 0.5 or fy > float(ny) - 0.5 or fz > float(nz) - 0.5:
        return outside
    fx = wp.clamp(fx, 0.0, float(nx - 1))
    fy = wp.clamp(fy, 0.0, float(ny - 1))
    fz = wp.clamp(fz, 0.0, float(nz - 1))
    i0 = wp.min(int(fx), nx - 2)
    j0 = wp.min(int(fy), ny - 2)
    k0 = wp.min(int(fz), nz - 2)
    i0 = wp.max(i0, 0)
    j0 = wp.max(j0, 0)
    k0 = wp.max(k0, 0)
    i1 = wp.min(i0 + 1, nx - 1)
    j1 = wp.min(j0 + 1, ny - 1)
    k1 = wp.min(k0 + 1, nz - 1)
    tx = wp.clamp(fx - float(i0), 0.0, 1.0)
    ty = wp.clamp(fy - float(j0), 0.0, 1.0)
    tz = wp.clamp(fz - float(k0), 0.0, 1.0)
    c00 = a[i0, j0, k0] * (1.0 - tx) + a[i1, j0, k0] * tx
    c10 = a[i0, j1, k0] * (1.0 - tx) + a[i1, j1, k0] * tx
    c01 = a[i0, j0, k1] * (1.0 - tx) + a[i1, j0, k1] * tx
    c11 = a[i0, j1, k1] * (1.0 - tx) + a[i1, j1, k1] * tx
    c0 = c00 * (1.0 - ty) + c10 * ty
    c1 = c01 * (1.0 - ty) + c11 * ty
    return c0 * (1.0 - tz) + c1 * tz


@wp.func
def velocity_at(u: wp.array3d(dtype=float), v: wp.array3d(dtype=float), w: wp.array3d(dtype=float),
                p: wp.vec3, wind: wp.vec3, ground_wind: float, zref: float) -> wp.vec3:
    """The air's velocity at a point (cells per second is velocity over h: callers scale)."""
    zs = wp.max(p[2] * zref, ground_wind)
    prof = wp.pow(zs / 10.0, 0.2)
    return wp.vec3(sample_face(u, p[0], p[1], p[2], 0, wind[0] * prof),
                   sample_face(v, p[0], p[1], p[2], 1, wind[1] * prof),
                   sample_face(w, p[0], p[1], p[2], 2, 0.0))


# ------------------------------------------------------------------------------------------ advection

@wp.func
def value_at(c: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8), i: int, j: int, k: int,
             own: float, ambient: float) -> float:
    """A cell's value for a face's reconstruction: beyond the open sides and top ``ambient``, below the
    ground or in a solid ``own`` (no slope against a wall)."""
    nx = c.shape[0]
    ny = c.shape[1]
    nz = c.shape[2]
    if k < 0:
        return own
    if i < 0 or j < 0 or i >= nx or j >= ny or k >= nz:
        return ambient
    if kind[i, j, k] != wp.int8(0):
        return own
    return c[i, j, k]


@wp.kernel
def face_flux(c: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8), vel: wp.array3d(dtype=float), axis: int,
              courant: float, ambient: float, open_: wp.array3d(dtype=float), flux: wp.array3d(dtype=float)):
    """The amount a face passes, ``open x velocity x value``: the value from the cell upwind, second order with a
    van Leer limiter (no new highs or lows); from beyond an open side or the top, ``ambient``. ``open_`` is the
    share of the face air passes through (1, or less across a gap smaller than a cell: ``open_faces``).
    ``courant`` is the sub-step over the cell size (s/m)."""
    i, j, k = wp.tid()
    uf = vel[i, j, k] * open_[i, j, k]
    if wp.abs(uf) < 1.0e-30:        # no flow through the face (a shut face, or still air)
        flux[i, j, k] = 0.0
        return
    nx = c.shape[0]
    ny = c.shape[1]
    nz = c.shape[2]
    st = wp.vec3i(0, 0, 0)
    if axis == 0:
        st = wp.vec3i(1, 0, 0)
    if axis == 1:
        st = wp.vec3i(0, 1, 0)
    if axis == 2:
        st = wp.vec3i(0, 0, 1)
    # the cells below (lo) and above (hi) the face along its axis
    lo = wp.vec3i(i, j, k) - st
    hi = wp.vec3i(i, j, k)
    up = lo
    down = hi
    sgn = 1
    if uf < 0.0:
        up = hi
        down = lo
        sgn = -1
    if not inside(up[0], up[1], up[2], nx, ny, nz):
        if up[2] < 0:
            flux[i, j, k] = 0.0
        else:
            flux[i, j, k] = uf * ambient
        return
    cu = c[up[0], up[1], up[2]]
    uu = up - st * sgn
    cuu = value_at(c, kind, uu[0], uu[1], uu[2], cu, ambient)
    cd = value_at(c, kind, down[0], down[1], down[2], cu, ambient)
    d1 = cu - cuu
    d2 = cd - cu
    slope = float(0.0)
    if d1 * d2 > 0.0:
        slope = 2.0 * d1 * d2 / (d1 + d2)
    nu = wp.min(wp.abs(vel[i, j, k]) * courant, 1.0)
    flux[i, j, k] = uf * (cu + 0.5 * (1.0 - nu) * slope)


@wp.kernel
def apply_flux(c: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8), fx: wp.array3d(dtype=float),
               fy: wp.array3d(dtype=float), fz: wp.array3d(dtype=float), u: wp.array3d(dtype=float),
               v: wp.array3d(dtype=float), w: wp.array3d(dtype=float), ax: wp.array3d(dtype=float),
               ay: wp.array3d(dtype=float), az: wp.array3d(dtype=float), courant: float, carried_by_gas: float):
    """``c -= dt / h x (what leaves - what comes in)`` for an air cell: what one cell loses its neighbour gains, so
    an amount per m3 (oxygen, fuel, soot, kg/m3) is conserved exactly, expanding gas or not. For a property of
    the gas itself (its temperature, ``carried_by_gas`` 1) the low-Mach part ``+ dt c div u`` is added: where
    heated gas expands the value goes with it instead of being thinned (the advective form, ``Dc/Dt = 0``)."""
    i, j, k = wp.tid()
    if kind[i, j, k] != wp.int8(0):
        return
    net = fx[i + 1, j, k] - fx[i, j, k] + fy[i, j + 1, k] - fy[i, j, k] + fz[i, j, k + 1] - fz[i, j, k]
    div = open_div(u, v, w, ax, ay, az, i, j, k)
    c[i, j, k] = c[i, j, k] - courant * (net - carried_by_gas * c[i, j, k] * div)


@wp.kernel
def to_heat(t: wp.array3d(dtype=float), rho: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8),
            out: wp.array3d(dtype=float)):
    """``rho T`` of each air cell: the heat the air carries (per cp), so mixing weighs temperature by mass."""
    i, j, k = wp.tid()
    if kind[i, j, k] == wp.int8(0):
        out[i, j, k] = rho[i, j, k] * t[i, j, k]


@wp.kernel
def from_heat(rt: wp.array3d(dtype=float), rho: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8),
              t: wp.array3d(dtype=float)):
    """The temperature of each air cell from the heat and the gas carried: ``T = (rho T) / rho``."""
    i, j, k = wp.tid()
    if kind[i, j, k] == wp.int8(0):
        t[i, j, k] = rt[i, j, k] / rho[i, j, k]


@wp.kernel
def fastest(u: wp.array3d(dtype=float), v: wp.array3d(dtype=float), w: wp.array3d(dtype=float),
            kind: wp.array3d(dtype=wp.int8), out: wp.array(dtype=float)):
    """The most any air cell sends out through all its faces together (m/s). An expanding cell sends out through
    all six; limited face by face it could send out several times what it holds and go below nothing (2026-12-08:
    a fire then burnt half again the fuel it was given)."""
    i, j, k = wp.tid()
    if kind[i, j, k] != wp.int8(0):
        return
    o = wp.max(-u[i, j, k], 0.0) + wp.max(u[i + 1, j, k], 0.0) + wp.max(-v[i, j, k], 0.0) + wp.max(v[i, j + 1, k], 0.0)         + wp.max(-w[i, j, k], 0.0) + wp.max(w[i, j, k + 1], 0.0)
    wp.atomic_max(out, 0, o)


@wp.kernel
def advect_face(a: wp.array3d(dtype=float), axis: int,
                u: wp.array3d(dtype=float), v: wp.array3d(dtype=float), w: wp.array3d(dtype=float),
                dt_over_h: float, wind: wp.vec3, ground_wind: float, h: float, out: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    p = wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5)
    if axis == 0:
        p = wp.vec3(float(i), float(j) + 0.5, float(k) + 0.5)
    if axis == 1:
        p = wp.vec3(float(i) + 0.5, float(j), float(k) + 0.5)
    if axis == 2:
        p = wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k))
    v0 = velocity_at(u, v, w, p, wind, ground_wind, h)
    mid = p - 0.5 * dt_over_h * v0
    v1 = velocity_at(u, v, w, mid, wind, ground_wind, h)
    back = p - dt_over_h * v1
    zs = wp.max(back[2] * h, ground_wind)
    prof = wp.pow(zs / 10.0, 0.2)
    outside = float(0.0)
    if axis == 0:
        outside = wind[0] * prof
    if axis == 1:
        outside = wind[1] * prof
    out[i, j, k] = sample_face(a, back[0], back[1], back[2], axis, outside)


# ------------------------------------------------------------------------------------------ forces

@wp.kernel
def buoyancy(w: wp.array3d(dtype=float), t: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8),
             dt: float, ambient_k: float):
    """``w += dt g (1 - T_ref / T)`` on every z face between two air cells (or above the top air cell)."""
    i, j, k = wp.tid()
    nz = t.shape[2]
    if k == 0:
        return
    below = kind[i, j, k - 1]
    if below != wp.int8(0):
        return
    tf = t[i, j, k - 1] + 273.15
    if k < nz:
        if kind[i, j, k] != wp.int8(0):
            return
        tf = 0.5 * (t[i, j, k - 1] + t[i, j, k]) + 273.15
    w[i, j, k] = w[i, j, k] + dt * 9.81 * (1.0 - ambient_k / tf)


@wp.kernel
def eddy_viscosity(u: wp.array3d(dtype=float), v: wp.array3d(dtype=float), w: wp.array3d(dtype=float),
                   kind: wp.array3d(dtype=wp.int8), h: float, cs: float, nu_mol: float,
                   nu: wp.array3d(dtype=float)):
    """Smagorinsky: ``nu = nu_mol + (cs h)^2 |S|``, the strain from the cell's own faces."""
    i, j, k = wp.tid()
    if kind[i, j, k] != wp.int8(0):
        nu[i, j, k] = 0.0
        return
    dudx = (u[i + 1, j, k] - u[i, j, k]) / h
    dvdy = (v[i, j + 1, k] - v[i, j, k]) / h
    dwdz = (w[i, j, k + 1] - w[i, j, k]) / h
    nx = nu.shape[0]
    ny = nu.shape[1]
    nz = nu.shape[2]
    ip = wp.min(i + 1, nx - 1)
    im = wp.max(i - 1, 0)
    jp = wp.min(j + 1, ny - 1)
    jm = wp.max(j - 1, 0)
    kp = wp.min(k + 1, nz - 1)
    km = wp.max(k - 1, 0)
    uc_jp = 0.5 * (u[i, jp, k] + u[i + 1, jp, k])
    uc_jm = 0.5 * (u[i, jm, k] + u[i + 1, jm, k])
    uc_kp = 0.5 * (u[i, j, kp] + u[i + 1, j, kp])
    uc_km = 0.5 * (u[i, j, km] + u[i + 1, j, km])
    vc_ip = 0.5 * (v[ip, j, k] + v[ip, j + 1, k])
    vc_im = 0.5 * (v[im, j, k] + v[im, j + 1, k])
    vc_kp = 0.5 * (v[i, j, kp] + v[i, j + 1, kp])
    vc_km = 0.5 * (v[i, j, km] + v[i, j + 1, km])
    wc_ip = 0.5 * (w[ip, j, k] + w[ip, j, k + 1])
    wc_im = 0.5 * (w[im, j, k] + w[im, j, k + 1])
    wc_jp = 0.5 * (w[i, jp, k] + w[i, jp, k + 1])
    wc_jm = 0.5 * (w[i, jm, k] + w[i, jm, k + 1])
    dudy = (uc_jp - uc_jm) / (2.0 * h)
    dudz = (uc_kp - uc_km) / (2.0 * h)
    dvdx = (vc_ip - vc_im) / (2.0 * h)
    dvdz = (vc_kp - vc_km) / (2.0 * h)
    dwdx = (wc_ip - wc_im) / (2.0 * h)
    dwdy = (wc_jp - wc_jm) / (2.0 * h)
    sxy = 0.5 * (dudy + dvdx)
    sxz = 0.5 * (dudz + dwdx)
    syz = 0.5 * (dvdz + dwdy)
    s2 = dudx * dudx + dvdy * dvdy + dwdz * dwdz + 2.0 * (sxy * sxy + sxz * sxz + syz * syz)
    nu[i, j, k] = nu_mol + (cs * h) * (cs * h) * wp.sqrt(2.0 * s2)


@wp.kernel
def diffuse_face(a: wp.array3d(dtype=float), src: wp.array3d(dtype=float), fixed: wp.array3d(dtype=wp.int8),
                 nu: wp.array3d(dtype=float), axis: int, dt_over_h2: float, out: wp.array3d(dtype=float)):
    """One Jacobi sweep of implicit diffusion of a face velocity: ``(1 + 6 r) a = src + r sum(neighbours)``,
    ``r = dt nu / h^2``; a face held (next to a solid, or the wind) keeps its value; beyond the ends the
    neighbour is the face itself (no gradient)."""
    i, j, k = wp.tid()
    if fixed[i, j, k] != wp.int8(0):
        out[i, j, k] = a[i, j, k]
        return
    nx = a.shape[0]
    ny = a.shape[1]
    nz = a.shape[2]
    # the cells on either side of the face
    ci = nu.shape[0]
    cj = nu.shape[1]
    ck = nu.shape[2]
    i0 = i
    j0 = j
    k0 = k
    if axis == 0:
        i0 = wp.max(i - 1, 0)
    if axis == 1:
        j0 = wp.max(j - 1, 0)
    if axis == 2:
        k0 = wp.max(k - 1, 0)
    i1 = wp.min(i, ci - 1)
    j1 = wp.min(j, cj - 1)
    k1 = wp.min(k, ck - 1)
    r = dt_over_h2 * 0.5 * (nu[wp.min(i0, ci - 1), wp.min(j0, cj - 1), wp.min(k0, ck - 1)] + nu[i1, j1, k1])
    s = float(0.0)
    for d in range(6):
        st = step_of(d)
        ii = wp.clamp(i + st[0], 0, nx - 1)
        jj = wp.clamp(j + st[1], 0, ny - 1)
        kk = wp.clamp(k + st[2], 0, nz - 1)
        s += a[ii, jj, kk]
    out[i, j, k] = (src[i, j, k] + r * s) / (1.0 + 6.0 * r)


@wp.kernel
def hold_faces(a: wp.array3d(dtype=float), fixed: wp.array3d(dtype=wp.int8), held: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    if fixed[i, j, k] != wp.int8(0):
        a[i, j, k] = held[i, j, k]


# ------------------------------------------------------------------------------------------ projection

@wp.func
def open_div(u: wp.array3d(dtype=float), v: wp.array3d(dtype=float), w: wp.array3d(dtype=float),
             ax: wp.array3d(dtype=float), ay: wp.array3d(dtype=float), az: wp.array3d(dtype=float), i: int, j: int, k: int) -> float:
    """A cell's net outflow (m/s x share of its face): each face's velocity times the share of it that is open."""
    return (ax[i + 1, j, k] * u[i + 1, j, k] - ax[i, j, k] * u[i, j, k] + ay[i, j + 1, k] * v[i, j + 1, k] - ay[i, j, k] * v[i, j, k]
            + az[i, j, k + 1] * w[i, j, k + 1] - az[i, j, k] * w[i, j, k])


@wp.func
def face_open(ax: wp.array3d(dtype=float), ay: wp.array3d(dtype=float), az: wp.array3d(dtype=float), i: int, j: int, k: int,
              d: int) -> float:
    """The open share of a cell's face toward direction ``d`` (``step_of``)."""
    if d == 0:
        return ax[i, j, k]
    if d == 1:
        return ax[i + 1, j, k]
    if d == 2:
        return ay[i, j, k]
    if d == 3:
        return ay[i, j + 1, k]
    if d == 4:
        return az[i, j, k]
    return az[i, j, k + 1]


@wp.kernel
def divergence(u: wp.array3d(dtype=float), v: wp.array3d(dtype=float), w: wp.array3d(dtype=float),
               ax: wp.array3d(dtype=float), ay: wp.array3d(dtype=float), az: wp.array3d(dtype=float),
               kind: wp.array3d(dtype=wp.int8), expand: wp.array3d(dtype=float), h: float, b: wp.array3d(dtype=float)):
    """The right side ``b = -(net outflow - D h, m/s)`` of ``A phi = b``, ``A`` the positive Laplacian in cells:
    then ``u -= phi_hi - phi_lo`` across each face leaves each cell's divergence at ``D`` (1/s), the rate its
    gas expands as it is heated (low Mach; 0 is incompressible). ``phi`` is the pressure times ``dt / (rho h)``."""
    i, j, k = wp.tid()
    if kind[i, j, k] != wp.int8(0):
        b[i, j, k] = 0.0
        return
    d = open_div(u, v, w, ax, ay, az, i, j, k)
    b[i, j, k] = -(d - expand[i, j, k] * h)


@wp.kernel
def expansion(t: wp.array3d(dtype=float), t_carried: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8),
              rho: wp.array3d(dtype=float), region: wp.array3d(dtype=int), pocket_p: wp.array(dtype=float), dt: float,
              settle: float, pending: wp.array3d(dtype=float), expand: wp.array3d(dtype=float), sums: wp.array(dtype=wp.float64)):
    """How fast each air cell's gas grows (1/s), for the next pressure solve (low Mach). Two parts:

    - its heat: the step's heating after the air carried it, ``rho cp dT / dt`` W/m3, grows an ideal gas at
      pressure p by ``rho dT R / (p dt)``, whatever its temperature (gas heated at Q W grows by Q R / (p cp));
    - its drift: where the gas carried (``rho``) weighs more than an ideal gas at the cell's temperature and
      pressure, it grows to shed the excess (less, it shrinks), ``settle`` of the gap a step, so the carried gas
      and its temperature stay one state.

    Plus ``pending``: the growth of heat that came after the last pressure solve (``heat_growth``).
    A cell in a closed pocket of air adds its D to its pocket's sum (``region`` >= 0)."""
    i, j, k = wp.tid()
    if kind[i, j, k] != wp.int8(0):
        expand[i, j, k] = 0.0
        return
    p = float(101325.0)
    r = region[i, j, k]
    if r >= 0:
        p = pocket_p[r]
    rs = float(8.314462618 / 0.02896)
    rc = rho[i, j, k]
    heat = rc * (t[i, j, k] - t_carried[i, j, k]) * rs / (p * dt)
    state = p / (rs * (t[i, j, k] + 273.15))
    drift = settle * (rc - state) / (rc * dt)
    d = heat + drift + pending[i, j, k]
    expand[i, j, k] = d
    if r >= 0:
        wp.atomic_add(sums, r, wp.float64(d))


@wp.kernel
def heat_growth(t: wp.array3d(dtype=float), t_before: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8),
                rho: wp.array3d(dtype=float), region: wp.array3d(dtype=int), pocket_p: wp.array(dtype=float), dt: float,
                pending: wp.array3d(dtype=float)):
    """The growth (1/s) of the heat a cell took after the pressure solve (faces, diffusion), ``rho dT R / (p dt)``:
    added to the next step's (``expansion``)."""
    i, j, k = wp.tid()
    if kind[i, j, k] != wp.int8(0):
        pending[i, j, k] = 0.0
        return
    p = float(101325.0)
    r = region[i, j, k]
    if r >= 0:
        p = pocket_p[r]
    pending[i, j, k] = rho[i, j, k] * (t[i, j, k] - t_before[i, j, k]) * (8.314462618 / 0.02896) / (p * dt)


@wp.kernel
def close_pockets(region: wp.array3d(dtype=int), sums: wp.array(dtype=wp.float64), counts: wp.array(dtype=wp.float64),
                  expand: wp.array3d(dtype=float)):
    """A closed pocket of air cannot grow: its cells' D less their mean, so it sums to nothing there (its pressure
    would rise instead; the pocket's background pressure is not modelled)."""
    i, j, k = wp.tid()
    r = region[i, j, k]
    if r >= 0:
        expand[i, j, k] = expand[i, j, k] - float(sums[r] / counts[r])


@wp.func
def neighbour_class(i: int, j: int, k: int, d: int, kind: wp.array3d(dtype=wp.int8), sides_open: int) -> int:
    """0: no flow across (a solid, the ground, a side the wind comes in at); 1: an air cell; 2: open, the
    pressure there is ambient."""
    nx = kind.shape[0]
    ny = kind.shape[1]
    nz = kind.shape[2]
    st = step_of(d)
    ii = i + st[0]
    jj = j + st[1]
    kk = k + st[2]
    if kk < 0:
        return 0
    if kk >= nz:
        return 2
    if ii < 0 or jj < 0 or ii >= nx or jj >= ny:
        if sides_open == 1:
            return 2
        return 0
    if kind[ii, jj, kk] == wp.int8(0):
        return 1
    return 0


@wp.kernel
def laplace(x: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8), sides_open: int,
            out: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    if kind[i, j, k] != wp.int8(0):
        out[i, j, k] = 0.0
        return
    c = x[i, j, k]
    s = float(0.0)
    for d in range(6):
        cls = neighbour_class(i, j, k, d, kind, sides_open)
        if cls == 1:
            st = step_of(d)
            s += c - x[i + st[0], j + st[1], k + st[2]]
        elif cls == 2:
            s += c
    out[i, j, k] = s


@wp.kernel
def diagonal(kind: wp.array3d(dtype=wp.int8), sides_open: int, out: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    n = float(0.0)
    if kind[i, j, k] == wp.int8(0):
        for d in range(6):
            if neighbour_class(i, j, k, d, kind, sides_open) != 0:
                n += 1.0
    out[i, j, k] = wp.max(n, 1.0)


@wp.kernel
def cg_go_on(bb: wp.array(dtype=wp.float64), rr: wp.array(dtype=wp.float64), count: wp.array(dtype=int),
             most: int, tol2: float, step: int, go_on: wp.array(dtype=int)):
    """The CG loop's test on the device: count the iteration (``step`` 1) and go on while the residual is above
    ``tol`` of the right-hand side and fewer than ``most`` iterations ran. A right-hand side of zero is solved."""
    n = count[0] + step
    count[0] = n
    go = 0
    if bb[0] > wp.float64(1.0e-24) and rr[0] > wp.float64(tol2) * bb[0] and n < most:
        go = 1
    go_on[0] = go


TILE = 256


@wp.kernel
def dot(a: wp.array(dtype=float), b: wp.array(dtype=float), out: wp.array(dtype=wp.float64)):
    """``out[0] += a . b`` over flat arrays, launched tiled (``TILE`` threads a block): each block sums its
    tile and adds once. One atomic add per cell into one address took 1.5 ms on a million cells, the tiles
    0.07 ms; three of these each CG iteration were most of a 5 cm step."""
    i = wp.tid()
    ta = wp.tile_load(a, shape=TILE, offset=i * TILE)
    tb = wp.tile_load(b, shape=TILE, offset=i * TILE)
    s = wp.tile_sum(wp.tile_map(wp.mul, ta, tb))
    wp.tile_atomic_add(out, wp.tile_astype(s, wp.float64))


@wp.kernel
def subtract(a: wp.array3d(dtype=float), b: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    a[i, j, k] = a[i, j, k] - b[i, j, k]


@wp.kernel
def precondition(r: wp.array3d(dtype=float), diag: wp.array3d(dtype=float), z: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    z[i, j, k] = r[i, j, k] / diag[i, j, k]


@wp.kernel
def axpy_pair(alpha_num: wp.array(dtype=wp.float64), alpha_den: wp.array(dtype=wp.float64),
              p: wp.array3d(dtype=float), ap: wp.array3d(dtype=float),
              x: wp.array3d(dtype=float), r: wp.array3d(dtype=float)):
    """``x += alpha p``, ``r -= alpha A p`` with ``alpha = num / den`` read on the device."""
    i, j, k = wp.tid()
    den = alpha_den[0]
    alpha = float(0.0)
    if den != wp.float64(0.0):
        alpha = float(alpha_num[0] / den)
    x[i, j, k] = x[i, j, k] + alpha * p[i, j, k]
    r[i, j, k] = r[i, j, k] - alpha * ap[i, j, k]


@wp.kernel
def new_direction(beta_num: wp.array(dtype=wp.float64), beta_den: wp.array(dtype=wp.float64),
                  z: wp.array3d(dtype=float), p: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    den = beta_den[0]
    beta = float(0.0)
    if den != wp.float64(0.0):
        beta = float(beta_num[0] / den)
    p[i, j, k] = z[i, j, k] + beta * p[i, j, k]


# ------------------------------------------------------------------------------------------ multigrid
# A V-cycle that preconditions the pressure CG. Each level is the one below in blocks of 2 x 2 x 2 cells; its
# operator is the Galerkin one for piecewise-constant interpolation: a face of a block weighs as many fine faces
# between air cells as cross it (0 to 4), and ``open`` counts the faces onto the open outside (pressure 0).
# A cell with nothing (no air) has no unknown. The same sweeps before and after keep the cycle symmetric.

@wp.func
def mg_ax(x: wp.array3d(dtype=float), wx: wp.array3d(dtype=float), wy: wp.array3d(dtype=float),
          wz: wp.array3d(dtype=float), i: int, j: int, k: int) -> float:
    """The off-diagonal part of ``A x`` at a cell: the weighted sum of its neighbours' values."""
    nx = x.shape[0]
    ny = x.shape[1]
    nz = x.shape[2]
    s = float(0.0)
    if i > 0:
        s += wx[i, j, k] * x[i - 1, j, k]
    if i < nx - 1:
        s += wx[i + 1, j, k] * x[i + 1, j, k]
    if j > 0:
        s += wy[i, j, k] * x[i, j - 1, k]
    if j < ny - 1:
        s += wy[i, j + 1, k] * x[i, j + 1, k]
    if k > 0:
        s += wz[i, j, k] * x[i, j, k - 1]
    if k < nz - 1:
        s += wz[i, j, k + 1] * x[i, j, k + 1]
    return s


@wp.kernel
def mg_apply(x: wp.array3d(dtype=float), wx: wp.array3d(dtype=float), wy: wp.array3d(dtype=float),
             wz: wp.array3d(dtype=float), diag: wp.array3d(dtype=float), out: wp.array3d(dtype=float)):
    """``A x`` on a level: the pressure operator itself on the finest (faces weighted by their open share)."""
    i, j, k = wp.tid()
    d = diag[i, j, k]
    if d <= 0.0:
        out[i, j, k] = 0.0
        return
    out[i, j, k] = d * x[i, j, k] - mg_ax(x, wx, wy, wz, i, j, k)


@wp.kernel
def mg_smooth(x: wp.array3d(dtype=float), b: wp.array3d(dtype=float), wx: wp.array3d(dtype=float),
              wy: wp.array3d(dtype=float), wz: wp.array3d(dtype=float), diag: wp.array3d(dtype=float),
              omega: float, first: int, out: wp.array3d(dtype=float)):
    """One damped Jacobi sweep ``x + omega (b - A x) / diag`` (``first``: from x = 0, so ``omega b / diag``)."""
    i, j, k = wp.tid()
    d = diag[i, j, k]
    if d <= 0.0:
        out[i, j, k] = 0.0
        return
    if first == 1:
        out[i, j, k] = omega * b[i, j, k] / d
        return
    xi = x[i, j, k]
    ax = d * xi - mg_ax(x, wx, wy, wz, i, j, k)
    out[i, j, k] = xi + omega * (b[i, j, k] - ax) / d


@wp.kernel
def mg_restrict(x: wp.array3d(dtype=float), b: wp.array3d(dtype=float), wx: wp.array3d(dtype=float),
                wy: wp.array3d(dtype=float), wz: wp.array3d(dtype=float), diag: wp.array3d(dtype=float),
                coarse: wp.array3d(dtype=float)):
    """The coarse right side: each block's sum of its cells' residuals ``b - A x`` (launched over the blocks)."""
    I, J, K = wp.tid()
    nx = x.shape[0]
    ny = x.shape[1]
    nz = x.shape[2]
    s = float(0.0)
    for a in range(2):
        for c in range(2):
            for e in range(2):
                i = 2 * I + a
                j = 2 * J + c
                k = 2 * K + e
                if i < nx and j < ny and k < nz:
                    d = diag[i, j, k]
                    if d > 0.0:
                        s += b[i, j, k] - (d * x[i, j, k] - mg_ax(x, wx, wy, wz, i, j, k))
    coarse[I, J, K] = s


@wp.kernel
def mg_prolong(coarse: wp.array3d(dtype=float), diag: wp.array3d(dtype=float), x: wp.array3d(dtype=float)):
    """Each cell takes its block's correction (launched over the fine cells)."""
    i, j, k = wp.tid()
    if diag[i, j, k] > 0.0:
        x[i, j, k] = x[i, j, k] + coarse[i // 2, j // 2, k // 2]


@wp.kernel
def subtract_gradient(a: wp.array3d(dtype=float), phi: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8),
                      fixed: wp.array3d(dtype=wp.int8), axis: int, sides_open: int):
    """``a -= d phi`` across a face between two air cells, or between an air cell and the open outside
    (phi 0 there); a held face keeps its value."""
    i, j, k = wp.tid()
    if fixed[i, j, k] != wp.int8(0):
        return
    nx = phi.shape[0]
    ny = phi.shape[1]
    nz = phi.shape[2]
    i0 = i
    j0 = j
    k0 = k
    if axis == 0:
        i0 = i - 1
    if axis == 1:
        j0 = j - 1
    if axis == 2:
        k0 = k - 1
    lo_in = inside(i0, j0, k0, nx, ny, nz)
    hi_in = inside(i, j, k, nx, ny, nz)
    plo = float(0.0)
    phi_hi = float(0.0)
    if lo_in:
        if kind[i0, j0, k0] != wp.int8(0):
            return
        plo = phi[i0, j0, k0]
    else:
        if axis == 2:
            return
        if sides_open == 0:
            return
    if hi_in:
        if kind[i, j, k] != wp.int8(0):
            return
        phi_hi = phi[i, j, k]
    else:
        if axis != 2 and sides_open == 0:
            return
    a[i, j, k] = a[i, j, k] - (phi_hi - plo)


# ------------------------------------------------------------------------------------------ heat

@wp.kernel
def surface_layer(face_cell: wp.array(dtype=wp.vec3i), face_dir: wp.array(dtype=int),
                  kind: wp.array3d(dtype=wp.int8), t: wp.array3d(dtype=float),
                  k_cell: wp.array3d(dtype=float), rhoc_cell: wp.array3d(dtype=float), eps_cell: wp.array3d(dtype=float),
                  u: wp.array3d(dtype=float), v: wp.array3d(dtype=float), w: wp.array3d(dtype=float),
                  irradiance: wp.array(dtype=float), gaps: vec8, dt: float, hot_c: float,
                  layer: wp.array2d(dtype=float), t_face: wp.array(dtype=float),
                  conv_h: wp.array(dtype=float), back_q: wp.array(dtype=float)):
    """A face of a solid on the air: its layer of ``LAYER`` nodes from the face (node 0) inwards, the cell's
    centre behind the last gap. Implicit in time (Thomas), with convection to the air cell in front and
    radiation (absorbed ``eps G``, emitted ``eps sigma T^4`` linearised about the last step). Writes the
    face temperature, the convection coefficient used (for the air's update) and the heat into the cell
    behind, W/m2. A held face (``kind`` 2) is at ``hot_c``: no layer, only its ``h``."""
    f = wp.tid()
    c = face_cell[f]
    d = face_dir[f]
    st = step_of(d)
    ta = t[c[0] + st[0], c[1] + st[1], c[2] + st[2]]
    # the air's speed in front of the face: its cell's faces' mean
    ai = c[0] + st[0]
    aj = c[1] + st[1]
    ak = c[2] + st[2]
    vx = 0.5 * (u[ai, aj, ak] + u[ai + 1, aj, ak])
    vy = 0.5 * (v[ai, aj, ak] + v[ai, aj + 1, ak])
    vz = 0.5 * (w[ai, aj, ak] + w[ai, aj, ak + 1])
    speed = wp.sqrt(vx * vx + vy * vy + vz * vz)
    if kind[c[0], c[1], c[2]] == wp.int8(2):
        dtf = wp.abs(hot_c - ta)
        conv_h[f] = wp.max(1.31 * wp.pow(dtf, 1.0 / 3.0), 5.7 + 3.8 * speed)
        t_face[f] = hot_c
        back_q[f] = 0.0
        return
    kc = k_cell[c[0], c[1], c[2]]
    rc = rhoc_cell[c[0], c[1], c[2]]
    eps = eps_cell[c[0], c[1], c[2]]
    tb = t[c[0], c[1], c[2]]
    t0 = layer[f, 0]
    hconv = wp.max(1.31 * wp.pow(wp.abs(t0 - ta), 1.0 / 3.0), 5.7 + 3.8 * speed)
    tk0 = t0 + 273.15
    # linearised emission: eps sigma (4 T0^3 T - 3 T0^4), in kelvin
    erad = eps * SIGMA * 4.0 * tk0 * tk0 * tk0
    qconst = eps * irradiance[f] + eps * SIGMA * 3.0 * tk0 * tk0 * tk0 * tk0 - erad * 273.15 + hconv * ta
    # tridiagonal: a T_{n-1} + b T_n + cc T_{n+1} = r
    lower = vec8()
    diag = vec8()
    upper = vec8()
    rhs = vec8()
    for n in range(LAYER):
        left = float(0.0)
        if n > 0:
            left = gaps[n - 1]
        right = gaps[n]
        cap = rc * 0.5 * (left + right) / dt
        gl = float(0.0)
        if n > 0:
            gl = kc / left
        gr = kc / right
        lower[n] = -gl
        upper[n] = -gr
        diag[n] = cap + gl + gr
        rhs[n] = cap * layer[f, n]
        if n == 0:
            diag[n] = diag[n] + erad + hconv
            rhs[n] = rhs[n] + qconst
        if n == LAYER - 1:
            upper[n] = 0.0
            rhs[n] = rhs[n] + gr * tb
    # Thomas
    cp = vec8()
    dp = vec8()
    cp[0] = upper[0] / diag[0]
    dp[0] = rhs[0] / diag[0]
    for n in range(1, LAYER):
        m = diag[n] - lower[n] * cp[n - 1]
        cp[n] = upper[n] / m
        dp[n] = (rhs[n] - lower[n] * dp[n - 1]) / m
    sol = vec8()
    sol[LAYER - 1] = dp[LAYER - 1]
    for q in range(LAYER - 1):
        n = LAYER - 2 - q
        sol[n] = dp[n] - cp[n] * sol[n + 1]
    for n in range(LAYER):
        layer[f, n] = sol[n]
    t_face[f] = sol[0]
    conv_h[f] = hconv
    back_q[f] = kc / gaps[LAYER - 1] * (sol[LAYER - 1] - tb)


@wp.kernel
def gather_faces(face_cell: wp.array(dtype=wp.vec3i), face_dir: wp.array(dtype=int), t_face: wp.array(dtype=float),
                 conv_h: wp.array(dtype=float), back_q: wp.array(dtype=float), area: float,
                 air_ha: wp.array3d(dtype=float), air_hat: wp.array3d(dtype=float), solid_q: wp.array3d(dtype=float)):
    """Sums, per air cell, ``h A`` and ``h A T_face`` of the faces in front of it, and per solid cell the
    heat its layers pass in (W)."""
    f = wp.tid()
    c = face_cell[f]
    st = step_of(face_dir[f])
    ai = c[0] + st[0]
    aj = c[1] + st[1]
    ak = c[2] + st[2]
    ha = conv_h[f] * area
    wp.atomic_add(air_ha, ai, aj, ak, ha)
    wp.atomic_add(air_hat, ai, aj, ak, ha * t_face[f])
    wp.atomic_add(solid_q, c[0], c[1], c[2], back_q[f] * area)


@wp.kernel
def air_from_faces(t: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8), air_ha: wp.array3d(dtype=float),
                   air_hat: wp.array3d(dtype=float), rho: wp.array3d(dtype=float), dt: float, volume: float):
    """The air in front of faces takes their heat, implicitly: ``(C/dt + sum hA) T = C/dt T* + sum hA T_face``."""
    i, j, k = wp.tid()
    if kind[i, j, k] != wp.int8(0):
        return
    ha = air_ha[i, j, k]
    if ha <= 0.0:                   # no face on the air
        return
    cap = rho[i, j, k] * 1005.0 * volume / dt
    t[i, j, k] = (cap * t[i, j, k] + air_hat[i, j, k]) / (cap + ha)


@wp.kernel
def conduct(t: wp.array3d(dtype=float), t_old: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8),
            k_cell: wp.array3d(dtype=float), rhoc_cell: wp.array3d(dtype=float), solid_q: wp.array3d(dtype=float),
            dt: float, h: float, out: wp.array3d(dtype=float)):
    """One Jacobi sweep of implicit conduction through the solids: a face between two solids passes
    ``k_harmonic A / h``; a held cell is a fixed temperature; the air is not a neighbour here (the layers
    carry that heat, in ``solid_q``)."""
    i, j, k = wp.tid()
    kd = kind[i, j, k]
    if kd != wp.int8(1):
        out[i, j, k] = t[i, j, k]
        return
    nx = t.shape[0]
    ny = t.shape[1]
    nz = t.shape[2]
    kc = k_cell[i, j, k]
    cap = rhoc_cell[i, j, k] * h * h * h / dt
    num = cap * t_old[i, j, k] + solid_q[i, j, k]
    den = cap
    for d in range(6):
        st = step_of(d)
        ii = i + st[0]
        jj = j + st[1]
        kk = k + st[2]
        if inside(ii, jj, kk, nx, ny, nz):
            if kind[ii, jj, kk] != wp.int8(0):
                kn = k_cell[ii, jj, kk]
                g = 2.0 * kc * kn / (kc + kn) * h
                num += g * t[ii, jj, kk]
                den += g
    out[i, j, k] = num / den


@wp.kernel
def diffuse_air(t: wp.array3d(dtype=float), src: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8),
                nu: wp.array3d(dtype=float), prt: float, alpha_mol: float, dt_over_h2: float, ambient: float,
                by_mass: int, rho: wp.array3d(dtype=float), ax: wp.array3d(dtype=float), ay: wp.array3d(dtype=float),
                az: wp.array3d(dtype=float), out: wp.array3d(dtype=float)):
    """One Jacobi sweep of implicit diffusion of a value in the air (molecular plus eddy, ``nu / Pr_t``). A face
    between two air cells passes at the mean of their two diffusivities, the same seen from either side, so
    what one loses the other gains; no flux into a solid (the layers carry heat there); beyond the open sides
    and top, ``ambient`` at the cell's own diffusivity.

    ``by_mass`` 1 (the temperature): heat passes, not degrees. A face passes ``rho_face cp alpha dT/h`` and each
    cell takes it into its own ``rho cp`` (``rho`` the gas carried), so a thin hot cell
    cools by more than a dense cold one warms; the gas's mass-weighted heat, and so its volume, is kept (low Mach:
    mixing at one pressure grows no gas). 0: an amount per m3, diffused as it is."""
    i, j, k = wp.tid()
    if kind[i, j, k] != wp.int8(0):
        out[i, j, k] = t[i, j, k]
        return
    nx = t.shape[0]
    ny = t.shape[1]
    nz = t.shape[2]
    own = alpha_mol + nu[i, j, k] / prt
    rho_own = float(1.0)
    if by_mass == 1:
        rho_own = rho[i, j, k]
    num = src[i, j, k]
    den = float(1.0)
    for d in range(6):
        st = step_of(d)
        ii = i + st[0]
        jj = j + st[1]
        kk = k + st[2]
        if kk < 0:
            continue
        if ii < 0 or jj < 0 or ii >= nx or jj >= ny or kk >= nz:
            r = dt_over_h2 * own
            if by_mass == 1:
                r = r * 0.5 * (rho_own + 101325.0 * 0.02896 / (8.314462618 * (ambient + 273.15))) / rho_own
            num += r * ambient
            den += r
        elif kind[ii, jj, kk] == wp.int8(0):
            r = dt_over_h2 * 0.5 * (own + alpha_mol + nu[ii, jj, kk] / prt) * face_open(ax, ay, az, i, j, k, d)
            if by_mass == 1:
                r = r * 0.5 * (rho_own + rho[ii, jj, kk]) / rho_own
            num += r * t[ii, jj, kk]
            den += r
    out[i, j, k] = num / den


# ------------------------------------------------------------------------------------------ radiation

@wp.func
def face_id(face_base: wp.array3d(dtype=int), face_mask: wp.array3d(dtype=wp.int8), i: int, j: int, k: int,
            d: int) -> int:
    base = face_base[i, j, k]
    if base < 0:
        return -1
    m = int(face_mask[i, j, k])
    if (m >> d) & 1 == 0:
        return -1
    n = int(0)
    for b in range(6):
        if b < d and ((m >> b) & 1) == 1:
            n += 1
    return base + n


@wp.kernel
def cast_rays(face_cell: wp.array(dtype=wp.vec3i), face_dir: wp.array(dtype=int), dirs: wp.array2d(dtype=wp.vec3),
              kind: wp.array3d(dtype=wp.int8), face_base: wp.array3d(dtype=int), face_mask: wp.array3d(dtype=wp.int8),
              hits: wp.array2d(dtype=int)):
    """From the middle of each face, ``RAYS`` rays across its half-sphere through the cells (Amanatides-Woo):
    the face each first meets, -1 the sky (out at a side or the top), -2 the ground (out at the bottom)."""
    f, r = wp.tid()
    c = face_cell[f]
    d = face_dir[f]
    st = step_of(d)
    nx = kind.shape[0]
    ny = kind.shape[1]
    nz = kind.shape[2]
    dirn = dirs[d, r]
    # start just in front of the face, in the air cell
    p = wp.vec3(float(c[0]) + 0.5 + 0.5 * float(st[0]), float(c[1]) + 0.5 + 0.5 * float(st[1]),
                float(c[2]) + 0.5 + 0.5 * float(st[2])) + 1.0e-4 * wp.vec3(float(st[0]), float(st[1]), float(st[2]))
    ci = c[0] + st[0]
    cj = c[1] + st[1]
    ck = c[2] + st[2]
    sx = 1
    if dirn[0] < 0.0:
        sx = -1
    sy = 1
    if dirn[1] < 0.0:
        sy = -1
    sz = 1
    if dirn[2] < 0.0:
        sz = -1
    big = float(1.0e30)
    tdx = big
    tdy = big
    tdz = big
    tmx = big
    tmy = big
    tmz = big
    if wp.abs(dirn[0]) > 1.0e-9:
        tdx = 1.0 / wp.abs(dirn[0])
        nxb = float(ci)
        if sx > 0:
            nxb = float(ci + 1)
        tmx = (nxb - p[0]) / dirn[0]
    if wp.abs(dirn[1]) > 1.0e-9:
        tdy = 1.0 / wp.abs(dirn[1])
        nyb = float(cj)
        if sy > 0:
            nyb = float(cj + 1)
        tmy = (nyb - p[1]) / dirn[1]
    if wp.abs(dirn[2]) > 1.0e-9:
        tdz = 1.0 / wp.abs(dirn[2])
        nzb = float(ck)
        if sz > 0:
            nzb = float(ck + 1)
        tmz = (nzb - p[2]) / dirn[2]
    result = int(-1)
    for _s in range(nx + ny + nz + 3):
        axis = int(0)
        if tmx <= tmy and tmx <= tmz:
            ci += sx
            tmx += tdx
            axis = 0
        elif tmy <= tmz:
            cj += sy
            tmy += tdy
            axis = 1
        else:
            ck += sz
            tmz += tdz
            axis = 2
        if ck < 0:
            result = -2
            break
        if ci < 0 or cj < 0 or ci >= nx or cj >= ny or ck >= nz:
            result = -1
            break
        if kind[ci, cj, ck] != wp.int8(0):
            # entered through the face whose normal points back along the step
            sgn = sx
            if axis == 1:
                sgn = sy
            if axis == 2:
                sgn = sz
            fd = 2 * axis
            if sgn < 0:
                fd = 2 * axis + 1
            result = face_id(face_base, face_mask, ci, cj, ck, fd)
            break
    hits[f, r] = result


@wp.kernel
def radiosity(t_face: wp.array(dtype=float), eps_face: wp.array(dtype=float), irradiance: wp.array(dtype=float),
              out: wp.array(dtype=float)):
    f = wp.tid()
    tk = t_face[f] + 273.15
    e = eps_face[f]
    out[f] = e * SIGMA * tk * tk * tk * tk + (1.0 - e) * irradiance[f]


@wp.kernel
def irradiate(hits: wp.array2d(dtype=int), j_face: wp.array(dtype=float), sky: float, ground: float,
              fire_view: wp.array(dtype=float), fire_w: wp.array(dtype=float), radiant: float,
              out: wp.array(dtype=float)):
    """What each face sees: the mean radiosity at its rays' ends (cosine-weighted rays, so the plain mean is
    the irradiance), the sky and the ground beyond the domain, and the fire's radiant share as a point
    (``fire_view`` = cos θ / 4π d² where the face sees the fire's middle, else 0)."""
    f = wp.tid()
    s = float(0.0)
    for r in range(RAYS):
        hid = hits[f, r]
        if hid >= 0:
            s += j_face[hid]
        elif hid == -2:
            s += ground
        else:
            s += sky
    out[f] = s / float(RAYS) + radiant * fire_w[0] * fire_view[f]


@wp.kernel
def view_fire(face_cell: wp.array(dtype=wp.vec3i), face_dir: wp.array(dtype=int), kind: wp.array3d(dtype=wp.int8),
              centre: wp.vec3, lo: wp.vec3i, hi: wp.vec3i, out: wp.array(dtype=float)):
    """``cos θ / 4π d²`` (per m², d in cells: the caller divides by h²) from each face to the fire's middle,
    where the straight line reaches the fire's cube through air only; else 0."""
    f = wp.tid()
    c = face_cell[f]
    st = step_of(face_dir[f])
    n = wp.vec3(float(st[0]), float(st[1]), float(st[2]))
    p = wp.vec3(float(c[0]) + 0.5 + 0.5 * n[0], float(c[1]) + 0.5 + 0.5 * n[1], float(c[2]) + 0.5 + 0.5 * n[2])
    dvec = centre - p
    dist = wp.length(dvec)
    out[f] = 0.0
    if dist < 1.0e-6:
        return
    dirn = dvec / dist
    cosv = wp.dot(dirn, n)
    if cosv <= 0.0:
        return
    nx = kind.shape[0]
    ny = kind.shape[1]
    nz = kind.shape[2]
    # march in quarter cells; a solid on the way hides the fire
    steps = int(dist * 4.0) + 1
    for s in range(1, steps):
        q = p + dirn * (float(s) * 0.25)
        i = int(wp.floor(q[0]))
        j = int(wp.floor(q[1]))
        k = int(wp.floor(q[2]))
        if i >= lo[0] and j >= lo[1] and k >= lo[2] and i < hi[0] and j < hi[1] and k < hi[2]:
            break
        if inside(i, j, k, nx, ny, nz):
            if kind[i, j, k] != wp.int8(0):
                return
    out[f] = cosv / (4.0 * 3.14159265358979 * dist * dist)


HEAT_OF_COMBUSTION = 20.0e6      # J per kg of fuel
O2_PER_FUEL = 20.0e6 / 13.1e6   # kg of oxygen per kg of fuel (13.1 MJ per kg of oxygen)
O2_LIMIT = 0.15                 # below this mass fraction of oxygen nothing burns
SOOT_YIELD = 0.05


@wp.kernel
def release_fuel(rho: wp.array3d(dtype=float), fuel: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8),
                 lo: wp.vec3i, wanted_w: float, cells: float, dt: float, volume: float):
    """The fire gives off fuel gas (kg/m3) over its cube at the rate its heat release asks for."""
    a, b, c = wp.tid()
    i = lo[0] + a
    j = lo[1] + b
    k = lo[2] + c
    if kind[i, j, k] != wp.int8(0):
        return
    add = wanted_w / cells * dt / HEAT_OF_COMBUSTION / volume
    fuel[i, j, k] = fuel[i, j, k] + add
    rho[i, j, k] = rho[i, j, k] + add      # the gas gains the fuel's mass


@wp.func
def gas_density(t_c: float, region: wp.array3d(dtype=int), pocket_p: wp.array(dtype=float), i: int, j: int, k: int) -> float:
    """kg/m3 of the gas in a cell: an ideal gas at one atmosphere, or at its closed pocket's pressure."""
    p = float(101325.0)
    r = region[i, j, k]
    if r >= 0:
        p = pocket_p[r]
    return p * 0.02896 / (8.314462618 * (t_c + 273.15))


@wp.kernel
def sum_inverse_t(t: wp.array3d(dtype=float), region: wp.array3d(dtype=int), out: wp.array(dtype=wp.float64)):
    """Each closed pocket's sum of 1/T over its cells."""
    i, j, k = wp.tid()
    r = region[i, j, k]
    if r >= 0:
        wp.atomic_add(out, r, wp.float64(1.0) / wp.float64(t[i, j, k] + 273.15))


@wp.kernel
def pocket_pressure(mass_per_cell: wp.array(dtype=wp.float64), inv_t: wp.array(dtype=wp.float64),
                    counts: wp.array(dtype=wp.float64), out: wp.array(dtype=float)):
    """A closed pocket keeps its air: ``p = (M / V) R_s / mean(1/T)``, the one pressure at which the ideal gas in
    its cells weighs what it held at the start (its background pressure, as FDS has one per closed zone)."""
    r = wp.tid()
    out[r] = float(mass_per_cell[r] * wp.float64(8.314462618 / 0.02896) * counts[r] / inv_t[r])


@wp.kernel
def combust(t: wp.array3d(dtype=float), o2: wp.array3d(dtype=float), fuel: wp.array3d(dtype=float),
            soot: wp.array3d(dtype=float), kind: wp.array3d(dtype=wp.int8), rho: wp.array3d(dtype=float),
            dt: float, volume: float, convective: float, released: wp.array(dtype=float)):
    """Fuel burns where it meets oxygen (above ``O2_LIMIT`` of the gas's mass ``rho``), as fast as they mix: the
    lesser of the fuel and the oxygen for it. Fuel, oxygen, soot and the gas are kg/m3, all carried alike, so their
    shares stay between 0 and 1. The convective share of the heat goes into the cell's gas (``rho cp``); oxygen
    is spent, soot made. Sums the heat released (W)."""
    i, j, k = wp.tid()
    if kind[i, j, k] != wp.int8(0):
        return
    f = fuel[i, j, k]
    if f <= 0.0:
        return
    r = rho[i, j, k]
    burnt = wp.min(f, wp.max(o2[i, j, k] - O2_LIMIT * r, 0.0) / O2_PER_FUEL)      # kg/m3
    if burnt <= 0.0:
        return
    fuel[i, j, k] = f - burnt
    o2[i, j, k] = o2[i, j, k] - burnt * O2_PER_FUEL
    soot[i, j, k] = soot[i, j, k] + burnt * SOOT_YIELD
    t[i, j, k] = t[i, j, k] + convective * burnt * HEAT_OF_COMBUSTION / (r * 1005.0)
    wp.atomic_add(released, 0, burnt * volume * HEAT_OF_COMBUSTION / dt)


# ------------------------------------------------------------------------------------------ output

@wp.kernel
def cell_velocity(u: wp.array3d(dtype=float), v: wp.array3d(dtype=float), w: wp.array3d(dtype=float),
                  kind: wp.array3d(dtype=wp.int8), out: wp.array4d(dtype=float)):
    i, j, k = wp.tid()
    if kind[i, j, k] != wp.int8(0):
        out[i, j, k, 0] = 0.0
        out[i, j, k, 1] = 0.0
        out[i, j, k, 2] = 0.0
        return
    out[i, j, k, 0] = 0.5 * (u[i, j, k] + u[i + 1, j, k])
    out[i, j, k, 1] = 0.5 * (v[i, j, k] + v[i, j + 1, k])
    out[i, j, k, 2] = 0.5 * (w[i, j, k] + w[i, j, k + 1])


@wp.kernel
def fill(a: wp.array3d(dtype=float), value: float):
    i, j, k = wp.tid()
    a[i, j, k] = value
