package v2

import "../data"

idx :: data.idx
idx_vx :: data.idx_vel_x
idx_vy :: data.idx_vel_y
idx_vz :: data.idx_vel_z

add_source :: proc(dst: []data.ftype, src: []data.ftype, dt: data.ftype) {
    assert(len(dst) == len(src))
    for i in 0..<len(dst) {
        dst[i] += dt * src[i]
    }
}

// ---------------------------------------------------------------------------
// Trilinear interpolation
// ---------------------------------------------------------------------------

// Scalar fields (cell-centered, uses idx)
trilinear_interpolate :: proc(dims: [3]i32, values: []data.ftype, x, y, z: data.ftype) -> data.ftype {
    x0, x1 := cast(i32)x, cast(i32)x + 1
    y0, y1 := cast(i32)y, cast(i32)y + 1
    z0, z1 := cast(i32)z, cast(i32)z + 1
    sx1 := x - cast(data.ftype)x0
    sx0 := 1 - sx1
    sy1 := y - cast(data.ftype)y0
    sy0 := 1 - sy1
    sz1 := z - cast(data.ftype)z0
    sz0 := 1 - sz1
    return sx0 * (sy0 * (sz0 * values[idx(dims, x0, y0, z0)] +
                         sz1 * values[idx(dims, x0, y0, z1)]) +
                  sy1 * (sz0 * values[idx(dims, x0, y1, z0)] +
                         sz1 * values[idx(dims, x0, y1, z1)])) +
           sx1 * (sy0 * (sz0 * values[idx(dims, x1, y0, z0)] +
                         sz1 * values[idx(dims, x1, y0, z1)]) +
                  sy1 * (sz0 * values[idx(dims, x1, y1, z0)] +
                         sz1 * values[idx(dims, x1, y1, z1)]))
}

IdxProc :: #type proc(dims: [3]i32, x, y, z: i32) -> i32

// Staggered velocity fields (uses a passed idx function)
trilinear_interpolate_staggered :: proc(dims: [3]i32, values: []data.ftype, idx_fn: IdxProc, x, y, z: data.ftype) -> data.ftype {
    x0, x1 := cast(i32)x, cast(i32)x + 1
    y0, y1 := cast(i32)y, cast(i32)y + 1
    z0, z1 := cast(i32)z, cast(i32)z + 1
    sx1 := x - cast(data.ftype)x0
    sx0 := 1 - sx1
    sy1 := y - cast(data.ftype)y0
    sy0 := 1 - sy1
    sz1 := z - cast(data.ftype)z0
    sz0 := 1 - sz1
    return sx0 * (sy0 * (sz0 * values[idx_fn(dims, x0, y0, z0)] +
                         sz1 * values[idx_fn(dims, x0, y0, z1)]) +
                  sy1 * (sz0 * values[idx_fn(dims, x0, y1, z0)] +
                         sz1 * values[idx_fn(dims, x0, y1, z1)])) +
           sx1 * (sy0 * (sz0 * values[idx_fn(dims, x1, y0, z0)] +
                         sz1 * values[idx_fn(dims, x1, y0, z1)]) +
                  sy1 * (sz0 * values[idx_fn(dims, x1, y1, z0)] +
                         sz1 * values[idx_fn(dims, x1, y1, z1)]))
}

// ---------------------------------------------------------------------------
// Gauss-Seidel solvers
// ---------------------------------------------------------------------------

// Scalar version (density diffusion, pressure Poisson)
gauss_seidel_solve :: proc(dims: [3]i32, component, component_prev: []data.ftype, alpha_scale, center_weight: data.ftype, max_iter: int) {
    inv_dx2 := data.ftype(dims.x * dims.x)
    inv_dy2 := data.ftype(dims.y * dims.y)
    inv_dz2 := data.ftype(dims.z * dims.z)
    alpha_x := alpha_scale * inv_dx2
    alpha_y := alpha_scale * inv_dy2
    alpha_z := alpha_scale * inv_dz2
    beta := 1 / (center_weight + 2 * (alpha_x + alpha_y + alpha_z))

    for _ in 0..<max_iter {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                for x in 1..=dims.x {
                    xyz := idx(dims, x, y, z)
                    nx := component[idx(dims, x + 1, y, z)] + component[idx(dims, x - 1, y, z)]
                    ny := component[idx(dims, x, y + 1, z)] + component[idx(dims, x, y - 1, z)]
                    nz := component[idx(dims, x, y, z + 1)] + component[idx(dims, x, y, z - 1)]
                    component[xyz] = (component_prev[xyz] + (alpha_x * nx + alpha_y * ny + alpha_z * nz)) * beta
                }
            }
        }
        set_bnd_scalar(dims, component)
    }
}

// Velocity version (staggered grid, expanded loop bounds)
gauss_seidel_solve_vel :: proc(dims: [3]i32, loop_dims: [3]i32, idx_fn: IdxProc, component, component_prev: []data.ftype, alpha_scale, center_weight: data.ftype, max_iter: int, set_bnd_fn: proc(dims: [3]i32, component: []data.ftype)) {
    inv_dx2 := data.ftype(dims.x * dims.x)
    inv_dy2 := data.ftype(dims.y * dims.y)
    inv_dz2 := data.ftype(dims.z * dims.z)
    alpha_x := alpha_scale * inv_dx2
    alpha_y := alpha_scale * inv_dy2
    alpha_z := alpha_scale * inv_dz2
    beta := 1 / (center_weight + 2 * (alpha_x + alpha_y + alpha_z))

    for _ in 0..<max_iter {
        for z in 1..=loop_dims.z {
            for y in 1..=loop_dims.y {
                for x in 1..=loop_dims.x {
                    xyz := idx_fn(dims, x, y, z)
                    nx := component[idx_fn(dims, x + 1, y, z)] + component[idx_fn(dims, x - 1, y, z)]
                    ny := component[idx_fn(dims, x, y + 1, z)] + component[idx_fn(dims, x, y - 1, z)]
                    nz := component[idx_fn(dims, x, y, z + 1)] + component[idx_fn(dims, x, y, z - 1)]
                    component[xyz] = (component_prev[xyz] + (alpha_x * nx + alpha_y * ny + alpha_z * nz)) * beta
                }
            }
        }
        set_bnd_fn(dims, component)
    }
}

// ---------------------------------------------------------------------------
// Diffusion
// ---------------------------------------------------------------------------

diffuse :: proc(dims: [3]i32, component, component_prev: []data.ftype, diff: data.ftype, dt: data.ftype) {
    gauss_seidel_solve(dims, component, component_prev, alpha_scale = diff * dt, center_weight = 1.0, max_iter = 20)
}

diffuse_vel_x :: proc(dims: [3]i32, component, component_prev: []data.ftype, diff: data.ftype, dt: data.ftype) {
    loop_dims := [3]i32{dims.x + 1, dims.y, dims.z}
    gauss_seidel_solve_vel(dims, loop_dims, idx_vx, component, component_prev, alpha_scale = diff * dt, center_weight = 1.0, max_iter = 20, set_bnd_fn = set_bnd_vel_x)
}

diffuse_vel_y :: proc(dims: [3]i32, component, component_prev: []data.ftype, diff: data.ftype, dt: data.ftype) {
    loop_dims := [3]i32{dims.x, dims.y + 1, dims.z}
    gauss_seidel_solve_vel(dims, loop_dims, idx_vy, component, component_prev, alpha_scale = diff * dt, center_weight = 1.0, max_iter = 20, set_bnd_fn = set_bnd_vel_y)
}

diffuse_vel_z :: proc(dims: [3]i32, component, component_prev: []data.ftype, diff: data.ftype, dt: data.ftype) {
    loop_dims := [3]i32{dims.x, dims.y, dims.z + 1}
    gauss_seidel_solve_vel(dims, loop_dims, idx_vz, component, component_prev, alpha_scale = diff * dt, center_weight = 1.0, max_iter = 20, set_bnd_fn = set_bnd_vel_z)
}

// ---------------------------------------------------------------------------
// Advection
// ---------------------------------------------------------------------------

// Advect scalar (density) at cell centers. Velocity interpolated from faces to centers.
advect_scalar :: proc(dims: [3]i32, component, component_prev: []data.ftype, src_vel_x, src_vel_y, src_vel_z: []data.ftype, dt: data.ftype) {
    dt_x := dt * data.ftype(dims.x)
    dt_y := dt * data.ftype(dims.y)
    dt_z := dt * data.ftype(dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                xyz := idx(dims, x, y, z)
                vel_x := 0.5 * (src_vel_x[idx_vx(dims, x, y, z)] + src_vel_x[idx_vx(dims, x + 1, y, z)])
                vel_y := 0.5 * (src_vel_y[idx_vy(dims, x, y, z)] + src_vel_y[idx_vy(dims, x, y + 1, z)])
                vel_z := 0.5 * (src_vel_z[idx_vz(dims, x, y, z)] + src_vel_z[idx_vz(dims, x, y, z + 1)])

                x_mid := clamp(cast(data.ftype)x - half_dt_x * vel_x, 0.5, cast(data.ftype)dims.x + 0.5)
                y_mid := clamp(cast(data.ftype)y - half_dt_y * vel_y, 0.5, cast(data.ftype)dims.y + 0.5)
                z_mid := clamp(cast(data.ftype)z - half_dt_z * vel_z, 0.5, cast(data.ftype)dims.z + 0.5)
                vel_x_mid := sample_vel_x_at(dims, src_vel_x, x_mid, y_mid, z_mid)
                vel_y_mid := sample_vel_y_at(dims, src_vel_y, x_mid, y_mid, z_mid)
                vel_z_mid := sample_vel_z_at(dims, src_vel_z, x_mid, y_mid, z_mid)

                x_back := clamp(cast(data.ftype)x - dt_x * vel_x_mid, 0.5, cast(data.ftype)dims.x + 0.5)
                y_back := clamp(cast(data.ftype)y - dt_y * vel_y_mid, 0.5, cast(data.ftype)dims.y + 0.5)
                z_back := clamp(cast(data.ftype)z - dt_z * vel_z_mid, 0.5, cast(data.ftype)dims.z + 0.5)

                component[xyz] = trilinear_interpolate(dims, component_prev, x_back, y_back, z_back)
            }
        }
    }
    set_bnd_scalar(dims, component)
}

// Advect vel_x at x-faces. Backtrace from face position (x, y, z) in face coords.
// vel_x faces: x in 1..=dims.x+1, y in 1..=dims.y, z in 1..=dims.z
// face position in continuous space: (x - 0.5, y, z) relative to cell centers
advect_vel_x :: proc(dims: [3]i32, component, component_prev: []data.ftype, src_vel_x, src_vel_y, src_vel_z: []data.ftype, dt: data.ftype) {
    dt_x := dt * data.ftype(dims.x)
    dt_y := dt * data.ftype(dims.y)
    dt_z := dt * data.ftype(dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x + 1 {
                fxyz := idx_vx(dims, x, y, z)
                fx := cast(data.ftype)x - 0.5
                fy := cast(data.ftype)y
                fz := cast(data.ftype)z

                vel_x := src_vel_x[fxyz]
                vel_y := sample_vel_y_at(dims, src_vel_y, fx, fy, fz)
                vel_z := sample_vel_z_at(dims, src_vel_z, fx, fy, fz)

                x_mid := fx - half_dt_x * vel_x
                y_mid := fy - half_dt_y * vel_y
                z_mid := fz - half_dt_z * vel_z
                x_mid = clamp(x_mid, 0.5, cast(data.ftype)dims.x + 0.5)
                y_mid = clamp(y_mid, 0.5, cast(data.ftype)dims.y + 0.5)
                z_mid = clamp(z_mid, 0.5, cast(data.ftype)dims.z + 0.5)

                vel_x_mid := sample_vel_x_at(dims, src_vel_x, x_mid, y_mid, z_mid)
                vel_y_mid := sample_vel_y_at(dims, src_vel_y, x_mid, y_mid, z_mid)
                vel_z_mid := sample_vel_z_at(dims, src_vel_z, x_mid, y_mid, z_mid)

                x_back := clamp(fx - dt_x * vel_x_mid, 0.5, cast(data.ftype)dims.x + 0.5)
                y_back := clamp(fy - dt_y * vel_y_mid, 0.5, cast(data.ftype)dims.y + 0.5)
                z_back := clamp(fz - dt_z * vel_z_mid, 0.5, cast(data.ftype)dims.z + 0.5)

                component[fxyz] = trilinear_interpolate_staggered(dims, component_prev, idx_vx, x_back + 0.5, y_back, z_back)
            }
        }
    }
    set_bnd_vel_x(dims, component)
}

advect_vel_y :: proc(dims: [3]i32, component, component_prev: []data.ftype, src_vel_x, src_vel_y, src_vel_z: []data.ftype, dt: data.ftype) {
    dt_x := dt * data.ftype(dims.x)
    dt_y := dt * data.ftype(dims.y)
    dt_z := dt * data.ftype(dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    for z in 1..=dims.z {
        for y in 1..=dims.y + 1 {
            for x in 1..=dims.x {
                fxyz := idx_vy(dims, x, y, z)
                fx := cast(data.ftype)x
                fy := cast(data.ftype)y - 0.5
                fz := cast(data.ftype)z

                vel_x := sample_vel_x_at(dims, src_vel_x, fx, fy, fz)
                vel_y := src_vel_y[fxyz]
                vel_z := sample_vel_z_at(dims, src_vel_z, fx, fy, fz)

                x_mid := clamp(fx - half_dt_x * vel_x, 0.5, cast(data.ftype)dims.x + 0.5)
                y_mid := clamp(fy - half_dt_y * vel_y, 0.5, cast(data.ftype)dims.y + 0.5)
                z_mid := clamp(fz - half_dt_z * vel_z, 0.5, cast(data.ftype)dims.z + 0.5)

                vel_x_mid := sample_vel_x_at(dims, src_vel_x, x_mid, y_mid, z_mid)
                vel_y_mid := sample_vel_y_at(dims, src_vel_y, x_mid, y_mid, z_mid)
                vel_z_mid := sample_vel_z_at(dims, src_vel_z, x_mid, y_mid, z_mid)

                x_back := clamp(fx - dt_x * vel_x_mid, 0.5, cast(data.ftype)dims.x + 0.5)
                y_back := clamp(fy - dt_y * vel_y_mid, 0.5, cast(data.ftype)dims.y + 0.5)
                z_back := clamp(fz - dt_z * vel_z_mid, 0.5, cast(data.ftype)dims.z + 0.5)

                component[fxyz] = trilinear_interpolate_staggered(dims, component_prev, idx_vy, x_back, y_back + 0.5, z_back)
            }
        }
    }
    set_bnd_vel_y(dims, component)
}

advect_vel_z :: proc(dims: [3]i32, component, component_prev: []data.ftype, src_vel_x, src_vel_y, src_vel_z: []data.ftype, dt: data.ftype) {
    dt_x := dt * data.ftype(dims.x)
    dt_y := dt * data.ftype(dims.y)
    dt_z := dt * data.ftype(dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    for z in 1..=dims.z + 1 {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                fxyz := idx_vz(dims, x, y, z)
                fx := cast(data.ftype)x
                fy := cast(data.ftype)y
                fz := cast(data.ftype)z - 0.5

                vel_x := sample_vel_x_at(dims, src_vel_x, fx, fy, fz)
                vel_y := sample_vel_y_at(dims, src_vel_y, fx, fy, fz)
                vel_z := src_vel_z[fxyz]

                x_mid := clamp(fx - half_dt_x * vel_x, 0.5, cast(data.ftype)dims.x + 0.5)
                y_mid := clamp(fy - half_dt_y * vel_y, 0.5, cast(data.ftype)dims.y + 0.5)
                z_mid := clamp(fz - half_dt_z * vel_z, 0.5, cast(data.ftype)dims.z + 0.5)

                vel_x_mid := sample_vel_x_at(dims, src_vel_x, x_mid, y_mid, z_mid)
                vel_y_mid := sample_vel_y_at(dims, src_vel_y, x_mid, y_mid, z_mid)
                vel_z_mid := sample_vel_z_at(dims, src_vel_z, x_mid, y_mid, z_mid)

                x_back := clamp(fx - dt_x * vel_x_mid, 0.5, cast(data.ftype)dims.x + 0.5)
                y_back := clamp(fy - dt_y * vel_y_mid, 0.5, cast(data.ftype)dims.y + 0.5)
                z_back := clamp(fz - dt_z * vel_z_mid, 0.5, cast(data.ftype)dims.z + 0.5)

                component[fxyz] = trilinear_interpolate_staggered(dims, component_prev, idx_vz, x_back, y_back, z_back + 0.5)
            }
        }
    }
    set_bnd_vel_z(dims, component)
}

// Sample staggered velocity at arbitrary cell-center coordinates.
// vel_x lives at (x-0.5, y, z) in face coords → at index x in the vel_x array.
// To sample at cell-center position (cx, cy, cz), shift to face coords: cx+0.5.
sample_vel_x_at :: proc(dims: [3]i32, vel_x: []data.ftype, cx, cy, cz: data.ftype) -> data.ftype {
    return trilinear_interpolate_staggered(dims, vel_x, idx_vx, cx + 0.5, cy, cz)
}

sample_vel_y_at :: proc(dims: [3]i32, vel_y: []data.ftype, cx, cy, cz: data.ftype) -> data.ftype {
    return trilinear_interpolate_staggered(dims, vel_y, idx_vy, cx, cy + 0.5, cz)
}

sample_vel_z_at :: proc(dims: [3]i32, vel_z: []data.ftype, cx, cy, cz: data.ftype) -> data.ftype {
    return trilinear_interpolate_staggered(dims, vel_z, idx_vz, cx, cy, cz + 0.5)
}

// ---------------------------------------------------------------------------
// Projection (pressure solve)
// ---------------------------------------------------------------------------

project :: proc(dims: [3]i32, vel_x, vel_y, vel_z: []data.ftype, pressure, divergence: []data.ftype) {
    inv_dx := cast(data.ftype)dims.x
    inv_dy := cast(data.ftype)dims.y
    inv_dz := cast(data.ftype)dims.z

    // MAC divergence: direct face-to-face difference, no factor of 0.5
    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                xyz := idx(dims, x, y, z)
                divergence[xyz] = -((vel_x[idx_vx(dims, x + 1, y, z)] - vel_x[idx_vx(dims, x, y, z)]) * inv_dx +
                                    (vel_y[idx_vy(dims, x, y + 1, z)] - vel_y[idx_vy(dims, x, y, z)]) * inv_dy +
                                    (vel_z[idx_vz(dims, x, y, z + 1)] - vel_z[idx_vz(dims, x, y, z)]) * inv_dz)
                pressure[xyz] = 0
            }
        }
    }
    set_bnd_scalar(dims, divergence)
    set_bnd_scalar(dims, pressure)

    gauss_seidel_solve(dims, pressure, divergence, alpha_scale = 1.0, center_weight = 0, max_iter = 20)

    // MAC pressure gradient: face between cells x-1 and x sees p[x] - p[x-1]
    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 2..=dims.x {
                vel_x[idx_vx(dims, x, y, z)] -= (pressure[idx(dims, x, y, z)] - pressure[idx(dims, x - 1, y, z)]) * inv_dx
            }
        }
    }
    for z in 1..=dims.z {
        for y in 2..=dims.y {
            for x in 1..=dims.x {
                vel_y[idx_vy(dims, x, y, z)] -= (pressure[idx(dims, x, y, z)] - pressure[idx(dims, x, y - 1, z)]) * inv_dy
            }
        }
    }
    for z in 2..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                vel_z[idx_vz(dims, x, y, z)] -= (pressure[idx(dims, x, y, z)] - pressure[idx(dims, x, y, z - 1)]) * inv_dz
            }
        }
    }
    set_bnd_vel_x(dims, vel_x)
    set_bnd_vel_y(dims, vel_y)
    set_bnd_vel_z(dims, vel_z)
}

// ---------------------------------------------------------------------------
// Boundary conditions (MAC)
// ---------------------------------------------------------------------------

set_bnd_scalar :: proc(dims: [3]i32, c: []data.ftype) {
    // y walls (top/bottom)
    for z in 1..=dims.z {
        for x in 1..=dims.x {
            c[idx(dims, x, 0, z)]          = c[idx(dims, x, 1, z)]
            c[idx(dims, x, dims.y + 1, z)] = c[idx(dims, x, dims.y, z)]
        }
    }
    // x walls (left/right)
    for z in 1..=dims.z {
        for y in 1..=dims.y {
            c[idx(dims, 0, y, z)]          = c[idx(dims, 1, y, z)]
            c[idx(dims, dims.x + 1, y, z)] = c[idx(dims, dims.x, y, z)]
        }
    }
    // z walls (front/back)
    for y in 1..=dims.y {
        for x in 1..=dims.x {
            c[idx(dims, x, y, 0)]          = c[idx(dims, x, y, 1)]
            c[idx(dims, x, y, dims.z + 1)] = c[idx(dims, x, y, dims.z)]
        }
    }
    // edges
    for x in 1..=dims.x {
        c[idx(dims, x, 0, 0)]                       = 0.5 * (c[idx(dims, x, 1, 0)] + c[idx(dims, x, 0, 1)])
        c[idx(dims, x, dims.y + 1, 0)]               = 0.5 * (c[idx(dims, x, dims.y, 0)] + c[idx(dims, x, dims.y + 1, 1)])
        c[idx(dims, x, 0, dims.z + 1)]               = 0.5 * (c[idx(dims, x, 1, dims.z + 1)] + c[idx(dims, x, 0, dims.z)])
        c[idx(dims, x, dims.y + 1, dims.z + 1)]       = 0.5 * (c[idx(dims, x, dims.y, dims.z + 1)] + c[idx(dims, x, dims.y + 1, dims.z)])
    }
    for y in 1..=dims.y {
        c[idx(dims, 0, y, 0)]                       = 0.5 * (c[idx(dims, 1, y, 0)] + c[idx(dims, 0, y, 1)])
        c[idx(dims, dims.x + 1, y, 0)]               = 0.5 * (c[idx(dims, dims.x, y, 0)] + c[idx(dims, dims.x + 1, y, 1)])
        c[idx(dims, 0, y, dims.z + 1)]               = 0.5 * (c[idx(dims, 1, y, dims.z + 1)] + c[idx(dims, 0, y, dims.z)])
        c[idx(dims, dims.x + 1, y, dims.z + 1)]       = 0.5 * (c[idx(dims, dims.x, y, dims.z + 1)] + c[idx(dims, dims.x + 1, y, dims.z)])
    }
    for z in 1..=dims.z {
        c[idx(dims, 0, 0, z)]                       = 0.5 * (c[idx(dims, 1, 0, z)] + c[idx(dims, 0, 1, z)])
        c[idx(dims, dims.x + 1, 0, z)]               = 0.5 * (c[idx(dims, dims.x, 0, z)] + c[idx(dims, dims.x + 1, 1, z)])
        c[idx(dims, 0, dims.y + 1, z)]               = 0.5 * (c[idx(dims, 1, dims.y + 1, z)] + c[idx(dims, 0, dims.y, z)])
        c[idx(dims, dims.x + 1, dims.y + 1, z)]       = 0.5 * (c[idx(dims, dims.x, dims.y + 1, z)] + c[idx(dims, dims.x + 1, dims.y, z)])
    }
    // corners
    c[idx(dims, 0,          0,          0         )] = (c[idx(dims, 1,      0,          0         )] + c[idx(dims, 0,          1,      0         )] + c[idx(dims, 0,          0,          1     )]) / 3
    c[idx(dims, dims.x + 1, 0,          0         )] = (c[idx(dims, dims.x, 0,          0         )] + c[idx(dims, dims.x + 1, 1,      0         )] + c[idx(dims, dims.x + 1, 0,          1     )]) / 3
    c[idx(dims, 0,          dims.y + 1, 0         )] = (c[idx(dims, 1,      dims.y + 1, 0         )] + c[idx(dims, 0,          dims.y, 0         )] + c[idx(dims, 0,          dims.y + 1, 1     )]) / 3
    c[idx(dims, dims.x + 1, dims.y + 1, 0         )] = (c[idx(dims, dims.x, dims.y + 1, 0         )] + c[idx(dims, dims.x + 1, dims.y, 0         )] + c[idx(dims, dims.x + 1, dims.y + 1, 1     )]) / 3
    c[idx(dims, 0,          0,          dims.z + 1)] = (c[idx(dims, 1,      0,          dims.z + 1)] + c[idx(dims, 0,          1,      dims.z + 1)] + c[idx(dims, 0,          0,          dims.z)]) / 3
    c[idx(dims, dims.x + 1, 0,          dims.z + 1)] = (c[idx(dims, dims.x, 0,          dims.z + 1)] + c[idx(dims, dims.x + 1, 1,      dims.z + 1)] + c[idx(dims, dims.x + 1, 0,          dims.z)]) / 3
    c[idx(dims, 0,          dims.y + 1, dims.z + 1)] = (c[idx(dims, 1,      dims.y + 1, dims.z + 1)] + c[idx(dims, 0,          dims.y, dims.z + 1)] + c[idx(dims, 0,          dims.y + 1, dims.z)]) / 3
    c[idx(dims, dims.x + 1, dims.y + 1, dims.z + 1)] = (c[idx(dims, dims.x, dims.y + 1, dims.z + 1)] + c[idx(dims, dims.x + 1, dims.y, dims.z + 1)] + c[idx(dims, dims.x + 1, dims.y + 1, dims.z)]) / 3
}

set_bnd_vel_x :: proc(dims: [3]i32, c: []data.ftype) {
    for z in 1..=dims.z {
        for y in 1..=dims.y {
            c[idx_vx(dims, 0, y, z)]              = -c[idx_vx(dims, 1, y, z)]
            c[idx_vx(dims, dims.x + 2, y, z)]     = -c[idx_vx(dims, dims.x + 1, y, z)]
        }
    }
    for z in 1..=dims.z {
        for x in 1..=dims.x + 1 {
            c[idx_vx(dims, x, 0, z)]              = c[idx_vx(dims, x, 1, z)]
            c[idx_vx(dims, x, dims.y + 1, z)]     = c[idx_vx(dims, x, dims.y, z)]
        }
    }
    for y in 1..=dims.y {
        for x in 1..=dims.x + 1 {
            c[idx_vx(dims, x, y, 0)]              = c[idx_vx(dims, x, y, 1)]
            c[idx_vx(dims, x, y, dims.z + 1)]     = c[idx_vx(dims, x, y, dims.z)]
        }
    }
    if active_bc != nil && active_bc.vel_x != nil {
        active_bc.vel_x(dims, c)
    }
}

set_bnd_vel_y :: proc(dims: [3]i32, c: []data.ftype) {
    for z in 1..=dims.z {
        for x in 1..=dims.x {
            c[idx_vy(dims, x, 0, z)]              = -c[idx_vy(dims, x, 1, z)]
            c[idx_vy(dims, x, dims.y + 2, z)]     = -c[idx_vy(dims, x, dims.y + 1, z)]
        }
    }
    for z in 1..=dims.z {
        for y in 1..=dims.y + 1 {
            c[idx_vy(dims, 0, y, z)]              = c[idx_vy(dims, 1, y, z)]
            c[idx_vy(dims, dims.x + 1, y, z)]     = c[idx_vy(dims, dims.x, y, z)]
        }
    }
    for y in 1..=dims.y + 1 {
        for x in 1..=dims.x {
            c[idx_vy(dims, x, y, 0)]              = c[idx_vy(dims, x, y, 1)]
            c[idx_vy(dims, x, y, dims.z + 1)]     = c[idx_vy(dims, x, y, dims.z)]
        }
    }
    if active_bc != nil && active_bc.vel_y != nil {
        active_bc.vel_y(dims, c)
    }
}

set_bnd_vel_z :: proc(dims: [3]i32, c: []data.ftype) {
    for y in 1..=dims.y {
        for x in 1..=dims.x {
            c[idx_vz(dims, x, y, 0)]              = -c[idx_vz(dims, x, y, 1)]
            c[idx_vz(dims, x, y, dims.z + 2)]     = -c[idx_vz(dims, x, y, dims.z + 1)]
        }
    }
    for z in 1..=dims.z + 1 {
        for y in 1..=dims.y {
            c[idx_vz(dims, 0, y, z)]              = c[idx_vz(dims, 1, y, z)]
            c[idx_vz(dims, dims.x + 1, y, z)]     = c[idx_vz(dims, dims.x, y, z)]
        }
    }
    for z in 1..=dims.z + 1 {
        for x in 1..=dims.x {
            c[idx_vz(dims, x, 0, z)]              = c[idx_vz(dims, x, 1, z)]
            c[idx_vz(dims, x, dims.y + 1, z)]     = c[idx_vz(dims, x, dims.y, z)]
        }
    }
    if active_bc != nil && active_bc.vel_z != nil {
        active_bc.vel_z(dims, c)
    }
}

// ---------------------------------------------------------------------------
// Boundary callback type — called after default set_bnd to impose Dirichlet BCs
// ---------------------------------------------------------------------------

BoundaryCallbackProc :: #type proc(dims: [3]i32, c: []data.ftype)

BoundaryConditions :: struct {
    vel_x: BoundaryCallbackProc,
    vel_y: BoundaryCallbackProc,
    vel_z: BoundaryCallbackProc,
}

// active BCs set by simulation_step, read by set_bnd_vel_* during GS iterations
@(private = "file")
active_bc: ^BoundaryConditions

// ---------------------------------------------------------------------------
// Timestep
// ---------------------------------------------------------------------------

density_timestep :: proc(simulation_data: ^data.SimulationData, dt: data.ftype) {
    dims := simulation_data.dims
    density := simulation_data.density[:]
    density_prev := simulation_data.density_prev[:]

    add_source(density, density_prev, dt)
    data.swap(&density, &density_prev)
    diffuse(dims, density, density_prev, simulation_data.diffusion_rate, dt)
    data.swap(&density, &density_prev)
    advect_scalar(dims, density, density_prev, simulation_data.velocity_x[:], simulation_data.velocity_y[:], simulation_data.velocity_z[:], dt)
}

velocity_step :: proc(simulation_data: ^data.SimulationData, dt: data.ftype) {
    dims := simulation_data.dims
    vel_x := simulation_data.velocity_x[:]
    vel_x_prev := simulation_data.velocity_x_prev[:]
    vel_y := simulation_data.velocity_y[:]
    vel_y_prev := simulation_data.velocity_y_prev[:]
    vel_z := simulation_data.velocity_z[:]
    vel_z_prev := simulation_data.velocity_z_prev[:]

    add_source(vel_x, vel_x_prev, dt)
    add_source(vel_y, vel_y_prev, dt)
    add_source(vel_z, vel_z_prev, dt)

    data.swap(&vel_x, &vel_x_prev)
    diffuse_vel_x(dims, vel_x, vel_x_prev, simulation_data.viscosity, dt)
    data.swap(&vel_y, &vel_y_prev)
    diffuse_vel_y(dims, vel_y, vel_y_prev, simulation_data.viscosity, dt)
    data.swap(&vel_z, &vel_z_prev)
    diffuse_vel_z(dims, vel_z, vel_z_prev, simulation_data.viscosity, dt)

    project(dims, vel_x, vel_y, vel_z, simulation_data.pressure[:], simulation_data.divergence[:])

    data.swap(&vel_x, &vel_x_prev)
    data.swap(&vel_y, &vel_y_prev)
    data.swap(&vel_z, &vel_z_prev)
    advect_vel_x(dims, vel_x, vel_x_prev, vel_x_prev, vel_y_prev, vel_z_prev, dt)
    advect_vel_y(dims, vel_y, vel_y_prev, vel_x_prev, vel_y_prev, vel_z_prev, dt)
    advect_vel_z(dims, vel_z, vel_z_prev, vel_x_prev, vel_y_prev, vel_z_prev, dt)

    project(dims, vel_x, vel_y, vel_z, simulation_data.pressure[:], simulation_data.divergence[:])
}

simulation_step :: proc(simulation_data: ^data.SimulationData, bc: ^BoundaryConditions, dt: data.ftype) {
    active_bc = bc
    velocity_step(simulation_data, dt)
    density_timestep(simulation_data, dt)
    active_bc = nil
    data.zero_array(simulation_data.velocity_x_prev[:])
    data.zero_array(simulation_data.velocity_y_prev[:])
    data.zero_array(simulation_data.velocity_z_prev[:])
    data.zero_array(simulation_data.density_prev[:])
}
