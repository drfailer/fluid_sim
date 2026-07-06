package v3

import "core:fmt"

import "../data"

// ---------------------------------------------------------------------------
// Trilinear interpolation (same as v2, operates on local mesh dims)
// ---------------------------------------------------------------------------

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
// add_source
// ---------------------------------------------------------------------------

add_source :: proc(dst: []data.ftype, src: []data.ftype, dt: data.ftype) {
    assert(len(dst) == len(src))
    for i in 0..<len(dst) {
        dst[i] += dt * src[i]
    }
}

// ---------------------------------------------------------------------------
// Diffusion
// ---------------------------------------------------------------------------

diffuse :: proc(grid: ^MeshGrid, accessor, prev_accessor: FieldAccessor, gmg_accessor: GMGLevelsAccessor, normal_axis: i32, diff, dt: data.ftype, set_bnd_fn: SetBndMeshProc, set_bnd_local_fn: SetBndLocalProc) {
    solve(grid, accessor, prev_accessor, gmg_accessor, normal_axis, alpha_scale = diff * dt, center_weight = 1.0, set_bnd_fn = set_bnd_fn, set_bnd_local_fn = set_bnd_local_fn)
}

// ---------------------------------------------------------------------------
// Advection — uses global_dims for velocity scaling (cell_size = 1/global_dims)
// ---------------------------------------------------------------------------

advect_scalar :: proc(m: ^Mesh, global_dims: [3]i32, dt: data.ftype) {
    dims := m.local_dims
    dt_x := dt * data.ftype(global_dims.x)
    dt_y := dt * data.ftype(global_dims.y)
    dt_z := dt * data.ftype(global_dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    component      := m.density[:]
    component_prev := m.density_prev[:]
    src_vel_x      := m.velocity_x[:]
    src_vel_y      := m.velocity_y[:]
    src_vel_z      := m.velocity_z[:]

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
}

advect_vel_x :: proc(m: ^Mesh, global_dims: [3]i32, dt: data.ftype) {
    dims := m.local_dims
    dt_x := dt * data.ftype(global_dims.x)
    dt_y := dt * data.ftype(global_dims.y)
    dt_z := dt * data.ftype(global_dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    component      := m.velocity_x[:]
    component_prev := m.velocity_x_prev[:]
    src_vel_x      := m.velocity_x_prev[:]
    src_vel_y      := m.velocity_y_prev[:]
    src_vel_z      := m.velocity_z_prev[:]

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

                x_mid := clamp(fx - half_dt_x * vel_x, 0.5, cast(data.ftype)dims.x + 0.5)
                y_mid := clamp(fy - half_dt_y * vel_y, 0.5, cast(data.ftype)dims.y + 0.5)
                z_mid := clamp(fz - half_dt_z * vel_z, 0.5, cast(data.ftype)dims.z + 0.5)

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
}

advect_vel_y :: proc(m: ^Mesh, global_dims: [3]i32, dt: data.ftype) {
    dims := m.local_dims
    dt_x := dt * data.ftype(global_dims.x)
    dt_y := dt * data.ftype(global_dims.y)
    dt_z := dt * data.ftype(global_dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    component      := m.velocity_y[:]
    component_prev := m.velocity_y_prev[:]
    src_vel_x      := m.velocity_x_prev[:]
    src_vel_y      := m.velocity_y_prev[:]
    src_vel_z      := m.velocity_z_prev[:]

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
}

advect_vel_z :: proc(m: ^Mesh, global_dims: [3]i32, dt: data.ftype) {
    dims := m.local_dims
    dt_x := dt * data.ftype(global_dims.x)
    dt_y := dt * data.ftype(global_dims.y)
    dt_z := dt * data.ftype(global_dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    component      := m.velocity_z[:]
    component_prev := m.velocity_z_prev[:]
    src_vel_x      := m.velocity_x_prev[:]
    src_vel_y      := m.velocity_y_prev[:]
    src_vel_z      := m.velocity_z_prev[:]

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
}

// ---------------------------------------------------------------------------
// Projection
// ---------------------------------------------------------------------------

project :: proc(grid: ^MeshGrid) {
    // Phase 1: compute divergence and zero pressure per mesh
    for &m in grid.meshes {
        dims := m.local_dims
        inv_dx := 1.0 / m.dx.x
        inv_dy := 1.0 / m.dx.y
        inv_dz := 1.0 / m.dx.z

        for z in 1..=dims.z {
            for y in 1..=dims.y {
                for x in 1..=dims.x {
                    xyz := idx(dims, x, y, z)
                    m.divergence[xyz] = -((m.velocity_x[idx_vx(dims, x + 1, y, z)] - m.velocity_x[idx_vx(dims, x, y, z)]) * inv_dx +
                                           (m.velocity_y[idx_vy(dims, x, y + 1, z)] - m.velocity_y[idx_vy(dims, x, y, z)]) * inv_dy +
                                           (m.velocity_z[idx_vz(dims, x, y, z + 1)] - m.velocity_z[idx_vz(dims, x, y, z)]) * inv_dz)
                    m.pressure[xyz] = 0
                }
            }
        }
    }

    // Phase 2: exchange + BCs on divergence and pressure
    exchange_ghosts(grid, access_divergence)
    apply_bcs(grid, access_divergence, set_bnd_scalar)
    exchange_ghosts(grid, access_pressure)
    apply_bcs(grid, access_pressure, set_bnd_scalar)

    // Phase 3: pressure solve (always GS — per-mesh GMG diverges for pure Poisson due to nullspace)
    gauss_seidel_solve(grid, access_pressure, access_divergence, -1, alpha_scale = 1.0, center_weight = 0, max_iter = GS_MAX_ITER, set_bnd_fn = set_bnd_scalar)

    // Phase 4: gradient subtraction
    exchange_ghosts(grid, access_pressure)
    for &m in grid.meshes {
        dims := m.local_dims
        inv_dx := 1.0 / m.dx.x
        inv_dy := 1.0 / m.dx.y
        inv_dz := 1.0 / m.dx.z

        for z in 1..=dims.z {
            for y in 1..=dims.y {
                for x in 2..=dims.x {
                    m.velocity_x[idx_vx(dims, x, y, z)] -= (m.pressure[idx(dims, x, y, z)] - m.pressure[idx(dims, x - 1, y, z)]) * inv_dx
                }
            }
        }
        for z in 1..=dims.z {
            for y in 2..=dims.y {
                for x in 1..=dims.x {
                    m.velocity_y[idx_vy(dims, x, y, z)] -= (m.pressure[idx(dims, x, y, z)] - m.pressure[idx(dims, x, y - 1, z)]) * inv_dy
                }
            }
        }
        for z in 2..=dims.z {
            for y in 1..=dims.y {
                for x in 1..=dims.x {
                    m.velocity_z[idx_vz(dims, x, y, z)] -= (m.pressure[idx(dims, x, y, z)] - m.pressure[idx(dims, x, y, z - 1)]) * inv_dz
                }
            }
        }
    }

    // Phase 5: velocity BCs
    exchange_ghosts(grid, access_velocity_x, 0)
    apply_bcs(grid, access_velocity_x, set_bnd_vel_x)
    exchange_ghosts(grid, access_velocity_y, 1)
    apply_bcs(grid, access_velocity_y, set_bnd_vel_y)
    exchange_ghosts(grid, access_velocity_z, 2)
    apply_bcs(grid, access_velocity_z, set_bnd_vel_z)
}

// ---------------------------------------------------------------------------
// Simulation steps
// ---------------------------------------------------------------------------

velocity_step :: proc(grid: ^MeshGrid, dt: data.ftype) {
    global_dims := grid.global_dims
    visc := grid.viscosity

    // add_source
    for &m in grid.meshes {
        add_source(m.velocity_x[:], m.velocity_x_prev[:], dt)
        add_source(m.velocity_y[:], m.velocity_y_prev[:], dt)
        add_source(m.velocity_z[:], m.velocity_z_prev[:], dt)
    }
    // diffuse
    for &m in grid.meshes {
        data.swap(&m.velocity_x, &m.velocity_x_prev)
    }
    diffuse(grid, access_velocity_x, access_velocity_x_prev, access_gmg_vel_x, 0, visc, dt, set_bnd_vel_x, set_bnd_vel_x_local)

    for &m in grid.meshes {
        data.swap(&m.velocity_y, &m.velocity_y_prev)
    }
    diffuse(grid, access_velocity_y, access_velocity_y_prev, access_gmg_vel_y, 1, visc, dt, set_bnd_vel_y, set_bnd_vel_y_local)

    for &m in grid.meshes {
        data.swap(&m.velocity_z, &m.velocity_z_prev)
    }
    diffuse(grid, access_velocity_z, access_velocity_z_prev, access_gmg_vel_z, 2, visc, dt, set_bnd_vel_z, set_bnd_vel_z_local)

    // project (first)
    project(grid)

    // advect
    for &m in grid.meshes {
        data.swap(&m.velocity_x, &m.velocity_x_prev)
        data.swap(&m.velocity_y, &m.velocity_y_prev)
        data.swap(&m.velocity_z, &m.velocity_z_prev)
    }
    exchange_ghosts(grid, access_velocity_x_prev, 0)
    exchange_ghosts(grid, access_velocity_y_prev, 1)
    exchange_ghosts(grid, access_velocity_z_prev, 2)
    for &m in grid.meshes {
        advect_vel_x(&m, global_dims, dt)
        advect_vel_y(&m, global_dims, dt)
        advect_vel_z(&m, global_dims, dt)
    }
    exchange_ghosts(grid, access_velocity_x, 0)
    apply_bcs(grid, access_velocity_x, set_bnd_vel_x)
    exchange_ghosts(grid, access_velocity_y, 1)
    apply_bcs(grid, access_velocity_y, set_bnd_vel_y)
    exchange_ghosts(grid, access_velocity_z, 2)
    apply_bcs(grid, access_velocity_z, set_bnd_vel_z)

    // project (second)
    project(grid)
}

density_step :: proc(grid: ^MeshGrid, dt: data.ftype) {
    global_dims := grid.global_dims
    diff := grid.diffusion_rate

    // add_source
    for &m in grid.meshes {
        add_source(m.density[:], m.density_prev[:], dt)
    }

    // diffuse
    for &m in grid.meshes {
        data.swap(&m.density, &m.density_prev)
    }
    diffuse(grid, access_density, access_density_prev, access_gmg_scalar, -1, diff, dt, set_bnd_scalar, set_bnd_scalar_local)

    // advect
    for &m in grid.meshes {
        data.swap(&m.density, &m.density_prev)
    }
    exchange_ghosts(grid, access_density_prev)
    exchange_ghosts(grid, access_velocity_x, 0)
    exchange_ghosts(grid, access_velocity_y, 1)
    exchange_ghosts(grid, access_velocity_z, 2)
    for &m in grid.meshes {
        advect_scalar(&m, global_dims, dt)
    }
    exchange_ghosts(grid, access_density)
    apply_bcs(grid, access_density, set_bnd_scalar)
}

simulation_step :: proc(grid: ^MeshGrid, bc: ^BoundaryConditions, dt: data.ftype) {
    active_bc = bc
    velocity_step(grid, dt)
    density_step(grid, dt)
    active_bc = nil

    for &m in grid.meshes {
        data.zero_array(m.velocity_x_prev[:])
        data.zero_array(m.velocity_y_prev[:])
        data.zero_array(m.velocity_z_prev[:])
        data.zero_array(m.density_prev[:])
    }
}

simulation_run_sequential :: proc(grid: ^MeshGrid, bc: ^BoundaryConditions, num_steps: int, dt: data.ftype) {
    for step in 0..<num_steps {
        simulation_step(grid, bc, dt)
        write_vtk_step(grid, "output", step)
        fmt.printf("step %d/%d done\n", step + 1, num_steps)
    }
}
