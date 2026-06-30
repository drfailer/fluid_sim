package stam

import "../data"

//
// source: https://graphics.cs.cmu.edu/nsp/course/15-464/Fall09/papers/StamFluidforGames.pdf
//
// This code assumes that the halo width is 1
//

idx :: data.idx

add_source :: proc(dst: []data.ftype, src: []data.ftype, dt: data.ftype) {
    assert(len(dst) == len(src))
    for i in 0..<len(dst) {
        dst[i] += dt * src[i]
    }
}

// we task float coordinates, and we do the interpolation to get a more
// accurate value
// NOTE: that this function assumes that the coordinates are valid.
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
    if dims.z == 1 { // don't take the z axis in 2D
        z0 = 1
        z1 = 1
        sz0 = 1
        sz1 = 0
    }
    return sx0 * (sy0 * (sz0 * values[idx(dims, x0, y0, z0)] +
                         sz1 * values[idx(dims, x0, y0, z1)]) +
                  sy1 * (sz0 * values[idx(dims, x0, y1, z0)] +
                         sz1 * values[idx(dims, x0, y1, z1)])) +
           sx1 * (sy0 * (sz0 * values[idx(dims, x1, y0, z0)] +
                         sz1 * values[idx(dims, x1, y0, z1)]) +
                  sy1 * (sz0 * values[idx(dims, x1, y1, z0)] +
                         sz1 * values[idx(dims, x1, y1, z1)]))
}

// Gauss-Seidel relaxation solver
// IMPORTANT: this is a simplified version of Gauss-Seidel that uses the cubic/squared grid formula, it should not be used for physic simulation.
gauss_seidel_solve :: proc(dims: [3]i32, set_bnd_mode: SetBndMode, component, component_prev: []data.ftype, alpha_scale, center_weight: data.ftype, max_iter: int) {
    // since the grid is non-cubic, we will have different values per axis
    inv_dx2 := data.ftype(dims.x * dims.x)
    inv_dy2 := data.ftype(dims.y * dims.y)
    inv_dz2 := 0.0 if dims.z == 1 else data.ftype(dims.z * dims.z) // we zero it out in 2D case
    // alpha per axis
    alpha_x := alpha_scale * inv_dx2
    alpha_y := alpha_scale * inv_dy2
    alpha_z := alpha_scale * inv_dz2
    // pre-invert the denominator, and sum the contributions (1 for the cell + 2 alpha per axis)
    beta := 1 / (center_weight + 2 * (alpha_x + alpha_y + alpha_z))

    for _ in 0..<max_iter {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                for x in 1..=dims.x {
                    xyz := idx(dims, x, y, z)
                    nx := component[idx(dims, x + 1, y,     z    )] + component[idx(dims, x - 1, y,     z    )]
                    ny := component[idx(dims, x,     y + 1, z    )] + component[idx(dims, x,     y - 1, z    )]
                    nz := component[idx(dims, x,     y,     z + 1)] + component[idx(dims, x,     y,     z - 1)]
                    component[xyz] = (component_prev[xyz] + (alpha_x * nx + alpha_y * ny + alpha_z * nz)) * beta
                }
            }
        }
        set_bnd(dims, set_bnd_mode, component)
    }
}

diffuse :: proc(dims: [3]i32, set_bnd_mode: SetBndMode, component, component_prev: []data.ftype, diff: data.ftype, dt: data.ftype) {
    gauss_seidel_solve(dims, set_bnd_mode, component, component_prev, alpha_scale = diff * dt, center_weight = 1.0, max_iter = 20)
}

advect :: proc(dims: [3]i32, set_bnd_mode: SetBndMode, component, component_prev: []data.ftype, vel_x, vel_y, vel_z: []data.ftype, dt: data.ftype) {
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

                // standard vvv
                // // take the velocity at the current position, and trace the particle back
                // backtracked_x := clamp(cast(data.ftype)x - dt_x * vel_x[xyz], 0.5, cast(data.ftype)dims.x + 0.5)
                // backtracked_y := clamp(cast(data.ftype)y - dt_y * vel_y[xyz], 0.5, cast(data.ftype)dims.y + 0.5)
                // backtracked_z := clamp(cast(data.ftype)z - dt_z * vel_z[xyz], 0.5, cast(data.ftype)dims.z + 0.5)
                // // here we have to do a trilinear interpolsation to get a more precise value
                // component[xyz] = trilinear_interpolate(dims, component_prev, backtracked_x, backtracked_y, backtracked_z)

                // rk2 vvv
                // get the position at half dt
                x_mid := clamp(cast(data.ftype)x - half_dt_x * vel_x[xyz], 0.5, cast(data.ftype)dims.x + 0.5)
                y_mid := clamp(cast(data.ftype)y - half_dt_y * vel_y[xyz], 0.5, cast(data.ftype)dims.y + 0.5)
                z_mid := clamp(cast(data.ftype)z - half_dt_z * vel_z[xyz], 0.5, cast(data.ftype)dims.z + 0.5)
                // get the velocity values
                vel_x_mid := trilinear_interpolate(dims, vel_x, x_mid, y_mid, z_mid)
                vel_y_mid := trilinear_interpolate(dims, vel_y, x_mid, y_mid, z_mid)
                vel_z_mid := trilinear_interpolate(dims, vel_z, x_mid, y_mid, z_mid)
                // backtraced position
                x_back := clamp(cast(data.ftype)x - dt_x * vel_x_mid, 0.5, cast(data.ftype)dims.x + 0.5)
                y_back := clamp(cast(data.ftype)y - dt_y * vel_y_mid, 0.5, cast(data.ftype)dims.y + 0.5)
                z_back := clamp(cast(data.ftype)z - dt_z * vel_z_mid, 0.5, cast(data.ftype)dims.z + 0.5)
                // get the final value
                component[xyz] = trilinear_interpolate(dims, component_prev, x_back, y_back, z_back)
            }
        }
    }
    set_bnd(dims, set_bnd_mode, component)
}

project :: proc(dims: [3]i32, vel_x, vel_y, vel_z: []data.ftype, pressure, divergence: []data.ftype) {
    // assuming the ttl size of each size id 1
    inv_dx := cast(data.ftype)dims.x
    inv_dy := cast(data.ftype)dims.y
    inv_dz := 0.0 if dims.z == 1 else cast(data.ftype)dims.z // make sure the z axis is not taken into account in the 2D case

    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                xyz := idx(dims, x, y, z)
                // del(u) = du/dx + dv/dy + dw/dz
                //        = (u(x + 1) - u(x - 1))/dx + (v(y + 1) - v(y - 1))/dy + (w(z + 1) - w(z - 1))/dz
                divergence[xyz] = -0.5 * ((vel_x[idx(dims, x + 1, y,     z    )] - vel_x[idx(dims, x - 1, y,     z    )]) * inv_dx +
                                          (vel_y[idx(dims, x,     y + 1, z    )] - vel_y[idx(dims, x,     y - 1, z    )]) * inv_dy +
                                          (vel_z[idx(dims, x,     y,     z + 1)] - vel_z[idx(dims, x,     y,     z - 1)]) * inv_dz)
                pressure[xyz] = 0
            }
        }
    }
    set_bnd(dims, .Divergence, divergence)
    set_bnd(dims, .Pressure, pressure)

    gauss_seidel_solve(dims, .Pressure, pressure, divergence, alpha_scale = 1.0, center_weight = 0, max_iter = 20)

    // substract the pressure gradient to the velocity (divergence free velocity: del(u) = 0 in the Navier-Stokes equation)
    // u = u - del(p) = u - (p[x + 1] - p[x - 1])/2dx
    // same on the other axis
    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                xyz := idx(dims, x, y, z)
                vel_x[xyz] -= 0.5 * (pressure[idx(dims, x + 1, y,     z    )] - pressure[idx(dims, x - 1, y,     z    )]) * inv_dx
                vel_y[xyz] -= 0.5 * (pressure[idx(dims, x,     y + 1, z    )] - pressure[idx(dims, x,     y - 1, z    )]) * inv_dy
                vel_z[xyz] -= 0.5 * (pressure[idx(dims, x,     y,     z + 1)] - pressure[idx(dims, x,     y,     z - 1)]) * inv_dz
            }
        }
    }
    set_bnd(dims, .VelocityX, vel_x)
    set_bnd(dims, .VelocityY, vel_y)
    set_bnd(dims, .VelocityZ, vel_z)
}

SetBndMode :: enum {
    Pressure,
    Density,
    Divergence,
    VelocityX,
    VelocityY,
    VelocityZ,
}

//
// We consider the space as a box for now, and we use the following conditions:
// - symmetry for the walls
// - average for the edges and corners
//
set_bnd :: proc(dims: [3]i32, mode: SetBndMode, component: []data.ftype) {
    // set top and bottom (x.z planes)
    for z in 1..=dims.z {
        for x in 1..=dims.x {
            component[idx(dims, x, 0,          z)] = -component[idx(dims, x, 1,      z)] if mode == .VelocityY else component[idx(dims, x, 1,      z)]
            component[idx(dims, x, dims.y + 1, z)] = -component[idx(dims, x, dims.y, z)] if mode == .VelocityY else component[idx(dims, x, dims.y, z)]
        }
    }
    // set left and right (y.z planes)
    for z in 1..=dims.z {
        for y in 1..=dims.y {
            component[idx(dims, 0,          y, z)] = -component[idx(dims, 1,      y, z)] if mode == .VelocityX else component[idx(dims, 1,      y, z)]
            component[idx(dims, dims.x + 1, y, z)] = -component[idx(dims, dims.x, y, z)] if mode == .VelocityX else component[idx(dims, dims.x, y, z)]
        }
    }
    // set front and rear (x.y planes)
    if dims.z == 1 {
        // in 2D cases, we just copy the value to avoid the fluid to vanish
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                component[idx(dims, x, y, 0         )] = component[idx(dims, x, y, 1)]
                component[idx(dims, x, y, dims.z + 1)] = component[idx(dims, x, y, 1)]
            }
        }
    } else {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                component[idx(dims, x, y, 0         )] = -component[idx(dims, x, y, 1     )] if mode == .VelocityZ else component[idx(dims, x, y, 1     )]
                component[idx(dims, x, y, dims.z + 1)] = -component[idx(dims, x, y, dims.z)] if mode == .VelocityZ else component[idx(dims, x, y, dims.z)]
            }
        }
    }
    // in 3D we also have to average the edges
    // x edges
    for x in 1..=dims.x {
        component[idx(dims, x, 0,          0         )] = 0.5 * (component[idx(dims, x, 1,          0         )] + component[idx(dims, x, 0,          1         )])
        component[idx(dims, x, dims.y + 1, 0         )] = 0.5 * (component[idx(dims, x, dims.y,     0         )] + component[idx(dims, x, dims.y + 1, 1         )])
        component[idx(dims, x, 0,          dims.z + 1)] = 0.5 * (component[idx(dims, x, 1,          dims.z + 1)] + component[idx(dims, x, 0,          dims.z    )])
        component[idx(dims, x, dims.y + 1, dims.z + 1)] = 0.5 * (component[idx(dims, x, dims.y,     dims.z + 1)] + component[idx(dims, x, dims.y + 1, dims.z    )])
    }

    // y edges
    for y in 1..=dims.y {
        component[idx(dims, 0,          y, 0         )] = 0.5 * (component[idx(dims, 1,      y, 0         )] + component[idx(dims, 0,          y, 1     )])
        component[idx(dims, dims.x + 1, y, 0         )] = 0.5 * (component[idx(dims, dims.x, y, 0         )] + component[idx(dims, dims.x + 1, y, 1     )])
        component[idx(dims, 0,          y, dims.z + 1)] = 0.5 * (component[idx(dims, 1,      y, dims.z + 1)] + component[idx(dims, 0,          y, dims.z    )])
        component[idx(dims, dims.x + 1, y, dims.z + 1)] = 0.5 * (component[idx(dims, dims.x, y, dims.z + 1)] + component[idx(dims, dims.x + 1, y, dims.z    )])
    }

    // z edges
    for z in 1..=dims.z {
        component[idx(dims, 0,          0,          z)] = 0.5 * (component[idx(dims, 1,      0,          z)] + component[idx(dims, 0,          1,          z)])
        component[idx(dims, dims.x + 1, 0,          z)] = 0.5 * (component[idx(dims, dims.x, 0,          z)] + component[idx(dims, dims.x + 1, 1,          z)])
        component[idx(dims, 0,          dims.y + 1, z)] = 0.5 * (component[idx(dims, 1,      dims.y + 1, z)] + component[idx(dims, 0,          dims.y,     z)])
        component[idx(dims, dims.x + 1, dims.y + 1, z)] = 0.5 * (component[idx(dims, dims.x, dims.y + 1, z)] + component[idx(dims, dims.x + 1, dims.y,     z)])
    }
    // we average on the corners
    component[idx(dims, 0,          0,          0         )] = (component[idx(dims, 1,          0,          0         )] + component[idx(dims, 0,          1,          0         )] + component[idx(dims, 0,          0,          1         )]) / 3
    component[idx(dims, dims.x + 1, 0,          0         )] = (component[idx(dims, dims.x    , 0,          0         )] + component[idx(dims, dims.x + 1, 1,          0         )] + component[idx(dims, dims.x + 1, 0,          1         )]) / 3
    component[idx(dims, 0,          dims.y + 1, 0         )] = (component[idx(dims, 1,          dims.y + 1, 0         )] + component[idx(dims, 0,          dims.y,     0         )] + component[idx(dims, 0,          dims.y + 1, 1         )]) / 3
    component[idx(dims, dims.x + 1, dims.y + 1, 0         )] = (component[idx(dims, dims.x,     dims.y + 1, 0         )] + component[idx(dims, dims.x + 1, dims.y,     0         )] + component[idx(dims, dims.x + 1, dims.y + 1, 1         )]) / 3
    component[idx(dims, 0,          0,          dims.z + 1)] = (component[idx(dims, 1,          0,          dims.z + 1)] + component[idx(dims, 0,          1,          dims.z + 1)] + component[idx(dims, 0,          0,          dims.z    )]) / 3
    component[idx(dims, dims.x + 1, 0,          dims.z + 1)] = (component[idx(dims, dims.x,     0,          dims.z + 1)] + component[idx(dims, dims.x + 1, 1,          dims.z + 1)] + component[idx(dims, dims.x + 1, 0,          dims.z    )]) / 3
    component[idx(dims, 0,          dims.y + 1, dims.z + 1)] = (component[idx(dims, 1,          dims.y + 1, dims.z + 1)] + component[idx(dims, 0,          dims.y,     dims.z + 1)] + component[idx(dims, 0,          dims.y + 1, dims.z    )]) / 3
    component[idx(dims, dims.x + 1, dims.y + 1, dims.z + 1)] = (component[idx(dims, dims.x,     dims.y + 1, dims.z + 1)] + component[idx(dims, dims.x + 1, dims.y,     dims.z + 1)] + component[idx(dims, dims.x + 1, dims.y + 1, dims.z    )]) / 3
}

density_timestep :: proc(simulation_data: ^data.SimulationData, dt: data.ftype) {
    dims := simulation_data.dims
    density := simulation_data.density[:]
    density_prev := simulation_data.density_prev[:]

    add_source(density, density_prev, dt)
    data.swap(&density, &density_prev)
    diffuse(dims, .Density, density, density_prev, simulation_data.diffusion_rate, dt)
    data.swap(&density, &density_prev)
    advect(dims, .Density, density, density_prev, simulation_data.velocity_x[:], simulation_data.velocity_y[:], simulation_data.velocity_z[:], dt)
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
    diffuse(dims, .VelocityX, vel_x, vel_x_prev, simulation_data.viscosity, dt)
    data.swap(&vel_y, &vel_y_prev)
    diffuse(dims, .VelocityY, vel_y, vel_y_prev, simulation_data.viscosity, dt)
    data.swap(&vel_z, &vel_z_prev)
    diffuse(dims, .VelocityZ, vel_z, vel_z_prev, simulation_data.viscosity, dt)
    project(dims, vel_x, vel_y, vel_z, simulation_data.pressure[:], simulation_data.divergence[:])
    data.swap(&vel_x, &vel_x_prev)
    data.swap(&vel_y, &vel_y_prev)
    data.swap(&vel_z, &vel_z_prev)
    advect(dims, .VelocityX, vel_x, vel_x_prev, vel_x_prev, vel_y_prev, vel_z_prev, dt)
    advect(dims, .VelocityY, vel_y, vel_y_prev, vel_x_prev, vel_y_prev, vel_z_prev, dt)
    advect(dims, .VelocityZ, vel_z, vel_z_prev, vel_x_prev, vel_y_prev, vel_z_prev, dt)
    project(dims, vel_x, vel_y, vel_z, simulation_data.pressure[:], simulation_data.divergence[:])
}

simulation_step :: proc(simulation_data: ^data.SimulationData, dt: data.ftype) {
    velocity_step(simulation_data, dt)
    density_timestep(simulation_data, dt)
    // zero out the prev arrays
    data.zero_array(simulation_data.velocity_x_prev[:])
    data.zero_array(simulation_data.velocity_y_prev[:])
    data.zero_array(simulation_data.velocity_z_prev[:])
    data.zero_array(simulation_data.density_prev[:])
}
