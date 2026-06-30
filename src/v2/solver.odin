package v2

import "../data"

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
