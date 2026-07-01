package v2

import "../data"

// ---------------------------------------------------------------------------
// Solver selection
// ---------------------------------------------------------------------------

SOLVER_TYPE :: "gmg" // "gs" or "gmg"

solve :: proc(dims: [3]i32, levels: []data.GMGLevel, component, component_prev: []data.ftype, alpha_scale, center_weight: data.ftype, max_iter: int) {
    when SOLVER_TYPE == "gmg" {
        gmg_solve(dims, levels, component, component_prev, alpha_scale, center_weight)
    } else {
        gauss_seidel_solve(dims, component, component_prev, alpha_scale, center_weight, max_iter)
    }
}

solve_vel :: proc(dims: [3]i32, loop_dims: [3]i32, idx_fn: IdxProc, component, component_prev: []data.ftype, alpha_scale, center_weight: data.ftype, max_iter: int, set_bnd_fn: proc(dims: [3]i32, component: []data.ftype)) {
    gauss_seidel_solve_vel(dims, loop_dims, idx_fn, component, component_prev, alpha_scale, center_weight, max_iter, set_bnd_fn)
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

// ---------------------------------------------------------------------------
// GMG helpers
// ---------------------------------------------------------------------------

compute_residual :: proc(dims: [3]i32, r, u, f: []data.ftype, alpha_scale, center_weight: data.ftype) {
    alpha_x := alpha_scale * data.ftype(dims.x * dims.x)
    alpha_y := alpha_scale * data.ftype(dims.y * dims.y)
    alpha_z := alpha_scale * data.ftype(dims.z * dims.z)
    diag := center_weight + 2 * (alpha_x + alpha_y + alpha_z)

    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                xyz := idx(dims, x, y, z)
                nx := u[idx(dims, x + 1, y, z)] + u[idx(dims, x - 1, y, z)]
                ny := u[idx(dims, x, y + 1, z)] + u[idx(dims, x, y - 1, z)]
                nz := u[idx(dims, x, y, z + 1)] + u[idx(dims, x, y, z - 1)]
                r[xyz] = f[xyz] - (diag * u[xyz] - alpha_x * nx - alpha_y * ny - alpha_z * nz)
            }
        }
    }
    set_bnd_scalar(dims, r)
}

restrict_scalar :: proc(fine_dims, coarse_dims: [3]i32, coarse, fine: []data.ftype) {
    is_2d := fine_dims.z == 1

    if is_2d {
        for cy in 1..=coarse_dims.y {
            for cx in 1..=coarse_dims.x {
                fx := 2 * cx - 1
                fy := 2 * cy - 1
                coarse[idx(coarse_dims, cx, cy, cz)] = 0.25 * (
                    fine[idx(fine_dims, fx,     fy,     1)] +
                    fine[idx(fine_dims, fx + 1, fy,     1)] +
                    fine[idx(fine_dims, fx,     fy + 1, 1)] +
                    fine[idx(fine_dims, fx + 1, fy + 1, 1)])
            }
        }
    } else {
        for cz in 1..=coarse_dims.z {
            for cy in 1..=coarse_dims.y {
                for cx in 1..=coarse_dims.x {
                    fx := 2 * cx - 1
                    fy := 2 * cy - 1
                    fz := 2 * cz - 1
                    coarse[idx(coarse_dims, cx, cy, cz)] = 0.125 * (
                        fine[idx(fine_dims, fx,     fy,     fz    )] +
                        fine[idx(fine_dims, fx + 1, fy,     fz    )] +
                        fine[idx(fine_dims, fx,     fy + 1, fz    )] +
                        fine[idx(fine_dims, fx + 1, fy + 1, fz    )] +
                        fine[idx(fine_dims, fx,     fy,     fz + 1)] +
                        fine[idx(fine_dims, fx + 1, fy,     fz + 1)] +
                        fine[idx(fine_dims, fx,     fy + 1, fz + 1)] +
                        fine[idx(fine_dims, fx + 1, fy + 1, fz + 1)])
                }
            }
        }
    }
    set_bnd_scalar(coarse_dims, coarse)
}

prolongate_and_correct :: proc(fine_dims, coarse_dims: [3]i32, fine, coarse: []data.ftype) {
    is_2d := fine_dims.z == 1

    if is_2d {
        for cy in 1..=coarse_dims.y {
            for cx in 1..=coarse_dims.x {
                val := coarse[idx(coarse_dims, cx, cy, cz)]
                fx := 2 * cx - 1
                fy := 2 * cy - 1
                fine[idx(fine_dims, fx,     fy,     1)] += val
                fine[idx(fine_dims, fx + 1, fy,     1)] += val
                fine[idx(fine_dims, fx,     fy + 1, 1)] += val
                fine[idx(fine_dims, fx + 1, fy + 1, 1)] += val
            }
        }
    } else {
        for cz in 1..=coarse_dims.z {
            for cy in 1..=coarse_dims.y {
                for cx in 1..=coarse_dims.x {
                    val := coarse[idx(coarse_dims, cx, cy, cz)]
                    fx := 2 * cx - 1
                    fy := 2 * cy - 1
                    fz := 2 * cz - 1
                    fine[idx(fine_dims, fx,     fy,     fz    )] += val
                    fine[idx(fine_dims, fx + 1, fy,     fz    )] += val
                    fine[idx(fine_dims, fx,     fy + 1, fz    )] += val
                    fine[idx(fine_dims, fx + 1, fy + 1, fz    )] += val
                    fine[idx(fine_dims, fx,     fy,     fz + 1)] += val
                    fine[idx(fine_dims, fx + 1, fy,     fz + 1)] += val
                    fine[idx(fine_dims, fx,     fy + 1, fz + 1)] += val
                    fine[idx(fine_dims, fx + 1, fy + 1, fz + 1)] += val
                }
            }
        }
    }
    set_bnd_scalar(fine_dims, fine)
}

// ---------------------------------------------------------------------------
// GMG V-cycle solver
// ---------------------------------------------------------------------------

GMG_PRE_SMOOTH  :: 2
GMG_POST_SMOOTH :: 2
GMG_BOTTOM_ITER :: 50
GMG_NUM_VCYCLES :: 4

gmg_solve :: proc(dims: [3]i32, levels: []data.GMGLevel, component, component_prev: []data.ftype, alpha_scale, center_weight: data.ftype) {
    num_levels := len(levels)

    for _ in 0..<GMG_NUM_VCYCLES {
        // Down sweep
        for l in 0..<num_levels - 1 {
            l_dims := levels[l].dims
            u_l := l == 0 ? component      : levels[l].u[:]
            f_l := l == 0 ? component_prev  : levels[l].f[:]

            gauss_seidel_solve(l_dims, u_l, f_l, alpha_scale, center_weight, GMG_PRE_SMOOTH)
            compute_residual(l_dims, levels[l].r[:], u_l, f_l, alpha_scale, center_weight)
            restrict_scalar(l_dims, levels[l + 1].dims, levels[l + 1].f[:], levels[l].r[:])
            data.zero_array(levels[l + 1].u[:])
        }

        // Bottom solve
        last := num_levels - 1
        gauss_seidel_solve(levels[last].dims, levels[last].u[:], levels[last].f[:], alpha_scale, center_weight, GMG_BOTTOM_ITER)

        // Up sweep
        l := num_levels - 2
        for l >= 0 {
            u_l := l == 0 ? component      : levels[l].u[:]
            f_l := l == 0 ? component_prev  : levels[l].f[:]

            prolongate_and_correct(levels[l].dims, levels[l + 1].dims, u_l, levels[l + 1].u[:])
            gauss_seidel_solve(levels[l].dims, u_l, f_l, alpha_scale, center_weight, GMG_POST_SMOOTH)
            l -= 1
        }
    }
}

// ---------------------------------------------------------------------------
// Velocity solver (staggered grid, expanded loop bounds)
// ---------------------------------------------------------------------------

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
