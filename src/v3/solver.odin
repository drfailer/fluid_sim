package v3

import "../data"

SOLVER_TYPE :: "gmg" // "gs" or "gmg"

GS_MAX_ITER :: 20

GMG_PRE_SMOOTH  :: 2
GMG_POST_SMOOTH :: 2
GMG_BOTTOM_ITER :: 50
GMG_NUM_VCYCLES :: 4

GMGLevelsAccessor :: #type proc(m: ^Mesh) -> []data.GMGLevel

access_gmg_scalar :: proc(m: ^Mesh) -> []data.GMGLevel { return m.gmg_levels_scalar[:] }
access_gmg_vel_x  :: proc(m: ^Mesh) -> []data.GMGLevel { return m.gmg_levels_vel_x[:]  }
access_gmg_vel_y  :: proc(m: ^Mesh) -> []data.GMGLevel { return m.gmg_levels_vel_y[:]  }
access_gmg_vel_z  :: proc(m: ^Mesh) -> []data.GMGLevel { return m.gmg_levels_vel_z[:]  }

// ---------------------------------------------------------------------------
// Top-level solve dispatcher
// ---------------------------------------------------------------------------

solve :: proc(
    grid: ^MeshGrid,
    accessor: FieldAccessor,
    prev_accessor: FieldAccessor,
    gmg_accessor: GMGLevelsAccessor,
    normal_axis: i32,
    alpha_scale, center_weight: data.ftype,
    set_bnd_fn: SetBndMeshProc,
    set_bnd_local_fn: SetBndLocalProc,
) {
    when SOLVER_TYPE == "gmg" {
        gmg_solve(grid, accessor, prev_accessor, gmg_accessor, normal_axis, alpha_scale, center_weight, set_bnd_fn, set_bnd_local_fn)
    } else {
        gauss_seidel_solve(grid, accessor, prev_accessor, normal_axis, alpha_scale, center_weight, GS_MAX_ITER, set_bnd_fn)
    }
}

// ---------------------------------------------------------------------------
// Gauss-Seidel: single-mesh sweep (no BCs)
// ---------------------------------------------------------------------------

gauss_seidel_sweep :: proc(info: data.FieldInfo, dx: [3]data.ftype, component, component_prev: []data.ftype, alpha_scale, center_weight: data.ftype) {
    alpha_x := alpha_scale / data.ftype(dx.x * dx.x)
    alpha_y := alpha_scale / data.ftype(dx.y * dx.y)
    alpha_z := alpha_scale / data.ftype(dx.z * dx.z)
    beta := 1 / (center_weight + 2 * (alpha_x + alpha_y + alpha_z))
    s := info.strides

    for z in 1..=info.loop_dims.z {
        for y in 1..=info.loop_dims.y {
            for x in 1..=info.loop_dims.x {
                xyz := z * s.z + y * s.y + x * s.x
                nx := component[xyz + s.x] + component[xyz - s.x]
                ny := component[xyz + s.y] + component[xyz - s.y]
                nz := component[xyz + s.z] + component[xyz - s.z]
                component[xyz] = (component_prev[xyz] + (alpha_x * nx + alpha_y * ny + alpha_z * nz)) * beta
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Gauss-Seidel: multi-mesh orchestration
// ---------------------------------------------------------------------------

gauss_seidel_solve :: proc(
    grid: ^MeshGrid,
    accessor: FieldAccessor,
    prev_accessor: FieldAccessor,
    normal_axis: i32,
    alpha_scale, center_weight: data.ftype,
    max_iter: int,
    set_bnd_fn: SetBndMeshProc,
) {
    for _ in 0..<max_iter {
        for &m in grid.meshes {
            component, info := accessor(&m)
            component_prev, _ := prev_accessor(&m)
            gauss_seidel_sweep(info, m.dx, component, component_prev, alpha_scale, center_weight)
        }
        exchange_ghosts(grid, accessor, normal_axis)
        apply_bcs(grid, accessor, set_bnd_fn)
    }
}

// ---------------------------------------------------------------------------
// Gauss-Seidel: per-mesh with local BCs (used inside V-cycle)
// ---------------------------------------------------------------------------

gauss_seidel_solve_local :: proc(info: data.FieldInfo, dx: [3]data.ftype, component, component_prev: []data.ftype, alpha_scale, center_weight: data.ftype, max_iter: int, set_bnd_fn: SetBndLocalProc) {
    for _ in 0..<max_iter {
        gauss_seidel_sweep(info, dx, component, component_prev, alpha_scale, center_weight)
        set_bnd_fn(info.cell_dims, component)
    }
}

// ---------------------------------------------------------------------------
// GMG helpers
// ---------------------------------------------------------------------------

compute_residual :: proc(info: data.FieldInfo, dx: [3]data.ftype, r, u, f: []data.ftype, alpha_scale, center_weight: data.ftype, set_bnd_fn: SetBndLocalProc) {
    alpha_x := alpha_scale / data.ftype(dx.x * dx.x)
    alpha_y := alpha_scale / data.ftype(dx.y * dx.y)
    alpha_z := alpha_scale / data.ftype(dx.z * dx.z)
    diag := center_weight + 2 * (alpha_x + alpha_y + alpha_z)
    s := info.strides

    for z in 1..=info.loop_dims.z {
        for y in 1..=info.loop_dims.y {
            for x in 1..=info.loop_dims.x {
                xyz := z * s.z + y * s.y + x * s.x
                nx := u[xyz + s.x] + u[xyz - s.x]
                ny := u[xyz + s.y] + u[xyz - s.y]
                nz := u[xyz + s.z] + u[xyz - s.z]
                r[xyz] = f[xyz] - (diag * u[xyz] - alpha_x * nx - alpha_y * ny - alpha_z * nz)
            }
        }
    }
    set_bnd_fn(info.cell_dims, r)
}

restrict_field :: proc(fine_info, coarse_info: data.FieldInfo, coarse, fine: []data.ftype, set_bnd_fn: SetBndLocalProc) {
    fs := fine_info.strides
    cs := coarse_info.strides
    is_2d := fine_info.cell_dims.z == 1

    for cz in 1..=coarse_info.loop_dims.z {
        for cy in 1..=coarse_info.loop_dims.y {
            for cx in 1..=coarse_info.loop_dims.x {
                fx := 2 * cx - 1
                fy := 2 * cy - 1
                fz := is_2d ? cz : 2 * cz - 1
                f000 := fz * fs.z + fy * fs.y + fx * fs.x
                xy := fine[f000] + fine[f000 + fs.x] + fine[f000 + fs.y] + fine[f000 + fs.x + fs.y]
                if is_2d {
                    coarse[cz * cs.z + cy * cs.y + cx * cs.x] = 0.25 * xy
                } else {
                    f001 := f000 + fs.z
                    coarse[cz * cs.z + cy * cs.y + cx * cs.x] = 0.125 * (xy +
                        fine[f001] + fine[f001 + fs.x] + fine[f001 + fs.y] + fine[f001 + fs.x + fs.y])
                }
            }
        }
    }
    set_bnd_fn(coarse_info.cell_dims, coarse)
}

prolongate_and_correct :: proc(fine_info, coarse_info: data.FieldInfo, fine, coarse: []data.ftype, set_bnd_fn: SetBndLocalProc) {
    fs := fine_info.strides
    cs := coarse_info.strides
    is_2d := fine_info.cell_dims.z == 1
    N :: data.ftype(0.75)
    F :: data.ftype(0.25)

    for fz in 1..=fine_info.loop_dims.z {
        for fy in 1..=fine_info.loop_dims.y {
            for fx in 1..=fine_info.loop_dims.x {
                cx0, wx0 := coarse_interp_index(fx)
                cy0, wy0 := coarse_interp_index(fy)
                cx1 := cx0 + 1
                cy1 := cy0 + 1
                wx1 := N + F - wx0
                wy1 := N + F - wy0

                if is_2d {
                    cz := fz
                    fine[fz * fs.z + fy * fs.y + fx * fs.x] +=
                        wx0 * wy0 * coarse[cz * cs.z + cy0 * cs.y + cx0 * cs.x] +
                        wx1 * wy0 * coarse[cz * cs.z + cy0 * cs.y + cx1 * cs.x] +
                        wx0 * wy1 * coarse[cz * cs.z + cy1 * cs.y + cx0 * cs.x] +
                        wx1 * wy1 * coarse[cz * cs.z + cy1 * cs.y + cx1 * cs.x]
                } else {
                    cz0, wz0 := coarse_interp_index(fz)
                    cz1 := cz0 + 1
                    wz1 := N + F - wz0
                    fine[fz * fs.z + fy * fs.y + fx * fs.x] +=
                        wx0 * wy0 * wz0 * coarse[cz0 * cs.z + cy0 * cs.y + cx0 * cs.x] +
                        wx1 * wy0 * wz0 * coarse[cz0 * cs.z + cy0 * cs.y + cx1 * cs.x] +
                        wx0 * wy1 * wz0 * coarse[cz0 * cs.z + cy1 * cs.y + cx0 * cs.x] +
                        wx1 * wy1 * wz0 * coarse[cz0 * cs.z + cy1 * cs.y + cx1 * cs.x] +
                        wx0 * wy0 * wz1 * coarse[cz1 * cs.z + cy0 * cs.y + cx0 * cs.x] +
                        wx1 * wy0 * wz1 * coarse[cz1 * cs.z + cy0 * cs.y + cx1 * cs.x] +
                        wx0 * wy1 * wz1 * coarse[cz1 * cs.z + cy1 * cs.y + cx0 * cs.x] +
                        wx1 * wy1 * wz1 * coarse[cz1 * cs.z + cy1 * cs.y + cx1 * cs.x]
                }
            }
        }
    }
    set_bnd_fn(fine_info.cell_dims, fine)
}

coarse_interp_index :: proc(fi: i32) -> (ci: i32, w_near: data.ftype) {
    if fi % 2 == 1 {
        return (fi + 1) / 2, 0.75
    } else {
        return fi / 2, 0.25
    }
}

// ---------------------------------------------------------------------------
// GMG V-cycle (per-mesh, levels 1+ only — level 0 handled by orchestrator)
// ---------------------------------------------------------------------------

gmg_vcycle_inner :: proc(levels: []data.GMGLevel, alpha_scale, center_weight: data.ftype, set_bnd_fn: SetBndLocalProc) {
    num_levels := len(levels)
    if num_levels < 2 { return }

    // Down sweep from level 1
    for l in 1..<num_levels - 1 {
        info := levels[l].info
        dx := levels[l].dx
        gauss_seidel_solve_local(info, dx, levels[l].u[:], levels[l].f[:], alpha_scale, center_weight, GMG_PRE_SMOOTH, set_bnd_fn)
        compute_residual(info, dx, levels[l].r[:], levels[l].u[:], levels[l].f[:], alpha_scale, center_weight, set_bnd_fn)
        restrict_field(info, levels[l + 1].info, levels[l + 1].f[:], levels[l].r[:], set_bnd_fn)
        data.zero_array(levels[l + 1].u[:])
    }

    // Bottom solve
    last := num_levels - 1
    gauss_seidel_solve_local(levels[last].info, levels[last].dx, levels[last].u[:], levels[last].f[:], alpha_scale, center_weight, GMG_BOTTOM_ITER, set_bnd_fn)

    // Up sweep back to level 1
    l := num_levels - 2
    for l >= 1 {
        prolongate_and_correct(levels[l].info, levels[l + 1].info, levels[l].u[:], levels[l + 1].u[:], set_bnd_fn)
        gauss_seidel_solve_local(levels[l].info, levels[l].dx, levels[l].u[:], levels[l].f[:], alpha_scale, center_weight, GMG_POST_SMOOTH, set_bnd_fn)
        l -= 1
    }
}

// ---------------------------------------------------------------------------
// GMG multi-mesh orchestrator
// Level 0 smoothing uses multi-mesh GS (with exchange after each sweep).
// Coarse levels (1+) run per-mesh V-cycles locally.
// ---------------------------------------------------------------------------

gmg_solve :: proc(
    grid: ^MeshGrid,
    accessor: FieldAccessor,
    prev_accessor: FieldAccessor,
    gmg_accessor: GMGLevelsAccessor,
    normal_axis: i32,
    alpha_scale, center_weight: data.ftype,
    set_bnd_fn: SetBndMeshProc,
    set_bnd_local_fn: SetBndLocalProc,
) {
    for _ in 0..<GMG_NUM_VCYCLES {
        // Pre-smooth at level 0 with multi-mesh exchange
        for _ in 0..<GMG_PRE_SMOOTH {
            for &m in grid.meshes {
                component, info := accessor(&m)
                component_prev, _ := prev_accessor(&m)
                gauss_seidel_sweep(info, m.dx, component, component_prev, alpha_scale, center_weight)
            }
            exchange_ghosts(grid, accessor, normal_axis)
            apply_bcs(grid, accessor, set_bnd_fn)
        }

        // Compute residual at level 0, restrict to level 1, run inner V-cycle
        for &m in grid.meshes {
            gmg_active_mesh = &m
            component, _ := accessor(&m)
            component_prev, _ := prev_accessor(&m)
            levels := gmg_accessor(&m)
            compute_residual(levels[0].info, levels[0].dx, levels[0].r[:], component, component_prev, alpha_scale, center_weight, set_bnd_local_fn)
            if len(levels) > 1 {
                restrict_field(levels[0].info, levels[1].info, levels[1].f[:], levels[0].r[:], set_bnd_local_fn)
                data.zero_array(levels[1].u[:])
                gmg_vcycle_inner(levels, alpha_scale, center_weight, set_bnd_local_fn)
                prolongate_and_correct(levels[0].info, levels[1].info, component, levels[1].u[:], set_bnd_local_fn)
            }
        }
        exchange_ghosts(grid, accessor, normal_axis)
        apply_bcs(grid, accessor, set_bnd_fn)

        // Post-smooth at level 0 with multi-mesh exchange
        for _ in 0..<GMG_POST_SMOOTH {
            for &m in grid.meshes {
                component, info := accessor(&m)
                component_prev, _ := prev_accessor(&m)
                gauss_seidel_sweep(info, m.dx, component, component_prev, alpha_scale, center_weight)
            }
            exchange_ghosts(grid, accessor, normal_axis)
            apply_bcs(grid, accessor, set_bnd_fn)
        }
    }
}
