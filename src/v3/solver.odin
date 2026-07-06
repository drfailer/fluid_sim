package v3

import "../data"

GS_MAX_ITER :: 20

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

// Multi-mesh GS solve: sweep all meshes, exchange ghosts, apply BCs each iteration.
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
