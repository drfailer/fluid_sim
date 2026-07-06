package v3

import "../data"

Face :: enum {
    X_NEG, X_POS,
    Y_NEG, Y_POS,
    Z_NEG, Z_POS,
}

Mesh :: struct {
    local_dims:    [3]i32,
    global_origin: [3]i32,
    dx:            [3]data.ftype,

    field_scalar: data.FieldInfo,
    field_vel_x:  data.FieldInfo,
    field_vel_y:  data.FieldInfo,
    field_vel_z:  data.FieldInfo,

    velocity_x:      [dynamic]data.ftype,
    velocity_x_prev: [dynamic]data.ftype,
    velocity_y:      [dynamic]data.ftype,
    velocity_y_prev: [dynamic]data.ftype,
    velocity_z:      [dynamic]data.ftype,
    velocity_z_prev: [dynamic]data.ftype,
    density:         [dynamic]data.ftype,
    density_prev:    [dynamic]data.ftype,
    pressure:        [dynamic]data.ftype,
    divergence:      [dynamic]data.ftype,

    gmg_levels_scalar: [dynamic]data.GMGLevel,
    gmg_levels_vel_x:  [dynamic]data.GMGLevel,
    gmg_levels_vel_y:  [dynamic]data.GMGLevel,
    gmg_levels_vel_z:  [dynamic]data.GMGLevel,

    neighbors: [Face]^Mesh,
}

MeshGrid :: struct {
    global_dims:    [3]i32,
    mesh_counts:    [3]i32,
    meshes:         [dynamic]Mesh,
    viscosity:      data.ftype,
    diffusion_rate: data.ftype,
}

mesh_index :: proc(counts: [3]i32, mx, my, mz: i32) -> i32 {
    return mz * counts.x * counts.y + my * counts.x + mx
}

mesh_at :: proc(grid: ^MeshGrid, mx, my, mz: i32) -> ^Mesh {
    return &grid.meshes[mesh_index(grid.mesh_counts, mx, my, mz)]
}

// Distribute `total` cells across `count` meshes. First `total % count` meshes
// get one extra cell. Returns (start, size) for mesh index `mi`.
mesh_range :: proc(total, count, mi: i32) -> (start, size: i32) {
    base := total / count
    remainder := total %% count
    if mi < remainder {
        size = base + 1
        start = mi * (base + 1)
    } else {
        size = base
        start = remainder * (base + 1) + (mi - remainder) * base
    }
    return
}

init_mesh_grid :: proc(grid: ^MeshGrid, global_dims, mesh_counts: [3]i32, viscosity, diffusion_rate: data.ftype) {
    grid.global_dims = global_dims
    grid.mesh_counts = mesh_counts
    grid.viscosity = viscosity
    grid.diffusion_rate = diffusion_rate

    total_meshes := mesh_counts.x * mesh_counts.y * mesh_counts.z
    grid.meshes = make([dynamic]Mesh, total_meshes)

    dx := [3]data.ftype{
        1.0 / data.ftype(global_dims.x),
        1.0 / data.ftype(global_dims.y),
        1.0 / data.ftype(global_dims.z),
    }

    for mz in 0..<mesh_counts.z {
        z_start, z_size := mesh_range(global_dims.z, mesh_counts.z, mz)
        for my in 0..<mesh_counts.y {
            y_start, y_size := mesh_range(global_dims.y, mesh_counts.y, my)
            for mx in 0..<mesh_counts.x {
                x_start, x_size := mesh_range(global_dims.x, mesh_counts.x, mx)

                local_dims := [3]i32{x_size, y_size, z_size}
                m := mesh_at(grid, mx, my, mz)
                m.local_dims = local_dims
                m.global_origin = {x_start + 1, y_start + 1, z_start + 1}
                m.dx = dx

                m.field_scalar = data.make_field_info(local_dims, {0, 0, 0})
                m.field_vel_x  = data.make_field_info(local_dims, {1, 0, 0})
                m.field_vel_y  = data.make_field_info(local_dims, {0, 1, 0})
                m.field_vel_z  = data.make_field_info(local_dims, {0, 0, 1})

                ncells := data.compute_field_count(m.field_scalar)
                nvx    := data.compute_field_count(m.field_vel_x)
                nvy    := data.compute_field_count(m.field_vel_y)
                nvz    := data.compute_field_count(m.field_vel_z)

                m.velocity_x      = make([dynamic]data.ftype, nvx)
                m.velocity_x_prev = make([dynamic]data.ftype, nvx)
                m.velocity_y      = make([dynamic]data.ftype, nvy)
                m.velocity_y_prev = make([dynamic]data.ftype, nvy)
                m.velocity_z      = make([dynamic]data.ftype, nvz)
                m.velocity_z_prev = make([dynamic]data.ftype, nvz)
                m.density         = make([dynamic]data.ftype, ncells)
                m.density_prev    = make([dynamic]data.ftype, ncells)
                m.pressure        = make([dynamic]data.ftype, ncells)
                m.divergence      = make([dynamic]data.ftype, ncells)

                m.gmg_levels_scalar = data.init_gmg_levels(local_dims, {0, 0, 0})
                m.gmg_levels_vel_x  = data.init_gmg_levels(local_dims, {1, 0, 0})
                m.gmg_levels_vel_y  = data.init_gmg_levels(local_dims, {0, 1, 0})
                m.gmg_levels_vel_z  = data.init_gmg_levels(local_dims, {0, 0, 1})

                // Fix dx: init_gmg_levels uses 1/local_dims, but physical cell size is 1/global_dims.
                // Level 0 dx = mesh.dx, each coarser level doubles.
                fix_gmg_dx(m.gmg_levels_scalar[:], dx)
                fix_gmg_dx(m.gmg_levels_vel_x[:], dx)
                fix_gmg_dx(m.gmg_levels_vel_y[:], dx)
                fix_gmg_dx(m.gmg_levels_vel_z[:], dx)

                // Wire neighbors
                if mx > 0 {
                    m.neighbors[.X_NEG] = mesh_at(grid, mx - 1, my, mz)
                }
                if mx < mesh_counts.x - 1 {
                    m.neighbors[.X_POS] = mesh_at(grid, mx + 1, my, mz)
                }
                if my > 0 {
                    m.neighbors[.Y_NEG] = mesh_at(grid, mx, my - 1, mz)
                }
                if my < mesh_counts.y - 1 {
                    m.neighbors[.Y_POS] = mesh_at(grid, mx, my + 1, mz)
                }
                if mz > 0 {
                    m.neighbors[.Z_NEG] = mesh_at(grid, mx, my, mz - 1)
                }
                if mz < mesh_counts.z - 1 {
                    m.neighbors[.Z_POS] = mesh_at(grid, mx, my, mz + 1)
                }
            }
        }
    }
}

fix_gmg_dx :: proc(levels: []data.GMGLevel, base_dx: [3]data.ftype) {
    level_dx := base_dx
    for l in 0..<len(levels) {
        levels[l].dx = level_dx
        level_dx.x *= 2
        level_dx.y *= 2
        if levels[0].info.cell_dims.z > 1 {
            level_dx.z *= 2
        }
    }
}

fini_mesh_grid :: proc(grid: ^MeshGrid) {
    for &m in grid.meshes {
        delete(m.velocity_x)
        delete(m.velocity_x_prev)
        delete(m.velocity_y)
        delete(m.velocity_y_prev)
        delete(m.velocity_z)
        delete(m.velocity_z_prev)
        delete(m.density)
        delete(m.density_prev)
        delete(m.pressure)
        delete(m.divergence)
        data.fini_gmg_levels(&m.gmg_levels_scalar)
        data.fini_gmg_levels(&m.gmg_levels_vel_x)
        data.fini_gmg_levels(&m.gmg_levels_vel_y)
        data.fini_gmg_levels(&m.gmg_levels_vel_z)
    }
    delete(grid.meshes)
}
