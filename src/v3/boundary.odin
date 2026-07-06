package v3

import "../data"

BoundaryCallbackProc :: #type proc(mesh: ^Mesh, c: []data.ftype)

BoundaryConditions :: struct {
    vel_x: BoundaryCallbackProc,
    vel_y: BoundaryCallbackProc,
    vel_z: BoundaryCallbackProc,
}

active_bc: ^BoundaryConditions

// ---------------------------------------------------------------------------
// Scalar domain BCs (Neumann: ghost = interior) + edges + corners
// ---------------------------------------------------------------------------

set_bnd_scalar :: proc(m: ^Mesh, c: []data.ftype) {
    dims := m.local_dims

    // x walls
    if m.neighbors[.X_NEG] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                c[idx(dims, 0, y, z)] = c[idx(dims, 1, y, z)]
            }
        }
    }
    if m.neighbors[.X_POS] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                c[idx(dims, dims.x + 1, y, z)] = c[idx(dims, dims.x, y, z)]
            }
        }
    }

    // y walls
    if m.neighbors[.Y_NEG] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x {
                c[idx(dims, x, 0, z)] = c[idx(dims, x, 1, z)]
            }
        }
    }
    if m.neighbors[.Y_POS] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x {
                c[idx(dims, x, dims.y + 1, z)] = c[idx(dims, x, dims.y, z)]
            }
        }
    }

    // z walls
    if m.neighbors[.Z_NEG] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                c[idx(dims, x, y, 0)] = c[idx(dims, x, y, 1)]
            }
        }
    }
    if m.neighbors[.Z_POS] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                c[idx(dims, x, y, dims.z + 1)] = c[idx(dims, x, y, dims.z)]
            }
        }
    }

    // Edges — always applied (face ghosts already valid from exchange or domain BC)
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

    // Corners
    c[idx(dims, 0,          0,          0         )] = (c[idx(dims, 1,      0,          0         )] + c[idx(dims, 0,          1,      0         )] + c[idx(dims, 0,          0,          1     )]) / 3
    c[idx(dims, dims.x + 1, 0,          0         )] = (c[idx(dims, dims.x, 0,          0         )] + c[idx(dims, dims.x + 1, 1,      0         )] + c[idx(dims, dims.x + 1, 0,          1     )]) / 3
    c[idx(dims, 0,          dims.y + 1, 0         )] = (c[idx(dims, 1,      dims.y + 1, 0         )] + c[idx(dims, 0,          dims.y, 0         )] + c[idx(dims, 0,          dims.y + 1, 1     )]) / 3
    c[idx(dims, dims.x + 1, dims.y + 1, 0         )] = (c[idx(dims, dims.x, dims.y + 1, 0         )] + c[idx(dims, dims.x + 1, dims.y, 0         )] + c[idx(dims, dims.x + 1, dims.y + 1, 1     )]) / 3
    c[idx(dims, 0,          0,          dims.z + 1)] = (c[idx(dims, 1,      0,          dims.z + 1)] + c[idx(dims, 0,          1,      dims.z + 1)] + c[idx(dims, 0,          0,          dims.z)]) / 3
    c[idx(dims, dims.x + 1, 0,          dims.z + 1)] = (c[idx(dims, dims.x, 0,          dims.z + 1)] + c[idx(dims, dims.x + 1, 1,      dims.z + 1)] + c[idx(dims, dims.x + 1, 0,          dims.z)]) / 3
    c[idx(dims, 0,          dims.y + 1, dims.z + 1)] = (c[idx(dims, 1,      dims.y + 1, dims.z + 1)] + c[idx(dims, 0,          dims.y, dims.z + 1)] + c[idx(dims, 0,          dims.y + 1, dims.z)]) / 3
    c[idx(dims, dims.x + 1, dims.y + 1, dims.z + 1)] = (c[idx(dims, dims.x, dims.y + 1, dims.z + 1)] + c[idx(dims, dims.x + 1, dims.y, dims.z + 1)] + c[idx(dims, dims.x + 1, dims.y + 1, dims.z)]) / 3
}

// ---------------------------------------------------------------------------
// Velocity domain BCs — face ghosts only (matching v2 behavior)
// ---------------------------------------------------------------------------

set_bnd_vel_x :: proc(m: ^Mesh, c: []data.ftype) {
    dims := m.local_dims

    // x walls: no-penetration (negate)
    if m.neighbors[.X_NEG] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                c[idx_vx(dims, 0, y, z)] = -c[idx_vx(dims, 1, y, z)]
            }
        }
    }
    if m.neighbors[.X_POS] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                c[idx_vx(dims, dims.x + 2, y, z)] = -c[idx_vx(dims, dims.x + 1, y, z)]
            }
        }
    }

    // y walls: free-slip (copy)
    if m.neighbors[.Y_NEG] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x + 1 {
                c[idx_vx(dims, x, 0, z)] = c[idx_vx(dims, x, 1, z)]
            }
        }
    }
    if m.neighbors[.Y_POS] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x + 1 {
                c[idx_vx(dims, x, dims.y + 1, z)] = c[idx_vx(dims, x, dims.y, z)]
            }
        }
    }

    // z walls: free-slip (copy)
    if m.neighbors[.Z_NEG] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x + 1 {
                c[idx_vx(dims, x, y, 0)] = c[idx_vx(dims, x, y, 1)]
            }
        }
    }
    if m.neighbors[.Z_POS] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x + 1 {
                c[idx_vx(dims, x, y, dims.z + 1)] = c[idx_vx(dims, x, y, dims.z)]
            }
        }
    }

    if active_bc != nil && active_bc.vel_x != nil {
        active_bc.vel_x(m, c)
    }
}

set_bnd_vel_y :: proc(m: ^Mesh, c: []data.ftype) {
    dims := m.local_dims

    // y walls: no-penetration (negate)
    if m.neighbors[.Y_NEG] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x {
                c[idx_vy(dims, x, 0, z)] = -c[idx_vy(dims, x, 1, z)]
            }
        }
    }
    if m.neighbors[.Y_POS] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x {
                c[idx_vy(dims, x, dims.y + 2, z)] = -c[idx_vy(dims, x, dims.y + 1, z)]
            }
        }
    }

    // x walls: free-slip (copy)
    if m.neighbors[.X_NEG] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y + 1 {
                c[idx_vy(dims, 0, y, z)] = c[idx_vy(dims, 1, y, z)]
            }
        }
    }
    if m.neighbors[.X_POS] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y + 1 {
                c[idx_vy(dims, dims.x + 1, y, z)] = c[idx_vy(dims, dims.x, y, z)]
            }
        }
    }

    // z walls: free-slip (copy)
    if m.neighbors[.Z_NEG] == nil {
        for y in 1..=dims.y + 1 {
            for x in 1..=dims.x {
                c[idx_vy(dims, x, y, 0)] = c[idx_vy(dims, x, y, 1)]
            }
        }
    }
    if m.neighbors[.Z_POS] == nil {
        for y in 1..=dims.y + 1 {
            for x in 1..=dims.x {
                c[idx_vy(dims, x, y, dims.z + 1)] = c[idx_vy(dims, x, y, dims.z)]
            }
        }
    }

    if active_bc != nil && active_bc.vel_y != nil {
        active_bc.vel_y(m, c)
    }
}

set_bnd_vel_z :: proc(m: ^Mesh, c: []data.ftype) {
    dims := m.local_dims

    // z walls: no-penetration (negate)
    if m.neighbors[.Z_NEG] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                c[idx_vz(dims, x, y, 0)] = -c[idx_vz(dims, x, y, 1)]
            }
        }
    }
    if m.neighbors[.Z_POS] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                c[idx_vz(dims, x, y, dims.z + 2)] = -c[idx_vz(dims, x, y, dims.z + 1)]
            }
        }
    }

    // x walls: free-slip (copy)
    if m.neighbors[.X_NEG] == nil {
        for z in 1..=dims.z + 1 {
            for y in 1..=dims.y {
                c[idx_vz(dims, 0, y, z)] = c[idx_vz(dims, 1, y, z)]
            }
        }
    }
    if m.neighbors[.X_POS] == nil {
        for z in 1..=dims.z + 1 {
            for y in 1..=dims.y {
                c[idx_vz(dims, dims.x + 1, y, z)] = c[idx_vz(dims, dims.x, y, z)]
            }
        }
    }

    // y walls: free-slip (copy)
    if m.neighbors[.Y_NEG] == nil {
        for z in 1..=dims.z + 1 {
            for x in 1..=dims.x {
                c[idx_vz(dims, x, 0, z)] = c[idx_vz(dims, x, 1, z)]
            }
        }
    }
    if m.neighbors[.Y_POS] == nil {
        for z in 1..=dims.z + 1 {
            for x in 1..=dims.x {
                c[idx_vz(dims, x, dims.y + 1, z)] = c[idx_vz(dims, x, dims.y, z)]
            }
        }
    }

    if active_bc != nil && active_bc.vel_z != nil {
        active_bc.vel_z(m, c)
    }
}

// ---------------------------------------------------------------------------
// Apply all BCs for a specific field across all meshes
// ---------------------------------------------------------------------------

SetBndMeshProc :: #type proc(m: ^Mesh, c: []data.ftype)

apply_bcs :: proc(grid: ^MeshGrid, accessor: FieldAccessor, set_bnd_fn: SetBndMeshProc) {
    for &m in grid.meshes {
        field, _ := accessor(&m)
        set_bnd_fn(&m, field)
    }
}

// ---------------------------------------------------------------------------
// Local BC procs for GMG coarse levels (dims-based, no Mesh pointer)
// ---------------------------------------------------------------------------

SetBndLocalProc :: #type proc(dims: [3]i32, c: []data.ftype)

// Set before running a mesh's V-cycle so local BCs can check neighbors.
gmg_active_mesh: ^Mesh

// Scalar local BCs. At level 0 (dims == local_dims), skip inter-mesh faces
// to preserve exchanged ghost data. At coarse levels, apply Neumann everywhere.
set_bnd_scalar_local :: proc(dims: [3]i32, c: []data.ftype) {
    m := gmg_active_mesh
    is_level_0 := dims == m.local_dims

    // x walls
    if !is_level_0 || m.neighbors[.X_NEG] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                c[idx(dims, 0, y, z)] = c[idx(dims, 1, y, z)]
            }
        }
    }
    if !is_level_0 || m.neighbors[.X_POS] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                c[idx(dims, dims.x + 1, y, z)] = c[idx(dims, dims.x, y, z)]
            }
        }
    }
    // y walls
    if !is_level_0 || m.neighbors[.Y_NEG] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x {
                c[idx(dims, x, 0, z)] = c[idx(dims, x, 1, z)]
            }
        }
    }
    if !is_level_0 || m.neighbors[.Y_POS] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x {
                c[idx(dims, x, dims.y + 1, z)] = c[idx(dims, x, dims.y, z)]
            }
        }
    }
    // z walls
    if !is_level_0 || m.neighbors[.Z_NEG] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                c[idx(dims, x, y, 0)] = c[idx(dims, x, y, 1)]
            }
        }
    }
    if !is_level_0 || m.neighbors[.Z_POS] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                c[idx(dims, x, y, dims.z + 1)] = c[idx(dims, x, y, dims.z)]
            }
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

// Velocity local BCs for GMG. At level 0, skip inter-mesh faces to preserve
// exchanged ghost data. At coarse levels, apply Neumann on inter-mesh faces.
set_bnd_vel_x_local :: proc(dims: [3]i32, c: []data.ftype) {
    m := gmg_active_mesh
    is_level_0 := dims == m.local_dims

    // x walls: no-penetration on domain, skip at level 0 for inter-mesh
    if m.neighbors[.X_NEG] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                c[idx_vx(dims, 0, y, z)] = -c[idx_vx(dims, 1, y, z)]
            }
        }
    } else if !is_level_0 {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                c[idx_vx(dims, 0, y, z)] = c[idx_vx(dims, 1, y, z)]
            }
        }
    }
    if m.neighbors[.X_POS] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                c[idx_vx(dims, dims.x + 2, y, z)] = -c[idx_vx(dims, dims.x + 1, y, z)]
            }
        }
    } else if !is_level_0 {
        for z in 1..=dims.z {
            for y in 1..=dims.y {
                c[idx_vx(dims, dims.x + 2, y, z)] = c[idx_vx(dims, dims.x + 1, y, z)]
            }
        }
    }
    // y walls
    if !is_level_0 || m.neighbors[.Y_NEG] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x + 1 {
                c[idx_vx(dims, x, 0, z)] = c[idx_vx(dims, x, 1, z)]
            }
        }
    }
    if !is_level_0 || m.neighbors[.Y_POS] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x + 1 {
                c[idx_vx(dims, x, dims.y + 1, z)] = c[idx_vx(dims, x, dims.y, z)]
            }
        }
    }
    // z walls
    if !is_level_0 || m.neighbors[.Z_NEG] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x + 1 {
                c[idx_vx(dims, x, y, 0)] = c[idx_vx(dims, x, y, 1)]
            }
        }
    }
    if !is_level_0 || m.neighbors[.Z_POS] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x + 1 {
                c[idx_vx(dims, x, y, dims.z + 1)] = c[idx_vx(dims, x, y, dims.z)]
            }
        }
    }

    if is_level_0 && active_bc != nil && active_bc.vel_x != nil {
        active_bc.vel_x(m, c)
    }
}

set_bnd_vel_y_local :: proc(dims: [3]i32, c: []data.ftype) {
    m := gmg_active_mesh
    is_level_0 := dims == m.local_dims

    // y walls: no-penetration on domain, skip at level 0 for inter-mesh
    if m.neighbors[.Y_NEG] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x {
                c[idx_vy(dims, x, 0, z)] = -c[idx_vy(dims, x, 1, z)]
            }
        }
    } else if !is_level_0 {
        for z in 1..=dims.z {
            for x in 1..=dims.x {
                c[idx_vy(dims, x, 0, z)] = c[idx_vy(dims, x, 1, z)]
            }
        }
    }
    if m.neighbors[.Y_POS] == nil {
        for z in 1..=dims.z {
            for x in 1..=dims.x {
                c[idx_vy(dims, x, dims.y + 2, z)] = -c[idx_vy(dims, x, dims.y + 1, z)]
            }
        }
    } else if !is_level_0 {
        for z in 1..=dims.z {
            for x in 1..=dims.x {
                c[idx_vy(dims, x, dims.y + 2, z)] = c[idx_vy(dims, x, dims.y + 1, z)]
            }
        }
    }
    // x walls
    if !is_level_0 || m.neighbors[.X_NEG] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y + 1 {
                c[idx_vy(dims, 0, y, z)] = c[idx_vy(dims, 1, y, z)]
            }
        }
    }
    if !is_level_0 || m.neighbors[.X_POS] == nil {
        for z in 1..=dims.z {
            for y in 1..=dims.y + 1 {
                c[idx_vy(dims, dims.x + 1, y, z)] = c[idx_vy(dims, dims.x, y, z)]
            }
        }
    }
    // z walls
    if !is_level_0 || m.neighbors[.Z_NEG] == nil {
        for y in 1..=dims.y + 1 {
            for x in 1..=dims.x {
                c[idx_vy(dims, x, y, 0)] = c[idx_vy(dims, x, y, 1)]
            }
        }
    }
    if !is_level_0 || m.neighbors[.Z_POS] == nil {
        for y in 1..=dims.y + 1 {
            for x in 1..=dims.x {
                c[idx_vy(dims, x, y, dims.z + 1)] = c[idx_vy(dims, x, y, dims.z)]
            }
        }
    }

    if is_level_0 && active_bc != nil && active_bc.vel_y != nil {
        active_bc.vel_y(m, c)
    }
}

set_bnd_vel_z_local :: proc(dims: [3]i32, c: []data.ftype) {
    m := gmg_active_mesh
    is_level_0 := dims == m.local_dims

    // z walls: no-penetration on domain, skip at level 0 for inter-mesh
    if m.neighbors[.Z_NEG] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                c[idx_vz(dims, x, y, 0)] = -c[idx_vz(dims, x, y, 1)]
            }
        }
    } else if !is_level_0 {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                c[idx_vz(dims, x, y, 0)] = c[idx_vz(dims, x, y, 1)]
            }
        }
    }
    if m.neighbors[.Z_POS] == nil {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                c[idx_vz(dims, x, y, dims.z + 2)] = -c[idx_vz(dims, x, y, dims.z + 1)]
            }
        }
    } else if !is_level_0 {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                c[idx_vz(dims, x, y, dims.z + 2)] = c[idx_vz(dims, x, y, dims.z + 1)]
            }
        }
    }
    // x walls
    if !is_level_0 || m.neighbors[.X_NEG] == nil {
        for z in 1..=dims.z + 1 {
            for y in 1..=dims.y {
                c[idx_vz(dims, 0, y, z)] = c[idx_vz(dims, 1, y, z)]
            }
        }
    }
    if !is_level_0 || m.neighbors[.X_POS] == nil {
        for z in 1..=dims.z + 1 {
            for y in 1..=dims.y {
                c[idx_vz(dims, dims.x + 1, y, z)] = c[idx_vz(dims, dims.x, y, z)]
            }
        }
    }
    // y walls
    if !is_level_0 || m.neighbors[.Y_NEG] == nil {
        for z in 1..=dims.z + 1 {
            for x in 1..=dims.x {
                c[idx_vz(dims, x, 0, z)] = c[idx_vz(dims, x, 1, z)]
            }
        }
    }
    if !is_level_0 || m.neighbors[.Y_POS] == nil {
        for z in 1..=dims.z + 1 {
            for x in 1..=dims.x {
                c[idx_vz(dims, x, dims.y + 1, z)] = c[idx_vz(dims, x, dims.y, z)]
            }
        }
    }

    if is_level_0 && active_bc != nil && active_bc.vel_z != nil {
        active_bc.vel_z(m, c)
    }
}
