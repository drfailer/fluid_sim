package v3

import "../data"

idx :: data.idx
idx_vx :: data.idx_vel_x
idx_vy :: data.idx_vel_y
idx_vz :: data.idx_vel_z

FieldAccessor :: #type proc(m: ^Mesh) -> (field: []data.ftype, info: data.FieldInfo)

// Exchange ghost cells for a field across all mesh pairs.
// normal_axis: -1 for scalar/non-staggered, 0/1/2 if the field is staggered
// along x/y/z respectively. The normal axis needs special handling because
// the shared face exists in both meshes.
exchange_ghosts :: proc(grid: ^MeshGrid, accessor: FieldAccessor, normal_axis: i32 = -1) {
    counts := grid.mesh_counts

    for mz in 0..<counts.z {
        for my in 0..<counts.y {
            for mx in 0..<counts.x {
                m := mesh_at(grid, mx, my, mz)

                if m.neighbors[.X_POS] != nil {
                    exchange_face_x(m, m.neighbors[.X_POS], accessor, normal_axis == 0)
                }
                if m.neighbors[.Y_POS] != nil {
                    exchange_face_y(m, m.neighbors[.Y_POS], accessor, normal_axis == 1)
                }
                if m.neighbors[.Z_POS] != nil {
                    exchange_face_z(m, m.neighbors[.Z_POS], accessor, normal_axis == 2)
                }
            }
        }
    }
}

// Exchange along x between mesh_neg (lower x) and mesh_pos (higher x).
// is_normal: true when the field is vel_x (staggered in exchange direction).
exchange_face_x :: proc(mesh_neg, mesh_pos: ^Mesh, accessor: FieldAccessor, is_normal: bool) {
    neg_field, neg_info := accessor(mesh_neg)
    pos_field, pos_info := accessor(mesh_pos)
    neg_s := neg_info.strides
    pos_s := pos_info.strides
    neg_ld := neg_info.loop_dims
    pos_ld := pos_info.loop_dims

    // For normal velocity (vel_x along x), skip the shared face:
    // neg ghost = ld.x+1, source from pos = 2 (not 1)
    // pos ghost = 0, source from neg = ld.x-1 (not ld.x)
    offset: i32 = is_normal ? 1 : 0

    x_neg_ghost := neg_ld.x + 1
    x_neg_src   := neg_ld.x - offset
    x_pos_ghost: i32 = 0
    x_pos_src:   i32 = 1 + offset

    for z in 0..=neg_ld.z + 1 {
        for y in 0..=neg_ld.y + 1 {
            neg_field[z * neg_s.z + y * neg_s.y + x_neg_ghost * neg_s.x] =
                pos_field[z * pos_s.z + y * pos_s.y + x_pos_src * pos_s.x]
        }
    }
    for z in 0..=pos_ld.z + 1 {
        for y in 0..=pos_ld.y + 1 {
            pos_field[z * pos_s.z + y * pos_s.y + x_pos_ghost * pos_s.x] =
                neg_field[z * neg_s.z + y * neg_s.y + x_neg_src * neg_s.x]
        }
    }
}

exchange_face_y :: proc(mesh_neg, mesh_pos: ^Mesh, accessor: FieldAccessor, is_normal: bool) {
    neg_field, neg_info := accessor(mesh_neg)
    pos_field, pos_info := accessor(mesh_pos)
    neg_s := neg_info.strides
    pos_s := pos_info.strides
    neg_ld := neg_info.loop_dims
    pos_ld := pos_info.loop_dims

    offset: i32 = is_normal ? 1 : 0

    y_neg_ghost := neg_ld.y + 1
    y_neg_src   := neg_ld.y - offset
    y_pos_ghost: i32 = 0
    y_pos_src:   i32 = 1 + offset

    for z in 0..=neg_ld.z + 1 {
        for x in 0..=neg_ld.x + 1 {
            neg_field[z * neg_s.z + y_neg_ghost * neg_s.y + x * neg_s.x] =
                pos_field[z * pos_s.z + y_pos_src * pos_s.y + x * pos_s.x]
        }
    }
    for z in 0..=pos_ld.z + 1 {
        for x in 0..=pos_ld.x + 1 {
            pos_field[z * pos_s.z + y_pos_ghost * pos_s.y + x * pos_s.x] =
                neg_field[z * neg_s.z + y_neg_src * neg_s.y + x * neg_s.x]
        }
    }
}

exchange_face_z :: proc(mesh_neg, mesh_pos: ^Mesh, accessor: FieldAccessor, is_normal: bool) {
    neg_field, neg_info := accessor(mesh_neg)
    pos_field, pos_info := accessor(mesh_pos)
    neg_s := neg_info.strides
    pos_s := pos_info.strides
    neg_ld := neg_info.loop_dims
    pos_ld := pos_info.loop_dims

    offset: i32 = is_normal ? 1 : 0

    z_neg_ghost := neg_ld.z + 1
    z_neg_src   := neg_ld.z - offset
    z_pos_ghost: i32 = 0
    z_pos_src:   i32 = 1 + offset

    for y in 0..=neg_ld.y + 1 {
        for x in 0..=neg_ld.x + 1 {
            neg_field[z_neg_ghost * neg_s.z + y * neg_s.y + x * neg_s.x] =
                pos_field[z_pos_src * pos_s.z + y * pos_s.y + x * pos_s.x]
        }
    }
    for y in 0..=pos_ld.y + 1 {
        for x in 0..=pos_ld.x + 1 {
            pos_field[z_pos_ghost * pos_s.z + y * pos_s.y + x * pos_s.x] =
                neg_field[z_neg_src * neg_s.z + y * neg_s.y + x * neg_s.x]
        }
    }
}

// Field accessors
access_density :: proc(m: ^Mesh) -> ([]data.ftype, data.FieldInfo) {
    return m.density[:], m.field_scalar
}

access_density_prev :: proc(m: ^Mesh) -> ([]data.ftype, data.FieldInfo) {
    return m.density_prev[:], m.field_scalar
}

access_pressure :: proc(m: ^Mesh) -> ([]data.ftype, data.FieldInfo) {
    return m.pressure[:], m.field_scalar
}

access_divergence :: proc(m: ^Mesh) -> ([]data.ftype, data.FieldInfo) {
    return m.divergence[:], m.field_scalar
}

access_velocity_x :: proc(m: ^Mesh) -> ([]data.ftype, data.FieldInfo) {
    return m.velocity_x[:], m.field_vel_x
}

access_velocity_x_prev :: proc(m: ^Mesh) -> ([]data.ftype, data.FieldInfo) {
    return m.velocity_x_prev[:], m.field_vel_x
}

access_velocity_y :: proc(m: ^Mesh) -> ([]data.ftype, data.FieldInfo) {
    return m.velocity_y[:], m.field_vel_y
}

access_velocity_y_prev :: proc(m: ^Mesh) -> ([]data.ftype, data.FieldInfo) {
    return m.velocity_y_prev[:], m.field_vel_y
}

access_velocity_z :: proc(m: ^Mesh) -> ([]data.ftype, data.FieldInfo) {
    return m.velocity_z[:], m.field_vel_z
}

access_velocity_z_prev :: proc(m: ^Mesh) -> ([]data.ftype, data.FieldInfo) {
    return m.velocity_z_prev[:], m.field_vel_z
}
