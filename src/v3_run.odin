package main

import "data"
import "v3"

V3_NUM_STEPS :: 100
V3_DT :: data.ftype(0.1)
V3_LID_VELOCITY :: data.ftype(2.0)
V3_INITIAL_DENSITY :: data.ftype(1.0)
V3_MESH_COUNTS :: [3]i32{2, 2, 1}

v3_init :: proc(grid: ^v3.MeshGrid) {
    global_dims := grid.global_dims
    cx := global_dims.x / 2
    cy := global_dims.y / 2
    cz := global_dims.z / 2
    radius := global_dims.x / 4

    for &m in grid.meshes {
        go_ := m.global_origin
        ld := m.local_dims
        for lz in 1..=ld.z {
            for ly in 1..=ld.y {
                for lx in 1..=ld.x {
                    gx := go_.x + lx - 1
                    gy := go_.y + ly - 1
                    gz := go_.z + lz - 1
                    dx := gx - cx
                    dy := gy - cy
                    dz := gz - cz
                    if dx * dx + dy * dy + dz * dz <= radius * radius {
                        m.density[data.idx(ld, lx, ly, lz)] = V3_INITIAL_DENSITY
                    }
                }
            }
        }
    }
}

v3_lid_bc_vel_x :: proc(mesh: ^v3.Mesh, c: []data.ftype) {
    if mesh.neighbors[.Y_POS] != nil { return }
    dims := mesh.local_dims
    for z in 1..=dims.z {
        for x in 1..=dims.x + 1 {
            c[data.idx_vel_x(dims, x, dims.y + 1, z)] = V3_LID_VELOCITY
        }
    }
}

v3_run :: proc() {
    dims := [3]i32{32, 32, 1}
    grid: v3.MeshGrid
    v3.init_mesh_grid(&grid, dims, V3_MESH_COUNTS, viscosity = 0.01, diffusion_rate = 0.0001)
    defer v3.fini_mesh_grid(&grid)

    v3_init(&grid)
    bc := v3.BoundaryConditions{
        vel_x = v3_lid_bc_vel_x,
    }
    v3.simulation_run_sequential(&grid, &bc, V3_NUM_STEPS, V3_DT)
}
