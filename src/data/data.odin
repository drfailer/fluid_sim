package data

ftype :: distinct f32

GMGLevel :: struct {
    dims: [3]i32,
    u:    [dynamic]ftype,
    f:    [dynamic]ftype,
    r:    [dynamic]ftype,
}

SimulationData :: struct {
    dims: [3]i32,
    cell_size: [3]ftype,

    viscosity: ftype, // we only have one fluid
    diffusion_rate: ftype,

    velocity_x: [dynamic]ftype,
    velocity_x_prev: [dynamic]ftype,

    velocity_y: [dynamic]ftype,
    velocity_y_prev: [dynamic]ftype,

    velocity_z: [dynamic]ftype,
    velocity_z_prev: [dynamic]ftype,

    density: [dynamic]ftype,
    density_prev: [dynamic]ftype,

    pressure: [dynamic]ftype,
    divergence: [dynamic]ftype,

    gmg_levels: [dynamic]GMGLevel,
}

init_colocated :: proc(simulation_data: ^SimulationData, dims: [3]i32, viscosity, diffusion_rate: ftype) {
    simulation_data.dims = dims
    ncells := compute_cell_count(dims)

    simulation_data.viscosity = viscosity
    simulation_data.diffusion_rate = diffusion_rate

    simulation_data.velocity_x = make([dynamic]ftype, ncells)
    simulation_data.velocity_x_prev = make([dynamic]ftype, ncells)

    simulation_data.velocity_y = make([dynamic]ftype, ncells)
    simulation_data.velocity_y_prev = make([dynamic]ftype, ncells)

    simulation_data.velocity_z = make([dynamic]ftype, ncells)
    simulation_data.velocity_z_prev = make([dynamic]ftype, ncells)

    simulation_data.density = make([dynamic]ftype, ncells)
    simulation_data.density_prev = make([dynamic]ftype, ncells)

    simulation_data.pressure = make([dynamic]ftype, ncells)
    simulation_data.divergence = make([dynamic]ftype, ncells)
}

init_staggered :: proc(simulation_data: ^SimulationData, dims: [3]i32, viscosity, diffusion_rate: ftype) {
    simulation_data.dims = dims
    ncells := compute_cell_count(dims)
    nvx := compute_vel_x_count(dims)
    nvy := compute_vel_y_count(dims)
    nvz := compute_vel_z_count(dims)

    simulation_data.viscosity = viscosity
    simulation_data.diffusion_rate = diffusion_rate

    simulation_data.velocity_x = make([dynamic]ftype, nvx)
    simulation_data.velocity_x_prev = make([dynamic]ftype, nvx)

    simulation_data.velocity_y = make([dynamic]ftype, nvy)
    simulation_data.velocity_y_prev = make([dynamic]ftype, nvy)

    simulation_data.velocity_z = make([dynamic]ftype, nvz)
    simulation_data.velocity_z_prev = make([dynamic]ftype, nvz)

    simulation_data.density = make([dynamic]ftype, ncells)
    simulation_data.density_prev = make([dynamic]ftype, ncells)

    simulation_data.pressure = make([dynamic]ftype, ncells)
    simulation_data.divergence = make([dynamic]ftype, ncells)

    init_gmg_levels(simulation_data)
}

fini :: proc(simulation_data: ^SimulationData) {
    delete(simulation_data.velocity_x)
    delete(simulation_data.velocity_x_prev)
    delete(simulation_data.velocity_y)
    delete(simulation_data.velocity_y_prev)
    delete(simulation_data.velocity_z)
    delete(simulation_data.velocity_z_prev)
    delete(simulation_data.density)
    delete(simulation_data.density_prev)
    delete(simulation_data.pressure)
    delete(simulation_data.divergence)
    fini_gmg_levels(simulation_data)
}

compute_gmg_level_count :: proc(dims: [3]i32) -> int {
    min_dim := min(dims.x, dims.y)
    if dims.z > 1 {
        min_dim = min(min_dim, dims.z)
    }
    levels := 1
    d := min_dim
    for d > 2 && d % 2 == 0 {
        d /= 2
        levels += 1
    }
    return levels
}

init_gmg_levels :: proc(simulation_data: ^SimulationData) {
    dims := simulation_data.dims
    num_levels := compute_gmg_level_count(dims)
    simulation_data.gmg_levels = make([dynamic]GMGLevel, num_levels)

    level_dims := dims
    for l in 0..<num_levels {
        simulation_data.gmg_levels[l].dims = level_dims
        ncells := compute_cell_count(level_dims)

        simulation_data.gmg_levels[l].r = make([dynamic]ftype, ncells)
        if l > 0 {
            simulation_data.gmg_levels[l].u = make([dynamic]ftype, ncells)
            simulation_data.gmg_levels[l].f = make([dynamic]ftype, ncells)
        }

        level_dims.x /= 2
        level_dims.y /= 2
        if dims.z > 1 {
            level_dims.z /= 2
        }
    }
}

fini_gmg_levels :: proc(simulation_data: ^SimulationData) {
    for &level in simulation_data.gmg_levels {
        delete(level.r)
        if level.u != nil { delete(level.u) }
        if level.f != nil { delete(level.f) }
    }
    delete(simulation_data.gmg_levels)
}

compute_cell_count :: proc(dims: [3]i32) -> i32 {
    return (dims.z + 2) * (dims.y + 2) * (dims.x + 2)
}

swap :: proc(a, b: ^$T) {
    tmp := a^
    a^ = b^
    b^ = tmp
}

zero_array :: proc(arr: []ftype) {
    for &elt in arr {
        elt = 0
    }
}

idx :: proc(dims: [3]i32, x, y, z: i32) -> i32 {
    ttl_dims := dims + 2
    strides := [3]i32{1, ttl_dims.x, ttl_dims.x * ttl_dims.y}
    return z * strides.z + y * strides.y + x * strides.x
}

idx_vel_x :: proc(dims: [3]i32, x, y, z: i32) -> i32 {
    ttl_dims := [3]i32{dims.x + 3, dims.y + 2, dims.z + 2}
    strides := [3]i32{1, ttl_dims.x, ttl_dims.x * ttl_dims.y}
    return z * strides.z + y * strides.y + x * strides.x
}

idx_vel_y :: proc(dims: [3]i32, x, y, z: i32) -> i32 {
    ttl_dims := [3]i32{dims.x + 2, dims.y + 3, dims.z + 2}
    strides := [3]i32{1, ttl_dims.x, ttl_dims.x * ttl_dims.y}
    return z * strides.z + y * strides.y + x * strides.x
}

idx_vel_z :: proc(dims: [3]i32, x, y, z: i32) -> i32 {
    ttl_dims := [3]i32{dims.x + 2, dims.y + 2, dims.z + 3}
    strides := [3]i32{1, ttl_dims.x, ttl_dims.x * ttl_dims.y}
    return z * strides.z + y * strides.y + x * strides.x
}

compute_vel_x_count :: proc(dims: [3]i32) -> i32 {
    return (dims.x + 3) * (dims.y + 2) * (dims.z + 2)
}

compute_vel_y_count :: proc(dims: [3]i32) -> i32 {
    return (dims.x + 2) * (dims.y + 3) * (dims.z + 2)
}

compute_vel_z_count :: proc(dims: [3]i32) -> i32 {
    return (dims.x + 2) * (dims.y + 2) * (dims.z + 3)
}
