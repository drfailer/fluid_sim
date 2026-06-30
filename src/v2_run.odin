package main

import "core:fmt"

import "data"
import "v2"

V2_NUM_STEPS :: 10
V2_DT :: data.ftype(0.1)
V2_OUTPUT_DIR :: "output"

v2_init :: proc(simulation_data: ^data.SimulationData) {
    dims := simulation_data.dims
    cx := dims.x / 2
    cy := dims.y / 2
    cz := dims.z / 2
    radius := dims.x / 4

    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                dx := x - cx
                dy := y - cy
                dz := z - cz
                if dx * dx + dy * dy + dz * dz <= radius * radius {
                    simulation_data.density[data.idx(dims, x, y, z)] = 1.0
                }
            }
        }
    }

    for z in 1..=dims.z {
        for x in 1..=dims.x {
            simulation_data.velocity_x[data.idx(dims, x, dims.y, z)] = 10.0
        }
    }
}

v2_run :: proc(simulation_data: ^data.SimulationData) {
    v2_init(simulation_data)
    for step in 0..<V2_NUM_STEPS {
        v2.simulation_step(simulation_data, V2_DT)
        v2.write_vtk_step(simulation_data, V2_OUTPUT_DIR, step)
        fmt.printf("step %d/%d done\n", step + 1, V2_NUM_STEPS)
    }
}
