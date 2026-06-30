package main

import "core:fmt"

import "data"
import "v2"

V2_NUM_STEPS :: 10
V2_DT :: data.ftype(0.1)
V2_OUTPUT_DIR :: "output"

v2_run :: proc(simulation_data: ^data.SimulationData) {
    for step in 0..<V2_NUM_STEPS {
        v2.simulation_step(simulation_data, V2_DT)
        v2.write_vtk_step(simulation_data, V2_OUTPUT_DIR, step)
        fmt.printf("step %d/%d done\n", step + 1, V2_NUM_STEPS)
    }
}
