package main

import lr "olib:stg/lock_runner"
import prof "olib:stg/profiler"

import "data"
import "v2"

V2_NUM_STEPS :: 100
V2_DT :: data.ftype(0.1)
V2_OUTPUT_DIR :: "output"
V2_LID_VELOCITY :: data.ftype(2.0)
V2_INITIAL_DENSITY :: data.ftype(1.0)
V2_SEQUENTIAL :: false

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
                    simulation_data.density[data.idx(dims, x, y, z)] = V2_INITIAL_DENSITY
                }
            }
        }
    }
}

lid_bc_vel_x :: proc(dims: [3]i32, c: []data.ftype) {
    for z in 1..=dims.z {
        for x in 1..=dims.x + 1 {
            c[data.idx_vel_x(dims, x, dims.y + 1, z)] = V2_LID_VELOCITY
        }
    }
}

v2_run :: proc(simulation_data: ^data.SimulationData) {
    // profiling
    prof.init()
    defer {
        prof.print_report_to_file("prof.dot", .Dot)
        prof.fini()
    }

    // runner
    runner: lr.Runner
    lr.runner_init(&runner, v2.THREAD_COUNT)
    defer lr.runner_fini(&runner)
    simulation_data.runner = &runner

    prof.region_begin("init")
    v2_init(simulation_data)
    bc := v2.BoundaryConditions{
        vel_x = lid_bc_vel_x,
    }
    lr.runner_start(&runner)
    prof.region_end("init")
    prof.region_begin("simulation")
    when V2_SEQUENTIAL {
        v2.simulation_run_sequential(simulation_data, &bc, V2_NUM_STEPS, V2_DT)
    } else {
        v2.simulation_run_parallel(simulation_data, &bc, V2_NUM_STEPS, V2_DT)
    }
    prof.region_end("simulation")
}
