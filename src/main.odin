//
// source: https://graphics.cs.cmu.edu/nsp/course/15-464/Fall09/papers/StamFluidforGames.pdf
//
// This code assumes that the halo width is 1
//

package main

import "core:fmt"
import "core:os"

import "data"

main :: proc() {
    if len(os.args) >= 2 && os.args[1] == "ui2d" {
        dims := [3]i32{GRID_W, GRID_H, 1}
        simulation_data: data.SimulationData
        data.init_colocated(&simulation_data, dims, viscosity = 0, diffusion_rate = 0.0001)
        defer data.fini(&simulation_data)
        ui2d_run(&simulation_data)
    } else if len(os.args) >= 2 && os.args[1] == "v3" {
        v3_run()
    } else {
        dims := [3]i32{64, 64, 64}
        simulation_data: data.SimulationData
        data.init_staggered(&simulation_data, dims, viscosity = 0.01, diffusion_rate = 0.0001)
        defer data.fini(&simulation_data)
        v2_run(&simulation_data)
    }
}
