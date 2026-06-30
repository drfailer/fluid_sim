//
// source: https://graphics.cs.cmu.edu/nsp/course/15-464/Fall09/papers/StamFluidforGames.pdf
//
// This code assumes that the halo width is 1
//

package main

import "core:fmt"
import "base:runtime"
import rl "vendor:raylib"

import "data"
import "stam"

GRID_W :: 32
GRID_H :: 32
UI_CELL_WIDTH :: 20
UI_DENSITY_ADD_VALUE :: 10
UI_VELOCITY_ADD_VALUE :: 10
UI_VELOCITY_SCALE_FACTOR :: 1000
UI_GRID_STEP :: 1

idx :: data.idx

simulation_step :: stam.simulation_step

draw_grid :: proc(window_width, window_height: i32, step: i32) {
    rl.DrawLine(0, 0, window_width, 0, rl.Color{255, 255, 255, 255})
    rl.DrawLine(0, 0, 0, window_height, rl.Color{255, 255, 255, 255})
    rl.DrawLine(window_width, 0, window_width, window_height, rl.Color{255, 255, 255, 255})
    rl.DrawLine(0, window_height, window_width, window_height, rl.Color{255, 255, 255, 255})
    for x := i32(0); x < window_width; x += UI_CELL_WIDTH * step {
        rl.DrawLine(x, 0, x, window_height, rl.Color{255, 255, 255, 255})
    }
    for y := i32(0); y < window_height; y += UI_CELL_WIDTH * step {
        rl.DrawLine(0, y, window_width, y, rl.Color{255, 255, 255, 255})
    }
}

draw_density :: proc(simulation_data: ^data.SimulationData) {
    dims := simulation_data.dims
    for y in 1..=dims.y {
        for x in 1..=dims.x {
            sx := (x - 1) * UI_CELL_WIDTH
            sy := (y - 1) * UI_CELL_WIDTH
            color := rl.Color{255, 255, 255, u8(clamp(255 * simulation_data.density[idx(dims, x, y, 1)], 0, 255))}
            rl.DrawRectangle(sx, sy, UI_CELL_WIDTH, UI_CELL_WIDTH, color)
        }
    }
}

draw_velocity :: proc(simulation_data: ^data.SimulationData) {
    dims := simulation_data.dims
    vel_x := simulation_data.velocity_x
    vel_y := simulation_data.velocity_y

    for y in 1..=dims.y {
        for x in 1..=dims.x {
            xyz := idx(dims, x, y, 1)
            if vel_x[xyz] == 0 || vel_y[xyz] == 0 do continue
            x0 := (x - 1) * UI_CELL_WIDTH + UI_CELL_WIDTH / 2
            y0 := (y - 1) * UI_CELL_WIDTH + UI_CELL_WIDTH / 2
            x1 := i32(data.ftype(x0) + UI_VELOCITY_SCALE_FACTOR * vel_x[xyz])
            y1 := i32(data.ftype(y0) + UI_VELOCITY_SCALE_FACTOR * vel_y[xyz])
            rl.DrawLine(x0, y0, x1, y1, rl.Color{255, 0, 0, 255})
        }
    }
}

reset :: proc(simulation_data: ^data.SimulationData) {
    data.zero_array(simulation_data.velocity_x[:])
    data.zero_array(simulation_data.velocity_y[:])
    data.zero_array(simulation_data.velocity_z[:])
    data.zero_array(simulation_data.density[:])
    data.zero_array(simulation_data.velocity_x_prev[:])
    data.zero_array(simulation_data.velocity_y_prev[:])
    data.zero_array(simulation_data.velocity_z_prev[:])
    data.zero_array(simulation_data.density_prev[:])
}

run :: proc(simulation_data: ^data.SimulationData) {
    dims := simulation_data.dims
    ensure(dims.z == 1, "the UI only supports 2D simulation")

    rl.InitWindow(UI_CELL_WIDTH * dims.x, UI_CELL_WIDTH * dims.y, "fluid_sim")
    rl.SetTargetFPS(30)

    for !rl.WindowShouldClose() {
        dt := data.ftype(rl.GetFrameTime())
        mx := rl.GetMouseX() / UI_CELL_WIDTH + 1
        my := rl.GetMouseY() / UI_CELL_WIDTH + 1

        if rl.IsKeyPressed(.R) {
            reset(simulation_data)
        }

        // update
        if rl.IsMouseButtonDown(.LEFT) {
            for y in max(1, my - 2)..=min(dims.y, my + 2) {
                for x in max(1, mx - 2)..=min(dims.x, mx + 2) {
                    simulation_data.density_prev[idx(dims, x, y, 1)] += UI_DENSITY_ADD_VALUE
                }
            }
        }

        if rl.IsMouseButtonDown(.RIGHT) {
            delta := rl.GetMouseDelta()
            vel_x, vel_y: data.ftype
            if delta.x > 0 {
                vel_x = UI_VELOCITY_ADD_VALUE
            } else if delta.x < 0 {
                vel_x = -UI_VELOCITY_ADD_VALUE
            }
            if delta.y > 0 {
                vel_y = UI_VELOCITY_ADD_VALUE
            } else if delta.y < 0 {
                vel_y = -UI_VELOCITY_ADD_VALUE
            }
            simulation_data.velocity_x_prev[idx(dims, mx, my, 1)] += vel_x
            simulation_data.velocity_y_prev[idx(dims, mx, my, 1)] += vel_y
        }

        simulation_step(simulation_data, dt)

        // draw
        rl.BeginDrawing()
        rl.ClearBackground(rl.Color{0, 0, 0, 255})
        draw_grid(dims.x * UI_CELL_WIDTH, dims.y * UI_CELL_WIDTH, UI_GRID_STEP)
        draw_density(simulation_data)
        draw_velocity(simulation_data)
        rl.DrawFPS(0, 0)
        rl.EndDrawing()
    }

    rl.CloseWindow()
}

main :: proc() {
    dims := [3]i32{GRID_W, GRID_H, 1}
    simulation_data: data.SimulationData
    data.init(&simulation_data, dims, viscosity = 0, diffusion_rate = 0.0001)
    defer data.fini(&simulation_data)
    run(&simulation_data)
}
