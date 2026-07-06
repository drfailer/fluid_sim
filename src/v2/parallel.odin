package v2

import "core:fmt"

import "olib:stg"
import prof "olib:stg/profiler"

import "../data"

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

TILE_SIZE :: [3]i32{32, 32, 1}
THREAD_COUNT :: 40

// ---------------------------------------------------------------------------
// Tile helpers
// ---------------------------------------------------------------------------

tile_counts :: proc(dims, tile_size: [3]i32) -> [3]i32 {
    return {
        (dims.x + tile_size.x - 1) / tile_size.x,
        (dims.y + tile_size.y - 1) / tile_size.y,
        (dims.z + tile_size.z - 1) / tile_size.z,
    }
}

tile_range :: proc(lo, hi, tile_index, tile_count: i32) -> (start, end: i32) {
    total := hi - lo + 1
    base := total / tile_count
    remainder := total % tile_count
    start = lo + tile_index * base + min(tile_index, remainder)
    end = start + base - 1 + (1 if tile_index < remainder else 0)
    return
}

tile_coords :: proc(tile_index: i32, tc: [3]i32) -> (tx, ty, tz: i32) {
    tx = tile_index % tc.x
    ty = (tile_index / tc.x) % tc.y
    tz = tile_index / (tc.x * tc.y)
    return
}

TileRange :: struct {
    x_start, x_end: i32,
    y_start, y_end: i32,
    z_start, z_end: i32,
}

make_tile_range :: proc(tc: [3]i32, tile_index: i32, x_hi: i32, y_hi: i32, z_hi: i32) -> TileRange {
    tx, ty, tz := tile_coords(tile_index, tc)
    r: TileRange
    r.x_start, r.x_end = tile_range(1, x_hi, tx, tc.x)
    r.y_start, r.y_end = tile_range(1, y_hi, ty, tc.y)
    r.z_start, r.z_end = tile_range(1, z_hi, tz, tc.z)
    return r
}

// ---------------------------------------------------------------------------
// Tiled loop procedures
// ---------------------------------------------------------------------------

add_source_tiled :: proc(dst, src: []data.ftype, dt: data.ftype, dims: [3]i32, idx_fn: IdxProc, r: TileRange) {
    for z in r.z_start..=r.z_end {
        for y in r.y_start..=r.y_end {
            for x in r.x_start..=r.x_end {
                i := idx_fn(dims, x, y, z)
                dst[i] += dt * src[i]
            }
        }
    }
}

zero_tiled :: proc(arr: []data.ftype, dims: [3]i32, idx_fn: IdxProc, r: TileRange) {
    for z in r.z_start..=r.z_end {
        for y in r.y_start..=r.y_end {
            for x in r.x_start..=r.x_end {
                arr[idx_fn(dims, x, y, z)] = 0
            }
        }
    }
}

advect_scalar_tiled :: proc(dims: [3]i32, component, component_prev, src_vel_x, src_vel_y, src_vel_z: []data.ftype, dt: data.ftype, r: TileRange) {
    prof.procedure()
    dt_x := dt * data.ftype(dims.x)
    dt_y := dt * data.ftype(dims.y)
    dt_z := dt * data.ftype(dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    for z in r.z_start..=r.z_end {
        for y in r.y_start..=r.y_end {
            for x in r.x_start..=r.x_end {
                xyz := idx(dims, x, y, z)
                vel_x := 0.5 * (src_vel_x[idx_vx(dims, x, y, z)] + src_vel_x[idx_vx(dims, x + 1, y, z)])
                vel_y := 0.5 * (src_vel_y[idx_vy(dims, x, y, z)] + src_vel_y[idx_vy(dims, x, y + 1, z)])
                vel_z := 0.5 * (src_vel_z[idx_vz(dims, x, y, z)] + src_vel_z[idx_vz(dims, x, y, z + 1)])

                x_mid := clamp(cast(data.ftype)x - half_dt_x * vel_x, 0.5, cast(data.ftype)dims.x + 0.5)
                y_mid := clamp(cast(data.ftype)y - half_dt_y * vel_y, 0.5, cast(data.ftype)dims.y + 0.5)
                z_mid := clamp(cast(data.ftype)z - half_dt_z * vel_z, 0.5, cast(data.ftype)dims.z + 0.5)
                vel_x_mid := sample_vel_x_at(dims, src_vel_x, x_mid, y_mid, z_mid)
                vel_y_mid := sample_vel_y_at(dims, src_vel_y, x_mid, y_mid, z_mid)
                vel_z_mid := sample_vel_z_at(dims, src_vel_z, x_mid, y_mid, z_mid)

                x_back := clamp(cast(data.ftype)x - dt_x * vel_x_mid, 0.5, cast(data.ftype)dims.x + 0.5)
                y_back := clamp(cast(data.ftype)y - dt_y * vel_y_mid, 0.5, cast(data.ftype)dims.y + 0.5)
                z_back := clamp(cast(data.ftype)z - dt_z * vel_z_mid, 0.5, cast(data.ftype)dims.z + 0.5)

                component[xyz] = trilinear_interpolate(dims, component_prev, x_back, y_back, z_back)
            }
        }
    }
}

advect_vel_x_tiled :: proc(dims: [3]i32, component, component_prev, src_vel_x, src_vel_y, src_vel_z: []data.ftype, dt: data.ftype, r: TileRange) {
    dt_x := dt * data.ftype(dims.x)
    dt_y := dt * data.ftype(dims.y)
    dt_z := dt * data.ftype(dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    for z in r.z_start..=r.z_end {
        for y in r.y_start..=r.y_end {
            for x in r.x_start..=r.x_end {
                fxyz := idx_vx(dims, x, y, z)
                fx := cast(data.ftype)x - 0.5
                fy := cast(data.ftype)y
                fz := cast(data.ftype)z

                vel_x := src_vel_x[fxyz]
                vel_y := sample_vel_y_at(dims, src_vel_y, fx, fy, fz)
                vel_z := sample_vel_z_at(dims, src_vel_z, fx, fy, fz)

                x_mid := fx - half_dt_x * vel_x
                y_mid := fy - half_dt_y * vel_y
                z_mid := fz - half_dt_z * vel_z
                x_mid = clamp(x_mid, 0.5, cast(data.ftype)dims.x + 0.5)
                y_mid = clamp(y_mid, 0.5, cast(data.ftype)dims.y + 0.5)
                z_mid = clamp(z_mid, 0.5, cast(data.ftype)dims.z + 0.5)

                vel_x_mid := sample_vel_x_at(dims, src_vel_x, x_mid, y_mid, z_mid)
                vel_y_mid := sample_vel_y_at(dims, src_vel_y, x_mid, y_mid, z_mid)
                vel_z_mid := sample_vel_z_at(dims, src_vel_z, x_mid, y_mid, z_mid)

                x_back := clamp(fx - dt_x * vel_x_mid, 0.5, cast(data.ftype)dims.x + 0.5)
                y_back := clamp(fy - dt_y * vel_y_mid, 0.5, cast(data.ftype)dims.y + 0.5)
                z_back := clamp(fz - dt_z * vel_z_mid, 0.5, cast(data.ftype)dims.z + 0.5)

                component[fxyz] = trilinear_interpolate_staggered(dims, component_prev, idx_vx, x_back + 0.5, y_back, z_back)
            }
        }
    }
}

advect_vel_y_tiled :: proc(dims: [3]i32, component, component_prev, src_vel_x, src_vel_y, src_vel_z: []data.ftype, dt: data.ftype, r: TileRange) {
    dt_x := dt * data.ftype(dims.x)
    dt_y := dt * data.ftype(dims.y)
    dt_z := dt * data.ftype(dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    for z in r.z_start..=r.z_end {
        for y in r.y_start..=r.y_end {
            for x in r.x_start..=r.x_end {
                fxyz := idx_vy(dims, x, y, z)
                fx := cast(data.ftype)x
                fy := cast(data.ftype)y - 0.5
                fz := cast(data.ftype)z

                vel_x := sample_vel_x_at(dims, src_vel_x, fx, fy, fz)
                vel_y := src_vel_y[fxyz]
                vel_z := sample_vel_z_at(dims, src_vel_z, fx, fy, fz)

                x_mid := clamp(fx - half_dt_x * vel_x, 0.5, cast(data.ftype)dims.x + 0.5)
                y_mid := clamp(fy - half_dt_y * vel_y, 0.5, cast(data.ftype)dims.y + 0.5)
                z_mid := clamp(fz - half_dt_z * vel_z, 0.5, cast(data.ftype)dims.z + 0.5)

                vel_x_mid := sample_vel_x_at(dims, src_vel_x, x_mid, y_mid, z_mid)
                vel_y_mid := sample_vel_y_at(dims, src_vel_y, x_mid, y_mid, z_mid)
                vel_z_mid := sample_vel_z_at(dims, src_vel_z, x_mid, y_mid, z_mid)

                x_back := clamp(fx - dt_x * vel_x_mid, 0.5, cast(data.ftype)dims.x + 0.5)
                y_back := clamp(fy - dt_y * vel_y_mid, 0.5, cast(data.ftype)dims.y + 0.5)
                z_back := clamp(fz - dt_z * vel_z_mid, 0.5, cast(data.ftype)dims.z + 0.5)

                component[fxyz] = trilinear_interpolate_staggered(dims, component_prev, idx_vy, x_back, y_back + 0.5, z_back)
            }
        }
    }
}

advect_vel_z_tiled :: proc(dims: [3]i32, component, component_prev, src_vel_x, src_vel_y, src_vel_z: []data.ftype, dt: data.ftype, r: TileRange) {
    dt_x := dt * data.ftype(dims.x)
    dt_y := dt * data.ftype(dims.y)
    dt_z := dt * data.ftype(dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    for z in r.z_start..=r.z_end {
        for y in r.y_start..=r.y_end {
            for x in r.x_start..=r.x_end {
                fxyz := idx_vz(dims, x, y, z)
                fx := cast(data.ftype)x
                fy := cast(data.ftype)y
                fz := cast(data.ftype)z - 0.5

                vel_x := sample_vel_x_at(dims, src_vel_x, fx, fy, fz)
                vel_y := sample_vel_y_at(dims, src_vel_y, fx, fy, fz)
                vel_z := src_vel_z[fxyz]

                x_mid := clamp(fx - half_dt_x * vel_x, 0.5, cast(data.ftype)dims.x + 0.5)
                y_mid := clamp(fy - half_dt_y * vel_y, 0.5, cast(data.ftype)dims.y + 0.5)
                z_mid := clamp(fz - half_dt_z * vel_z, 0.5, cast(data.ftype)dims.z + 0.5)

                vel_x_mid := sample_vel_x_at(dims, src_vel_x, x_mid, y_mid, z_mid)
                vel_y_mid := sample_vel_y_at(dims, src_vel_y, x_mid, y_mid, z_mid)
                vel_z_mid := sample_vel_z_at(dims, src_vel_z, x_mid, y_mid, z_mid)

                x_back := clamp(fx - dt_x * vel_x_mid, 0.5, cast(data.ftype)dims.x + 0.5)
                y_back := clamp(fy - dt_y * vel_y_mid, 0.5, cast(data.ftype)dims.y + 0.5)
                z_back := clamp(fz - dt_z * vel_z_mid, 0.5, cast(data.ftype)dims.z + 0.5)

                component[fxyz] = trilinear_interpolate_staggered(dims, component_prev, idx_vz, x_back, y_back, z_back + 0.5)
            }
        }
    }
}

project_divergence_tiled :: proc(dims: [3]i32, vel_x, vel_y, vel_z, pressure, divergence: []data.ftype, r: TileRange) {
    inv_dx := cast(data.ftype)dims.x
    inv_dy := cast(data.ftype)dims.y
    inv_dz := cast(data.ftype)dims.z

    for z in r.z_start..=r.z_end {
        for y in r.y_start..=r.y_end {
            for x in r.x_start..=r.x_end {
                xyz := idx(dims, x, y, z)
                divergence[xyz] = -((vel_x[idx_vx(dims, x + 1, y, z)] - vel_x[idx_vx(dims, x, y, z)]) * inv_dx +
                                    (vel_y[idx_vy(dims, x, y + 1, z)] - vel_y[idx_vy(dims, x, y, z)]) * inv_dy +
                                    (vel_z[idx_vz(dims, x, y, z + 1)] - vel_z[idx_vz(dims, x, y, z)]) * inv_dz)
                pressure[xyz] = 0
            }
        }
    }
}

project_gradient_tiled :: proc(dims: [3]i32, vel_x, vel_y, vel_z, pressure: []data.ftype, r: TileRange) {
    inv_dx := cast(data.ftype)dims.x
    inv_dy := cast(data.ftype)dims.y
    inv_dz := cast(data.ftype)dims.z

    for z in r.z_start..=r.z_end {
        for y in r.y_start..=r.y_end {
            for x in max(2, r.x_start)..=r.x_end {
                vel_x[idx_vx(dims, x, y, z)] -= (pressure[idx(dims, x, y, z)] - pressure[idx(dims, x - 1, y, z)]) * inv_dx
            }
        }
    }
    for z in r.z_start..=r.z_end {
        for y in max(2, r.y_start)..=r.y_end {
            for x in r.x_start..=r.x_end {
                vel_y[idx_vy(dims, x, y, z)] -= (pressure[idx(dims, x, y, z)] - pressure[idx(dims, x, y - 1, z)]) * inv_dy
            }
        }
    }
    for z in max(2, r.z_start)..=r.z_end {
        for y in r.y_start..=r.y_end {
            for x in r.x_start..=r.x_end {
                vel_z[idx_vz(dims, x, y, z)] -= (pressure[idx(dims, x, y, z)] - pressure[idx(dims, x, y, z - 1)]) * inv_dz
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared task
// ---------------------------------------------------------------------------

SimulationTaskData :: struct {
    simulation_data: ^data.SimulationData,
    bc: ^BoundaryConditions,
    tile_size: [3]i32,
    num_steps: int,
    dt: data.ftype,
}

simulation_task :: proc(ctx: stg.TaskContext, data_: stg.Data, thread_index, thread_count: int) {
    prof.procedure()
    ptr := stg.data_ptr(data_, SimulationTaskData)
    simulation_data := ptr.simulation_data
    dt := ptr.dt

    dims := simulation_data.dims
    levels := simulation_data.gmg_levels[:]
    vel_x := simulation_data.velocity_x[:]
    vel_x_prev := simulation_data.velocity_x_prev[:]
    vel_y := simulation_data.velocity_y[:]
    vel_y_prev := simulation_data.velocity_y_prev[:]
    vel_z := simulation_data.velocity_z[:]
    vel_z_prev := simulation_data.velocity_z_prev[:]
    density := simulation_data.density[:]
    density_prev := simulation_data.density_prev[:]
    visc := simulation_data.viscosity

    tc := tile_counts(dims, ptr.tile_size)
    total_tiles := tc.x * tc.y * tc.z
    first_tile, last_tile := tile_range(0, total_tiles - 1, i32(thread_index), i32(thread_count))

    for step in 0..<ptr.num_steps {

        // ===================================================================
        // Velocity step
        // ===================================================================

        prof.region_begin("velocity_step")

        if thread_index == 0 do active_bc = ptr.bc

        // add_source velocity (tiled)
        prof.region_begin("add_source")
        for ti in first_tile..=last_tile {
            vx_range := make_tile_range(tc, ti, x_hi = dims.x + 1, y_hi = dims.y, z_hi = dims.z)
            vy_range := make_tile_range(tc, ti, x_hi = dims.x, y_hi = dims.y + 1, z_hi = dims.z)
            vz_range := make_tile_range(tc, ti, x_hi = dims.x, y_hi = dims.y, z_hi = dims.z + 1)
            add_source_tiled(vel_x, vel_x_prev, dt, dims, idx_vx, vx_range)
            add_source_tiled(vel_y, vel_y_prev, dt, dims, idx_vy, vy_range)
            add_source_tiled(vel_z, vel_z_prev, dt, dims, idx_vz, vz_range)
        }
        prof.region_end("add_source")
        stg.sync(ctx)

        // diffuse velocity (sequential, one component per thread 0/1/2)
        data.swap(&vel_x, &vel_x_prev)
        data.swap(&vel_y, &vel_y_prev)
        data.swap(&vel_z, &vel_z_prev)
        if thread_index == 0 do diffuse(simulation_data.gmg_levels_vel_x[:], vel_x, vel_x_prev, visc, dt, set_bnd_vel_x)
        if thread_index == 1 do diffuse(simulation_data.gmg_levels_vel_y[:], vel_y, vel_y_prev, visc, dt, set_bnd_vel_y)
        if thread_index == 2 do diffuse(simulation_data.gmg_levels_vel_z[:], vel_z, vel_z_prev, visc, dt, set_bnd_vel_z)
        stg.sync(ctx)

        // project (first)
        project_tiled(ctx, dims, levels, vel_x, vel_y, vel_z, simulation_data.pressure[:], simulation_data.divergence[:], thread_index, first_tile, last_tile, tc)

        // advect velocity (tiled)
        data.swap(&vel_x, &vel_x_prev)
        data.swap(&vel_y, &vel_y_prev)
        data.swap(&vel_z, &vel_z_prev)
        prof.region_begin("advection")
        for ti in first_tile..=last_tile {
            vx_range := make_tile_range(tc, ti, x_hi = dims.x + 1, y_hi = dims.y, z_hi = dims.z)
            vy_range := make_tile_range(tc, ti, x_hi = dims.x, y_hi = dims.y + 1, z_hi = dims.z)
            vz_range := make_tile_range(tc, ti, x_hi = dims.x, y_hi = dims.y, z_hi = dims.z + 1)
            advect_vel_x_tiled(dims, vel_x, vel_x_prev, vel_x_prev, vel_y_prev, vel_z_prev, dt, vx_range)
            advect_vel_y_tiled(dims, vel_y, vel_y_prev, vel_x_prev, vel_y_prev, vel_z_prev, dt, vy_range)
            advect_vel_z_tiled(dims, vel_z, vel_z_prev, vel_x_prev, vel_y_prev, vel_z_prev, dt, vz_range)
        }
        prof.region_end("advection")
        stg.sync(ctx)
        if thread_index == 0 {
            set_bnd_vel_x(dims, vel_x)
            set_bnd_vel_y(dims, vel_y)
            set_bnd_vel_z(dims, vel_z)
        }
        stg.sync(ctx)

        // project (second)
        project_tiled(ctx, dims, levels, vel_x, vel_y, vel_z, simulation_data.pressure[:], simulation_data.divergence[:], thread_index, first_tile, last_tile, tc)

        prof.region_end("velocity_step")

        // ===================================================================
        // Density step
        // ===================================================================

        prof.region_begin("density_step")

        // add_source density (tiled)
        prof.region_begin("add_source")
        for ti in first_tile..=last_tile {
            scalar_range := make_tile_range(tc, ti, x_hi = dims.x, y_hi = dims.y, z_hi = dims.z)
            add_source_tiled(density, density_prev, dt, dims, idx, scalar_range)
        }
        prof.region_end("add_source")
        stg.sync(ctx)

        // diffuse density (sequential, thread 0)
        data.swap(&density, &density_prev)
        if thread_index == 0 do diffuse(simulation_data.gmg_levels[:], density, density_prev, simulation_data.diffusion_rate, dt, set_bnd_scalar)
        stg.sync(ctx)

        // advect density (tiled)
        data.swap(&density, &density_prev)
        for ti in first_tile..=last_tile {
            scalar_range := make_tile_range(tc, ti, x_hi = dims.x, y_hi = dims.y, z_hi = dims.z)
            advect_scalar_tiled(dims, density, density_prev, vel_x, vel_y, vel_z, dt, scalar_range)
        }
        stg.sync(ctx)
        if thread_index == 0 do set_bnd_scalar(dims, density)
        stg.sync(ctx)

        prof.region_end("density_step")

        // ===================================================================
        // End of step
        // ===================================================================

        if thread_index == 0 do active_bc = nil

        // zero prev arrays (tiled)
        for ti in first_tile..=last_tile {
            vx_range := make_tile_range(tc, ti, x_hi = dims.x + 1, y_hi = dims.y, z_hi = dims.z)
            vy_range := make_tile_range(tc, ti, x_hi = dims.x, y_hi = dims.y + 1, z_hi = dims.z)
            vz_range := make_tile_range(tc, ti, x_hi = dims.x, y_hi = dims.y, z_hi = dims.z + 1)
            scalar_range := make_tile_range(tc, ti, x_hi = dims.x, y_hi = dims.y, z_hi = dims.z)
            zero_tiled(vel_x_prev, dims, idx_vx, vx_range)
            zero_tiled(vel_y_prev, dims, idx_vy, vy_range)
            zero_tiled(vel_z_prev, dims, idx_vz, vz_range)
            zero_tiled(density_prev, dims, idx, scalar_range)
        }
        stg.sync(ctx)

        if thread_index == 0 {
            prof.region("write_output")
            write_vtk_step(simulation_data, "output", step)
            fmt.printf("step %d/%d done\n", step + 1, ptr.num_steps)
        }
        stg.sync(ctx)
    }
    // the runner is not shutdown in simulation_run, meaning that the main
    // thread may leave the function early (when 0 finish), invalidating the
    // data (stack allocated) while some threads are still trapped in the loop.
    // This can cause ptr.num_steps to be overriten and the program will fail
    // to terminate.
    stg.sync(ctx)

    if thread_index == 0 do stg.job_done(data_)
}

project_tiled :: proc(ctx: stg.TaskContext, dims: [3]i32, levels: []data.GMGLevel, vel_x, vel_y, vel_z, pressure, divergence: []data.ftype, thread_index: int, first_tile, last_tile: i32, tc: [3]i32) {
    prof.procedure()

    // divergence + zero pressure (tiled)
    for ti in first_tile..=last_tile {
        scalar_range := make_tile_range(tc, ti, x_hi = dims.x, y_hi = dims.y, z_hi = dims.z)
        project_divergence_tiled(dims, vel_x, vel_y, vel_z, pressure, divergence, scalar_range)
    }
    stg.sync(ctx)

    if thread_index == 0 {
        set_bnd_scalar(dims, divergence)
        set_bnd_scalar(dims, pressure)
    }
    stg.sync(ctx)

    // pressure solve (sequential, thread 0)
    if thread_index == 0 {
        solve(levels, pressure, divergence, alpha_scale = 1.0, center_weight = 0, max_iter = 20, set_bnd_fn = set_bnd_scalar)
    }
    stg.sync(ctx)

    // gradient subtraction (tiled)
    for ti in first_tile..=last_tile {
        scalar_range := make_tile_range(tc, ti, x_hi = dims.x, y_hi = dims.y, z_hi = dims.z)
        project_gradient_tiled(dims, vel_x, vel_y, vel_z, pressure, scalar_range)
    }
    stg.sync(ctx)

    if thread_index == 0 {
        set_bnd_vel_x(dims, vel_x)
        set_bnd_vel_y(dims, vel_y)
        set_bnd_vel_z(dims, vel_z)
    }
    stg.sync(ctx)
}

// ---------------------------------------------------------------------------
// Launcher
// ---------------------------------------------------------------------------

simulation_run_parallel :: proc(simulation_data: ^data.SimulationData, bc: ^BoundaryConditions, num_steps: int, dt: data.ftype) {
    runner := simulation_data.runner
    stg.add_task(runner, simulation_task, THREAD_COUNT)
    job := stg.job()
    task_data := SimulationTaskData{simulation_data, bc, TILE_SIZE, num_steps, dt}
    stg.add_job(runner, simulation_task, stg.make_data(&task_data, &job))
    stg.job_wait(&job)
}
