package v2

import "core:fmt"
import "core:os"
import "core:encoding/base64"
import "core:mem"

import "../data"

write_vtk :: proc(simulation_data: ^data.SimulationData, filepath: string) -> bool {
    dims := simulation_data.dims
    nx, ny, nz := int(dims.x), int(dims.y), int(dims.z)
    ncells := nx * ny * nz

    fd, err := os.open(filepath, {.Read, .Write, .Create, .Trunc})
    if err != nil {
        fmt.eprintf("vtk: failed to open %s\n", filepath)
        return false
    }
    defer os.close(fd)

    ws :: proc(fd: ^os.File, s: string) {
        os.write(fd, transmute([]u8)s)
    }

    ws(fd, "<?xml version=\"1.0\"?>\n")
    ws(fd, "<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt32\">\n")
    fmt.fprintf(fd, "  <ImageData WholeExtent=\"0 %d 0 %d 0 %d\" Origin=\"0 0 0\" Spacing=\"1 1 1\">\n", nx, ny, nz)
    fmt.fprintf(fd, "    <Piece Extent=\"0 %d 0 %d 0 %d\">\n", nx, ny, nz)
    ws(fd, "      <CellData>\n")

    write_scalar_field(fd, "density", simulation_data.density[:], dims, ncells)
    write_scalar_field(fd, "pressure", simulation_data.pressure[:], dims, ncells)
    write_scalar_field(fd, "divergence", simulation_data.divergence[:], dims, ncells)
    write_velocity_field(fd, simulation_data, dims, ncells)

    ws(fd, "      </CellData>\n")
    ws(fd, "    </Piece>\n")
    ws(fd, "  </ImageData>\n")
    ws(fd, "</VTKFile>\n")
    return true
}

@(private = "file")
write_scalar_field :: proc(fd: ^os.File, name: string, field: []data.ftype, dims: [3]i32, ncells: int) {
    buf := make([]f32, ncells, context.temp_allocator)
    i := 0
    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                buf[i] = f32(field[idx(dims, x, y, z)])
                i += 1
            }
        }
    }
    fmt.fprintf(fd, "        <DataArray type=\"Float32\" Name=\"%s\" format=\"binary\">\n", name)
    fmt.fprint(fd, "          ")
    write_base64_blob(fd, buf)
    fmt.fprint(fd, "\n")
    fmt.fprint(fd, "        </DataArray>\n")
}

@(private = "file")
write_velocity_field :: proc(fd: ^os.File, sd: ^data.SimulationData, dims: [3]i32, ncells: int) {
    buf := make([]f32, ncells * 3, context.temp_allocator)
    i := 0
    idx_vx :: data.idx_vel_x
    idx_vy :: data.idx_vel_y
    idx_vz :: data.idx_vel_z
    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                // interpolate staggered velocities to cell centers
                buf[i]     = f32(0.5 * (sd.velocity_x[idx_vx(dims, x, y, z)] + sd.velocity_x[idx_vx(dims, x + 1, y, z)]))
                buf[i + 1] = f32(0.5 * (sd.velocity_y[idx_vy(dims, x, y, z)] + sd.velocity_y[idx_vy(dims, x, y + 1, z)]))
                buf[i + 2] = f32(0.5 * (sd.velocity_z[idx_vz(dims, x, y, z)] + sd.velocity_z[idx_vz(dims, x, y, z + 1)]))
                i += 3
            }
        }
    }
    fmt.fprint(fd, "        <DataArray type=\"Float32\" Name=\"velocity\" NumberOfComponents=\"3\" format=\"binary\">\n")
    fmt.fprint(fd, "          ")
    write_base64_blob(fd, buf)
    fmt.fprint(fd, "\n")
    fmt.fprint(fd, "        </DataArray>\n")
}

@(private = "file")
write_base64_blob :: proc(fd: ^os.File, buf: []f32) {
    data_bytes := mem.slice_to_bytes(buf)
    nbytes := u32(len(data_bytes))
    header_bytes := mem.any_to_bytes(nbytes)
    payload := make([]u8, len(header_bytes) + len(data_bytes), context.temp_allocator)
    copy(payload[:len(header_bytes)], header_bytes)
    copy(payload[len(header_bytes):], data_bytes)
    encoded := base64.encode(payload, allocator = context.temp_allocator)
    os.write(fd, transmute([]u8)encoded)
}

write_vtk_step :: proc(simulation_data: ^data.SimulationData, output_dir: string, step: int) -> bool {
    os.make_directory(output_dir)
    path := fmt.tprintf("%s/step_%04d.vti", output_dir, step)
    return write_vtk(simulation_data, path)
}
