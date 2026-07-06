package v3

import "core:fmt"
import "core:os"
import "core:encoding/base64"
import "core:mem"

import "../data"

write_vtk :: proc(grid: ^MeshGrid, filepath: string) -> bool {
    dims := grid.global_dims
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

    write_scalar_field(fd, grid, "density", access_density)
    write_scalar_field(fd, grid, "pressure", access_pressure)
    write_scalar_field(fd, grid, "divergence", access_divergence)
    write_velocity_field(fd, grid)

    ws(fd, "      </CellData>\n")
    ws(fd, "    </Piece>\n")
    ws(fd, "  </ImageData>\n")
    ws(fd, "</VTKFile>\n")
    return true
}

@(private = "file")
write_scalar_field :: proc(fd: ^os.File, grid: ^MeshGrid, name: string, accessor: FieldAccessor) {
    dims := grid.global_dims
    ncells := int(dims.x) * int(dims.y) * int(dims.z)
    buf := make([]f32, ncells, context.temp_allocator)

    for &m in grid.meshes {
        field, _ := accessor(&m)
        ld := m.local_dims
        go := m.global_origin

        for lz in 1..=ld.z {
            for ly in 1..=ld.y {
                for lx in 1..=ld.x {
                    gx := go.x + lx - 1
                    gy := go.y + ly - 1
                    gz := go.z + lz - 1
                    gi := int((gz - 1) * dims.x * dims.y + (gy - 1) * dims.x + (gx - 1))
                    buf[gi] = f32(field[idx(ld, lx, ly, lz)])
                }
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
write_velocity_field :: proc(fd: ^os.File, grid: ^MeshGrid) {
    dims := grid.global_dims
    ncells := int(dims.x) * int(dims.y) * int(dims.z)
    buf := make([]f32, ncells * 3, context.temp_allocator)

    for &m in grid.meshes {
        ld := m.local_dims
        go_ := m.global_origin

        for lz in 1..=ld.z {
            for ly in 1..=ld.y {
                for lx in 1..=ld.x {
                    gx := go_.x + lx - 1
                    gy := go_.y + ly - 1
                    gz := go_.z + lz - 1
                    gi := int((gz - 1) * dims.x * dims.y + (gy - 1) * dims.x + (gx - 1)) * 3
                    buf[gi]     = f32(0.5 * (m.velocity_x[idx_vx(ld, lx, ly, lz)] + m.velocity_x[idx_vx(ld, lx + 1, ly, lz)]))
                    buf[gi + 1] = f32(0.5 * (m.velocity_y[idx_vy(ld, lx, ly, lz)] + m.velocity_y[idx_vy(ld, lx, ly + 1, lz)]))
                    buf[gi + 2] = f32(0.5 * (m.velocity_z[idx_vz(ld, lx, ly, lz)] + m.velocity_z[idx_vz(ld, lx, ly, lz + 1)]))
                }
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

write_vtk_step :: proc(grid: ^MeshGrid, output_dir: string, step: int) -> bool {
    os.make_directory(output_dir)
    path := fmt.tprintf("%s/step_%04d.vti", output_dir, step)
    return write_vtk(grid, path)
}
