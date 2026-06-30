#!/usr/bin/env python3
"""
Visualize VTK simulation output files using pyvista.

Supports:
  - Single .vti (ImageData) or .vtm (MultiBlock) files
  - Directories containing numbered timestep files (e.g., step_0000.vti, step_0001.vti)
  - Scalar fields: density, pressure, divergence
  - Vector fields: velocity (shown as glyphs/arrows)

Usage:
  python visualize.py <path>                         # single file or directory
  python visualize.py <path> --field density         # specific scalar field
  python visualize.py <path> --field velocity        # velocity arrows
  python visualize.py <path> --timestep 10           # specific timestep from directory
  python visualize.py <path> --animate               # animate all timesteps
  python visualize.py <path> --opacity-map           # volume rendering for scalars
"""

import argparse
import sys
from pathlib import Path
from glob import glob

import pyvista as pv
import numpy as np


def find_vtk_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    patterns = ["*.vti", "*.vtm", "*.vts", "*.vtu"]
    files = []
    for pat in patterns:
        files.extend(sorted(path.glob(pat)))
    if not files:
        sys.exit(f"No VTK files found in {path}")
    return sorted(files)


def load_mesh(filepath: Path) -> pv.DataSet:
    reader = pv.get_reader(str(filepath))
    return reader.read()


def list_fields(mesh):
    """Print available fields on mesh (handles MultiBlock)."""
    if isinstance(mesh, pv.MultiBlock):
        for i, block in enumerate(mesh):
            if block is None:
                continue
            print(f"Block {i} ({block.__class__.__name__}):")
            print(f"  Cell data:  {list(block.cell_data.keys())}")
            print(f"  Point data: {list(block.point_data.keys())}")
    else:
        print(f"Cell data:  {list(mesh.cell_data.keys())}")
        print(f"Point data: {list(mesh.point_data.keys())}")


def get_field_location(mesh, field_name: str):
    """Return (array, location) where location is 'cell' or 'point'."""
    target = mesh
    if isinstance(mesh, pv.MultiBlock):
        for block in mesh:
            if block is not None:
                target = block
                break
    if field_name in target.cell_data:
        return "cell"
    elif field_name in target.point_data:
        return "point"
    return None


def plot_scalar(mesh, field_name: str, opacity_map: bool = False):
    plotter = pv.Plotter()
    target = mesh
    if isinstance(mesh, pv.MultiBlock):
        for block in mesh:
            if block is not None:
                target = block
                break

    if opacity_map:
        plotter.add_volume(target, scalars=field_name, cmap="inferno", opacity="sigmoid")
    else:
        loc = get_field_location(mesh, field_name)
        if loc == "cell":
            target = target.cell_data_to_point_data()
        thresh = target.threshold(value=1e-6, scalars=field_name)
        if thresh.n_points > 0:
            plotter.add_mesh(thresh, scalars=field_name, cmap="inferno", opacity=0.6)
        else:
            plotter.add_mesh(target.outline(), color="white")
            plotter.add_text("No data above threshold", position="upper_left")

    plotter.add_mesh(target.outline(), color="white")
    plotter.add_scalar_bar(field_name)
    plotter.show()


def plot_velocity(mesh, field_name: str = "velocity"):
    plotter = pv.Plotter()
    target = mesh
    if isinstance(mesh, pv.MultiBlock):
        for block in mesh:
            if block is not None:
                target = block
                break

    loc = get_field_location(mesh, field_name)
    if loc == "cell":
        target = target.cell_data_to_point_data()

    vel = target[field_name]
    mag = np.linalg.norm(vel, axis=1)
    target["velocity_magnitude"] = mag

    mask = mag > 1e-6
    if mask.any():
        points = target.points[mask]
        vectors = vel[mask]
        arrows = pv.PolyData(points)
        arrows["vectors"] = vectors
        arrows["magnitude"] = mag[mask]
        glyphs = arrows.glyph(orient="vectors", scale="magnitude", factor=0.5)
        plotter.add_mesh(glyphs, scalars="magnitude", cmap="coolwarm")
        plotter.add_scalar_bar("velocity magnitude")

    plotter.add_mesh(target.outline(), color="white")
    plotter.show()


def animate_scalar(files: list[Path], field_name: str, opacity_map: bool = False):
    plotter = pv.Plotter(off_screen=False)
    first = load_mesh(files[0])
    target = first
    if isinstance(first, pv.MultiBlock):
        for block in first:
            if block is not None:
                target = block
                break

    plotter.add_mesh(target.outline(), color="white")
    plotter.add_text("Timestep: 0", name="timestep_label", position="upper_right")

    if opacity_map:
        plotter.add_volume(target, scalars=field_name, cmap="inferno", opacity="sigmoid", name="field")
    else:
        loc = get_field_location(first, field_name)
        if loc == "cell":
            target = target.cell_data_to_point_data()
        plotter.add_mesh(target, scalars=field_name, cmap="inferno", opacity=0.6, name="field")

    plotter.add_scalar_bar(field_name)
    plotter.show(interactive_update=True, auto_close=False)

    for i, f in enumerate(files[1:], 1):
        mesh = load_mesh(f)
        target = mesh
        if isinstance(mesh, pv.MultiBlock):
            for block in mesh:
                if block is not None:
                    target = block
                    break
        loc = get_field_location(mesh, field_name)
        if loc == "cell":
            target = target.cell_data_to_point_data()

        plotter.update_scalars(target[field_name], mesh=plotter.mesh, render=False)
        plotter.actors["timestep_label"].SetText(3, f"Timestep: {i}")
        plotter.render()

    plotter.show()


def main():
    parser = argparse.ArgumentParser(description="Visualize VTK fluid simulation output")
    parser.add_argument("path", type=Path, help="VTK file or directory of timestep files")
    parser.add_argument("--field", type=str, default=None, help="Field name to visualize")
    parser.add_argument("--timestep", type=int, default=None, help="Specific timestep index")
    parser.add_argument("--animate", action="store_true", help="Animate through all timesteps")
    parser.add_argument("--opacity-map", action="store_true", help="Use volume rendering")
    parser.add_argument("--list-fields", action="store_true", help="List available fields and exit")
    args = parser.parse_args()

    files = find_vtk_files(args.path)

    if args.timestep is not None:
        if args.timestep >= len(files):
            sys.exit(f"Timestep {args.timestep} out of range (have {len(files)} files)")
        files = [files[args.timestep]]

    mesh = load_mesh(files[0])

    if args.list_fields:
        list_fields(mesh)
        return

    if args.field is None:
        list_fields(mesh)
        print("\nUse --field <name> to visualize a specific field.")
        return

    field_name = args.field
    loc = get_field_location(mesh, field_name)
    if loc is None:
        print(f"Field '{field_name}' not found.")
        list_fields(mesh)
        sys.exit(1)

    is_vector = False
    target = mesh
    if isinstance(mesh, pv.MultiBlock):
        for block in mesh:
            if block is not None:
                target = block
                break
    arr = target.cell_data.get(field_name) if loc == "cell" else target.point_data.get(field_name)
    if arr is not None and arr.ndim == 2 and arr.shape[1] == 3:
        is_vector = True

    if args.animate and len(files) > 1:
        if is_vector:
            print("Animation not supported for vector fields yet. Showing first timestep.")
            plot_velocity(mesh, field_name)
        else:
            animate_scalar(files, field_name, args.opacity_map)
    elif is_vector:
        plot_velocity(mesh, field_name)
    else:
        plot_scalar(mesh, field_name, args.opacity_map)


if __name__ == "__main__":
    main()
