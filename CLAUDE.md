# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Run

```bash
make prog        # build (odin build src -out:prog -debug)
make run         # build + run
./prog ui2d      # launch 2D raylib visualization
```

Requires the Odin compiler with `vendor:raylib` available.

## Architecture

Eulerian fluid simulation based on Jos Stam's "Stable Fluids" paper. Written in Odin. Supports both 2D and 3D grids (dims.z == 1 triggers 2D mode).

### Packages

- **`src/` (package main)** — entry point and UI. `main.odin` parses args and dispatches to UI mode. `ui2d.odin` is the raylib-based 2D visualizer (left-click adds density, right-click adds velocity, R resets).
- **`src/data/` (package data)** — `SimulationData` struct, grid allocation/deallocation, indexing (`idx`), and `ftype` (distinct f32) used everywhere as the floating-point type.
- **`src/stam/` (package stam)** — original Stam solver (frozen, do not modify). Used only by the 2D UI mode.
- **`src/v2/` (package v2)** — new physics-accurate solver forked from stam. Independent package (no stam dependency). Full 3D only, no UI — outputs VTK files for visualization.
- **`script/`** — Python tooling. `visualize.py` uses pyvista to render VTK output (`.vti`/`.vtm` files).

### Key conventions

- **Halo width is always 1.** Grid arrays are `(dims + 2)^3` to include boundary cells. Interior cells indexed `1..=dims.{x,y,z}`.
- **`idx(dims, x, y, z)`** — single index into flat arrays. Used everywhere, imported as alias in each package.
- **`ftype`** — `distinct f32`. All simulation values use this type.
- **Prev arrays as input buffers** — `density_prev`/`velocity_*_prev` hold per-frame user input (sources). They get zeroed after each step.
- **Gauss-Seidel solver** — simplified version using squared-grid formula. `doc/notes.md` documents the math derivation and notes on more advanced solvers (GMG, PCG).
- **2D vs 3D** — controlled by `dims.z`. When `dims.z == 1`, z-axis contributions are zeroed out in solver and boundary code.
