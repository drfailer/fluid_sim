---
title: CFD
geometry: margin=2cm
---

# Simulation type

## Lagrangian

- Simulate every particle separately.
- High preceission.

## Eulerian

- Use a grid to represent the space, and compute how fluid flows between the cells
- 2 grid types:
  - Colocated: every value at the center of the cell.
  - Staggered (MAC): the velocity is on the faces (more precise).

# Navier-Stokes equation

\begin{equation}
\frac{\delta u}{\delta t} = -(u \cdot \nabla)u - \frac{1}{\rho}\nabla p + \nu\nabla^2u + F,
\end{equation}

\begin{equation}
\nabla \cdot u = 0,
\end{equation}

- Variables:
  - $u$: velocity vector $u = (u, v, w)$.
  - $\rho$: density.
  - $p$: pressure.
  - $\nu$: viscosity.
  - $F$: external forces (like the gravity).
- Terms (we need to solve the equation on each axis for the velocity):
  - Advection ($(u \cdot \nabla)u$): momentum conservation of the velocity.
  - Pressure ($\frac{1}{\rho}\nabla p$): propagation of forces between
                               particles (evolves with the density, a high
                               density fluid will need more pressure to move).
  - Diffusion ($\nu\nabla^2u$): diffusion of the fluid with respect to its viscosity.
  - External Forces ($\frac{1}{\rho}\nabla p$): gravity, fan, ... (any external
                                      force that can be applied to the fluid)

Density equation:

\begin{equation}
\frac{\delta \rho}{\delta t} = -(u \cdot \nabla)\rho + \kappa\nabla^2p + S
\end{equation}

# Math extra

In 2D:

| Operator   | Definition                                                                     | Finite Difference Form                                                                                                          |
|------------|--------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|
| Gradient   | $$\nabla p = (\frac{\delta p}{\delta x}, \frac{\delta p}{\delta y})$$          | $$\frac{p_{i + 1, j} - p_{i - 1, j}}{2\delta x}, \frac{p_{i, j + 1} - p_{i, j - 1}}{2\delta y}$$                                |
| Divergence | $$\nabla \cdot u = \frac{\delta u}{\delta x} + \frac{\delta v}{\delta y}$$     | $$\frac{u_{i + 1, j} - u_{i - 1, j}}{2\delta x} + \frac{v_{i, j + 1} - v_{i, j - 1}}{2\delta y}$$                               |
| Lapacian   | $$\nabla^2 p = \frac{\delta^2 p}{\delta x^2} + \frac{\delta^2 p}{\delta y^2}$$ | $$\frac{p_{i + 1, j} - 2p_{i, j} + p_{i - 1, j}}{(\delta x)^2} + \frac{p_{i, j + 1} - 2p_{i, j} + p_{i, j - 1}}{(\delta y)^2}$$ |

$\delta x$, $\delta y$ (and $\delta z$) are the size of the cells (or distance
between two centers).

On a MAC grid, values are not in the center, therefore, those are computed a
bit differently:

\begin{align*}
\frac{\delta f(x, y, z)}{\delta y} = f(x, y + 1, z) - f(x, y, z)
\end{align*}


\begin{align*}
\nabla f(x, y, z) = (f(x + 1, y, z) - f(x, y, z), f(x, y + 1, z) - f(x, y, z), f(x, y, z + 1) - f(x, y, z) \\
\end{align*}

\begin{align*}
\nabla \cdot u(x, y, z) = u_x(x + 1, y, z) - u_x(x, y, z)+\\
                          u_y(x, y + 1, z) - u_y(x, y, z)+\\
                          u_z(x, y, z + 1) - u_z(x, y, z)
\end{align*}

\begin{align*}
\nabla^2f(x, y, z) = f(x + 1, y, z) + f(x - 1, y, z)+\\
                     f(x, y + 1, z) + f(x, y - 1, z)+\\
                     f(x, y, z + 1) + f(x, y, z - 1)
\end{align*}

### Laplacian matrix $\nabla^2$

- $a_{i, i}$ (diagonal): number of non solid neighbors.
- $a_{i, j} = 1$ if cell $i$ is a neighbor of cell $j$, else $0$.


# Simulation steps (MAC)

## Simulation Loop

1. Chose $\Delta t$
2. Advection: $-(u\cdot\nabla)u$.
3. Diffusion: solve the diffusion.
4. Add external forces: $u + \Delta t F$.
5. Projection: solve the pressure such as $\nabla\cdot u = 0$.

## Choosing a $\Delta t$

The choice of $\Delta t$ is constraint by the size of the ghost region
allocated to the meshes (or the grid on a single meshes):

\begin{align*}
\Delta t \leq \frac{halo\_width\Delta x}{u_{max}}
\end{align*}

Where $u_{max}$ is the maximum velocity on the whole space. Note that it is
recommended to compute this value the following way:

\begin{align*}
u_{max} = max(|u|) + \sqrt{\Delta x|F|}
\end{align*}

## Advection

On a lagrangian simulation, we could track the particle this way:

\begin{align*}
position(t + \delta t) = position(t) + u(t)\delta t
\end{align*}

Instead, we need to backtrace the quantities:

\begin{align*}
q(position, t + \delta t) = q(position - u(position, t)\delta t, t)
\end{align*}

To increase the precision of the simulation, we can use 2nd or 4th order
Runge-Kutta interpolation (RK2/RK4):

\begin{align*}
position_{mid} = position - \frac{1}{2}\delta t u(position) \\
position_{backtraced} = position - \delta t u(position_{mid})
\end{align*}

RK2 definition:

\begin{align*}
\frac{dx}{dt} = f(x, t),
k_1 = \Delta t f(x_n, t_n),
k_2 = \Delta t f(x_n + \frac{1}{2}k_1, t_n + \frac{1}{2}\Delta t),
x_{n + 1} = x_n + k_2
\end{align*}

Example code

```odin
// advection step for any component of the simulation
advect_rk2 :: proc(dims: [3]i32, q, q_prev: []ftype, vel_x, vel_y, vel_z: []ftype, dt: ftype) {
    dt_x := dt * ftype(dims.x)
    dt_y := dt * ftype(dims.y)
    dt_z := dt * ftype(dims.z)
    half_dt_x := 0.5 * dt_x
    half_dt_y := 0.5 * dt_y
    half_dt_z := 0.5 * dt_z

    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                xyz := idx(dims, x, y, z)
                // get the position at half dt (position_mid = position - dt/2 * u([position](position)))
                x_mid := cast(ftype)x - half_dt_x * vel_x[xyz]
                y_mid := cast(ftype)y - half_dt_y * vel_y[xyz]
                z_mid := cast(ftype)z - half_dt_z * vel_z[xyz]
                // get the velocity values
                vel_x_mid := trilinear_interpolate(dims, vel_x, x_mid, y_mid, z_mid)
                vel_y_mid := trilinear_interpolate(dims, vel_y, x_mid, y_mid, z_mid)
                vel_z_mid := trilinear_interpolate(dims, vel_z, x_mid, y_mid, z_mid)
                // backtraced position (position_back = position - dt * u(position_mid))
                x_back := cast(ftype)x - dt_x * vel_x_mid
                y_back := cast(ftype)y - dt_y * vel_y_mid
                z_back := cast(ftype)z - dt_z * vel_z_mid
                // get the final value (q(position, t + dt) = q(position - dtu(position, t), t))
                q[xyz] = trilinear_interpolate(dims, q_prev, x_back, y_back, z_back)
            }
        }
    }
    set_bnd(dims, q) // don't forget to fix the boundaries!
}
```

## Diffusion

Paritial differential equation for the diffusion:

\begin{align*}
\frac{\delta u}{\delta t} = \nu\nabla^2u
\end{align*}

Again, in the Lagrangian world, we can compute:

\begin{align*}
u(position, t + \delta t) = u(position, t) + \nu\delta t \nabla^2u(position, t)
\end{align*}

But in a Eulerian method, we have to backtrace the value:

\begin{align*}
(I - \nu\delta t\nabla^2)u(position, t + \delta t) = u(position, t)
\end{align*}

If we note $A = (I - \nu\delta t\nabla^2)$, $x = u(position, t + \delta t)$ and $b = u(position, t)$:
this is an equation that we need to solve to obtain the new velocity.

Let's expand the product and the left hand side:

\begin{align*}
u(position, t + \delta t) - \nu\delta t\nabla^2u(position, t + \delta t) = u(position, t)
\end{align*}

Based on the definition of $\nabla^2$, using central differences:

\newcommand{\dx}{\delta x}
\newcommand{\dy}{\delta y}
\newcommand{\dz}{\delta z}
\newcommand{\dxdydz}{\dx^2\dy^2\dz^2}
\newcommand{\delx}{u_{i + 1, j, k} + 2u_{i, j, k} + u_{i - 1, j, k}}
\newcommand{\dely}{u_{i, j + 1, k} + 2u_{i, j, k} + u_{i, j - 1, k}}
\newcommand{\delz}{u_{i, j, k + 1} + 2u_{i, j, k} + u_{i, j, k - 1}}

\begin{align*}
(I - \nu\delta t\nabla^2)u_{i, j, k} = u_{i, j, k}^{prev}\\
u_{i, j, k} - \nu\delta t\nabla^2u_{i, j, k} = u_{i, j, k}^{prev}\\
u_{i, j, k} - \nu\delta t(\frac{\delx}{\delta x^2} + \frac{\dely}{\delta y^2} + \frac{\delz}{\delta z^2}) = u_{i, j, k}^{prev} \\
\end{align*}
\begin{align*}
u_{i, j, k} - \nu\delta t(&\frac{\delta y^2\delta z^2(\delx)}{\dxdydz} + \\
                          &\frac{\delta x^2\delta z^2(\dely)}{\dxdydz} + \\
                          &\frac{\delta x^2\delta y^2(\delz)}{\dxdydz}) = u_{i, j, k}^{prev}
\end{align*}

\begin{align*}
u_{i, j, k} - \frac{\nu\delta t}{\dxdydz}(&\delta y^2\delta z^2(u_{i + 1, j, k} + u_{i - 1, j, k}) + \\
                                          &\delta x^2\delta z^2(u_{i, j + 1, k} + u_{i, j - 1, k}) + \\
                                          &\delta x^2\delta z^2(u_{i, j, k + 1} + u_{i, j, k - 1}) + \\
                                          &2(\delta y^2\delta z^2 + \delta x^2\delta z^2 + \delta x^2\delta z^2)u_{i, j, k}) = u_{i, j, k}^{prev}
\end{align*}

\begin{align*}
% simplify to u_{i, j, k}
u_{i, j, k} &- \frac{\nu\delta t(\delta y^2\delta z^2(u_{i + 1, j, k} + u_{i - 1, j, k}) + \delta x^2\delta z^2(u_{i, j + 1, k} + u_{i, j - 1, k}) + \delta x^2\delta z^2(u_{i, j, k + 1} + u_{i, j, k - 1}))}{\dxdydz} \\
            &- \frac{2\nu\delta t(\delta y^2\delta z^2 + \delta x^2\delta z^2 + \delta x^2\delta z^2)}{\dxdydz}u_{i, j, k} = u_{i, j, k}^{prev}
\end{align*}

\begin{align*}
\frac{\dxdydz - 2\nu\delta t(\delta y^2\delta z^2 + \delta x^2\delta z^2 + \delta x^2\delta z^2)}{\dxdydz}u_{i, j, k} - \\
\frac{\nu\delta t(\delta y^2\delta z^2(u_{i + 1, j, k} + u_{i - 1, j, k}) + \delta x^2\delta z^2(u_{i, j + 1, k} + u_{i, j - 1, k}) + \delta x^2\delta z^2(u_{i, j, k + 1} + u_{i, j, k - 1}))}{\dxdydz} = u_{i, j, k}^{prev}
\end{align*}

### Gauss-Seidel solver (simple case)

The Gauss-Seidel solver is based on the following principle:

We try to solve $Ax = b$, and we consider $A = L + U$, where $L$ and $U$ are
lower and upper triangular matrix.

\begin{align*}
Ax = b \\
(L + U)x = b\\
Lx + Ux = b \\
Lx = b - Ux
\end{align*}

Which can be solve iteratively:

\begin{align*}
x^{(k + 1)} &= L^{-1}(b - Ux^{(k)}) \\
x^{(k + 1)} &= \frac{1}{a_{i, i}}(b_{i} - \sum_{j = 1}^{i}a_{i, j}x^{(k + 1)}_{j} - \sum_{j = i + 1}^{n}a_{i, j}x^{(k)}_{j})
\end{align*}

This solver is easy to use in our case because it solves the equations from top
to down in place (suites well to a loop that changes the values along the way
without doing any copy). In our case, we just have to move the elements of our
equation to get the update formula:

\begin{align*}
u_{i, j, k} = \frac{(\dxdydz)u_{i, j, k}^{prev} + \nu\delta t(\delta y^2\delta z^2(u_{i + 1, j, k} + u_{i - 1, j, k}) + \delta x^2\delta z^2(u_{i, j + 1, k} + u_{i, j - 1, k}) + \delta x^2\delta z^2(u_{i, j, k + 1} + u_{i, j, k - 1}))}{\dxdydz - 2\nu\delta t(\delta y^2\delta z^2 + \delta x^2\delta z^2 + \delta x^2\delta z^2)}
\end{align*}

Gauss-Seidel solver is the simple case because it can solve the problem
**in-place**, however, other solver like **GMG** or **PCG** that converge
faster cannot do that. Those solvers require building the matrix $A$.

### Building the matrix A

The matrix $A$ doesn't need to be stored as a 3D array because it is obtained
using $\nabla^2$. Instead, there are 2 techniques:

1. Sparce matrix format like **Compressed Sparce Row (CSR)** or **Diagonal (DIA)**.
2. Matrix-free operator: function that compute $Ax$:

```odin
apply_A :: proc(dims: [3]i32, input, output: []ftype, weights: []ftype) {
    for z in 1..=dims.z {
        for y in 1..=dims.y {
            for x in 1..=dims.x {
                output[idx(dims, x, y, z)] = weights[0] * input[idx(dims, x,     y,     z    )] +
                                             weights[1] * input[idx(dimx, x + 1, y,     z    )] +
                                             weights[2] * input[idx(dimx, x - 1, y,     z    )] +
                                             weights[3] * input[idx(dimx, x,     y + 1, z    )] +
                                             weights[4] * input[idx(dimx, x,     y - 1, z    )] +
                                             weights[5] * input[idx(dimx, x,     y,     z + 1)] +
                                             weights[6] * input[idx(dimx, x,     y,     z - 1)]
            }
        }
    }
}
```

Note that the operator method doesn't work with every solvers (like GMG).

## Projection / pressure solve

To understand how to compute the pressure, we need to transform the equation a
bit. Any vector of the space can be decomposed as a sum of the basis vectors of
that plane ($v = \alpha\overrightarrow{x} + \beta\overrightarrow{y}$, in the
$(\overrightarrow{x}, \overrightarrow{y})$ plane). Similarity, we can decompose
a vector field into a sum of vector fields. The Helmholtz-Hodge decomposition
theorem, we can decompose a vector field $w$ on a space $S$ as $w = u + \nabla
p$, where $u$ has zero divergence and is parallel to $S$, which means that $u
\cdot n = 0$ on $S$, where $n$ is the normal direction on $S$.

There are multiple realization that comes from this theorem:

1. $u = w - \nabla p$ (subtracting the pressure gradient from the velocity field).
2. $\nabla\cdot w = \nabla\cdot(u + \nabla p) = \nabla\cdot u + \nabla^2p$.
   Since $\nabla\cdot u = 0$ (NS equations), we can deduce that $\nabla^2p =
   \nabla\cdot w$. This the second Poison equation on which we know $\nabla^2$,
   and we can compute the divergence $\nabla\cdot w$ based on the velocity.

### Compute the divergence: $\nabla\cdot w$ (divergence of each velocity field).

\begin{align*}
\nabla\cdot u = \frac{du}{dx} + \frac{dv}{dy} + \frac{dw}{dz}
\end{align*}

On a mac grid:

\begin{align*}
divergence_i = (\nabla\cdot u)_{i, j, k}
             \approx \frac{u_{i + \frac{1}{2}, j, k} - u_{i - \frac{1}{2}, j, k}}{\Delta h} +
                     \frac{u_{i, j + \frac{1}{2}, k} - u_{i, j - \frac{1}{2}, k}}{\Delta h} +
                     \frac{u_{i, j, k + \frac{1}{2}} - u_{i, j, k - \frac{1}{2}}}{\Delta h}
\end{align*}

Were $u$ is a velocity component, and $h$ is the size of the cell (we have to
do this for all the velocity components $(u, v, w)$).


### Solve $\nabla^2p = \nabla\cdot w$.

This equation can be rewritten like this:

\begin{align*}
\nabla^2 pressure_i = divergence_i
\end{align*}

We can solve this equation the same way we solved the diffusion equation.

### Subtract the pressure gradient from the density ($u = w - \nabla p$).

\begin{align*}
u^{n + 1}_{i + \frac{1}{2}, j, k} = u^{n}_{i + \frac{1}{2}, j, k} - \Delta t\frac{1}{\rho}\frac{p_{i + 1, j, k} - p_{i, j, k}}{\delta x} \\
v^{n + 1}_{i, j + \frac{1}{2}, k} = v^{n}_{i, j + \frac{1}{2}, k} - \Delta t\frac{1}{\rho}\frac{p_{i, j + 1, k} - p_{i, j, k}}{\delta y} \\
w^{n + 1}_{i, j, k + \frac{1}{2}} = w^{n}_{i, j, k + \frac{1}{2}} - \Delta t\frac{1}{\rho}\frac{p_{i, j, k + 1} - p_{i, j, k}}{\delta y} \\
\end{align*}

We add $\frac{1}{2}$ to the velocity components because the velocity is define
on the faces in MAC grids.

# References

- https://andreask.cs.illinois.edu/Teaching/HPCFall2012/Projects/kristofer-report.pdf
- https://developer.nvidia.com/gpugems/gpugems/part-vi-beyond-triangles/chapter-38-fast-fluid-dynamics-simulation-gpu
- https://graphics.cs.cmu.edu/nsp/course/15-464/Fall09/papers/StamFluidforGames.pdf
