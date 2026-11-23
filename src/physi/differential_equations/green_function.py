"""Green's function solution of u''(x) = f(x), u(0) = u(L) = 0.

The Green's function of the operator d^2/dx^2 on [0, L] with homogeneous
Dirichlet boundary conditions is

    G(x, xi) = { x (xi - L) / L,   0 <= x <= xi
               { xi (x - L) / L,   xi <= x <= L

It vanishes at x = 0 and x = L, is continuous at x = xi, and dG/dx jumps
from (xi - L)/L to xi/L there, i.e. by exactly 1. Hence G'' = delta(x - xi)
and, for a point source f(x) = delta(x - xi), the solution is directly

    u(x) = G(x, xi).

For a general source, u(x) = integral_0^L G(x, xi) f(xi) dxi, which is what
`superpose` evaluates numerically.

Note on the sign: because the operator here is +d^2/dx^2 (no minus sign),
G is non-positive inside the domain. For the common convention
-u'' = f one simply uses -G.

Verification (see `main`):
  * G satisfies both boundary conditions,
  * the derivative jump across x = xi equals 1,
  * a second-order finite-difference solve of the same problem matches G
    to round-off,
  * the superposition integral reproduces the exact solutions for the forces
    f(x) = 0, f(x) = 3 and f(x) = x.
"""

import matplotlib.pyplot as plt
import numpy as np


def green(x: np.ndarray | float, xi: np.ndarray | float, L: float) -> np.ndarray:
    """Evaluate G(x, xi) for d^2/dx^2 on [0, L] with u(0) = u(L) = 0."""
    x = np.asarray(x, dtype=float)
    return np.asarray(np.where(x <= xi, x * (xi - L) / L, xi * (x - L) / L))


def green_derivative(
    x: np.ndarray | float, xi: np.ndarray | float, L: float
) -> np.ndarray:
    """dG/dx, taking the right-hand branch at x = xi."""
    x = np.asarray(x, dtype=float)
    return np.asarray(np.where(x < xi, (xi - L) / L, xi / L))


def superpose(
    x: np.ndarray | float,
    xi: np.ndarray | float,
    f: np.ndarray | float,
    L: float,
) -> np.ndarray:
    """u(x) = integral_0^L G(x, xi) f(xi) dxi by the trapezoidal rule."""
    x = np.asarray(x, dtype=float)
    xi = np.asarray(xi, dtype=float)
    f = np.asarray(f, dtype=float)
    kernel = green(x[:, None], xi[None, :], L)
    return np.asarray(np.trapezoid(kernel * f[None, :], xi, axis=1))


def finite_difference(
    xi: float, L: float, n: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve u'' = delta(x - xi) by second-order finite differences.

    The delta is lumped as 1/h on the grid node closest to xi, so the
    comparison with G is meaningful only for the snapped source position
    returned alongside the grid.
    """
    h = L / n
    x = np.linspace(0.0, L, n + 1)
    j = round(xi / h)
    xi_node = j * h

    f = np.zeros(n - 1)
    f[j - 1] = 1.0 / h

    A = (
        np.diag(-2.0 * np.ones(n - 1))
        + np.diag(np.ones(n - 2), 1)
        + np.diag(np.ones(n - 2), -1)
    ) / h**2

    u = np.zeros(n + 1)
    u[1:-1] = np.linalg.solve(A, f)
    return x, u, xi_node


# Force term and exact solution of u'' = f, u(0) = u(L) = 0.
FORCES = {
    "f(x) = 0": (
        lambda x: np.zeros_like(x),
        lambda x, L: np.zeros_like(x),
    ),
    "f(x) = 3": (
        lambda x: np.full_like(x, 3.0),
        lambda x, L: 1.5 * (x**2 - L * x),
    ),
    "f(x) = x": (
        lambda x: np.asarray(x, dtype=float),
        lambda x, L: (x**3 - L**2 * x) / 6.0,
    ),
}


def main() -> None:
    L = 1.0
    xi = 0.3
    eps = 1e-9

    print(f"Domain [0, {L}], point source at xi = {xi}")
    print(f"u(0) = {float(green(0.0, xi, L)):.3e}, u(L) = {float(green(L, xi, L)):.3e}")
    jump = float(green_derivative(xi + eps, xi, L) - green_derivative(xi - eps, xi, L))
    print(f"Jump [dG/dx] across x = xi: {jump:.12f}  (must be 1)")
    print(f"Peak value u(xi) = G(xi, xi) = {float(green(xi, xi, L)):.6f}")

    n = 100
    x_fd, u_fd, xi_node = finite_difference(xi, L, n)
    err_fd = np.max(np.abs(u_fd - green(x_fd, xi_node, L)))
    print(
        f"Finite differences (n = {n}, snapped xi = {xi_node:.3f}): "
        f"max |u_fd - G| = {err_fd:.2e}"
    )

    xs = np.linspace(0.0, L, 401)
    fig, (ax_g, ax_cmp) = plt.subplots(1, 2, figsize=(11, 4.2))

    plot_x = np.linspace(0.0, L, 400)
    for xi_i in (0.1, 0.25, 0.5, 0.75, 0.9):
        ax_g.plot(plot_x, green(plot_x, xi_i * L, L), label=rf"$\xi = {xi_i}L$")
    ax_g.set_xlabel("x")
    ax_g.set_ylabel(r"$G(x,\xi)$")
    ax_g.set_title(r"Green's function for $u'' = \delta(x-\xi)$")
    ax_g.grid(True, alpha=0.3)
    ax_g.legend()

    ax_cmp.plot(plot_x, green(plot_x, xi, L), label="analytic $G(x,\\xi)$")
    ax_cmp.plot(x_fd, u_fd, "o", ms=4, label=f"finite differences (n={n})")
    ax_cmp.set_xlabel("x")
    ax_cmp.set_ylabel("u(x)")
    ax_cmp.set_title(rf"$\xi = {xi}$, max error $= {err_fd:.1e}$")
    ax_cmp.grid(True, alpha=0.3)
    ax_cmp.legend()
    fig.tight_layout()

    print("\nSuperposition u(x) = integral G(x, xi) f(xi) dxi:")
    fig_f, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (label, (force, u_exact)) in zip(axes, FORCES.items()):
        u_num = superpose(xs, xs, force(xs), L)
        exact = u_exact(xs, L)
        err = float(np.max(np.abs(u_num - exact)))
        print(f"  {label:12s} max |u_green - u_exact| = {err:.2e}")

        ax.plot(xs, exact, label="exact")
        ax.plot(xs, u_num, "o", ms=3, markevery=20, label="Green integral")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x)")
        ax.set_title(rf"${label}$, max error $= {err:.1e}$")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig_f.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
