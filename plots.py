"""Функции построения графиков.

Часть 3 — Кучер Андрей.
"""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from geometry import Trajectory
from integrators import VelocityField

plt.rcParams["font.family"] = "DejaVu Sans"


def _close_loop(coords: np.ndarray) -> np.ndarray:
    """Замкнуть ломаную границы тела."""
    return np.vstack([coords, coords[0]])


def plot_trajectories(trajectories: list[Trajectory], path: str) -> None:
    """График траекторий материальных точек границы тела."""
    fig, ax = plt.subplots(figsize=(8, 7))
    for traj in trajectories:
        pos = traj.positions
        ax.plot(pos[:, 0], pos[:, 1], lw=0.7, color="steelblue")
        ax.plot(pos[0, 0], pos[0, 1], "o", ms=2.5, color="darkred")
        ax.plot(pos[-1, 0], pos[-1, 1], "s", ms=2.5, color="darkgreen")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title("Траектории материальных точек границы тела")
    ax.grid(alpha=0.3)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_body_shapes(initial: np.ndarray, deformed: np.ndarray,
                     path: str) -> None:
    """Начальная и деформированная (t = 1) формы тела."""
    init = _close_loop(initial)
    deform = _close_loop(deformed)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(init[:, 0], init[:, 1], "-", color="darkred",
            label="t = 0 (начальная форма)")
    ax.plot(deform[:, 0], deform[:, 1], "-", color="darkgreen",
            label="t = 1 (деформированная форма)")
    ax.fill(init[:, 0], init[:, 1], color="darkred", alpha=0.08)
    ax.fill(deform[:, 0], deform[:, 1], color="darkgreen", alpha=0.08)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title("Изменение формы тела")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_field_and_streamlines(field: VelocityField, moments: list[float],
                               xlim: tuple[float, float],
                               ylim: tuple[float, float],
                               trajectories: list[Trajectory],
                               initial: np.ndarray, deformed: np.ndarray,
                               path_prefix: str) -> None:
    """Парные графики поля скоростей и линий тока для моментов времени.

    Для сопоставления с траекториями используются общие пределы осей.
    """
    n = 25
    xs = np.linspace(*xlim, n)
    ys = np.linspace(*ylim, n)
    X, Y = np.meshgrid(xs, ys)

    for t in moments:
        U = np.empty_like(X)
        V = np.empty_like(Y)
        for i in range(n):
            for j in range(n):
                U[i, j], V[i, j] = field.at(t, X[i, j], Y[i, j])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Поле скоростей (quiver)
        ax1.quiver(X, Y, U, V, np.hypot(U, V), cmap="viridis",
                   scale_units="xy", angles="xy")
        ax1.set_title(f"Поле скоростей при t = {t}")
        ax1.set_xlabel("$x_1$")
        ax1.set_ylabel("$x_2$")

        # Линии тока (streamlines) + формы тела и траектории
        ax2.streamplot(X, Y, U, V, density=1.2, color=np.hypot(U, V),
                       cmap="viridis", linewidth=0.8)
        for traj in trajectories[::4]:
            pos = traj.positions
            ax2.plot(pos[:, 0], pos[:, 1], lw=0.6, color="white",
                     alpha=0.9)
        for coords, color in ((initial, "darkred"), (deformed, "darkgreen")):
            loop = _close_loop(coords)
            ax2.plot(loop[:, 0], loop[:, 1], lw=1.5, color=color)
        ax2.set_title(f"Линии тока при t = {t}")
        ax2.set_xlabel("$x_1$")

        for ax in (ax1, ax2):
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_aspect("equal")
            ax.grid(alpha=0.2)

        fig.tight_layout()
        fig.savefig(f"{path_prefix}_t{str(t).replace('.', '')}.png", dpi=150)
        plt.close(fig)


def plot_trajectory_vs_streamline(field: VelocityField, traj: Trajectory,
                                  t_stream: float, xlim, ylim,
                                  path: str) -> None:
    """Сравнение траектории точки с линией тока через неё (t = t_stream).

    Линия тока — интегральная кривая «замороженного» в момент t_stream
    поля скоростей, проходящая через положение точки в этот момент.
    """
    idx = int(round(t_stream / (traj.t[-1] - traj.t[0]) * (len(traj) - 1)))
    p0 = traj.position_at(idx)

    # Численно проводим линию тока через точку p0 методом Эйлера
    # для «замороженного» поля (d x / d s = v(t_stream, x))
    def stream_line(sign: float) -> np.ndarray:
        ds = 0.005 * sign
        pts = [np.array(p0)]
        for _ in range(4000):
            v = np.array(field.at(t_stream, *pts[-1]))
            nxt = pts[-1] + ds * v
            if not (xlim[0] - 1 < nxt[0] < xlim[1] + 1
                    and ylim[0] - 1 < nxt[1] < ylim[1] + 1):
                break
            pts.append(nxt)
        return np.array(pts)

    back, fwd = stream_line(-1), stream_line(1)
    line = np.vstack([back[::-1], fwd[1:]])

    fig, ax = plt.subplots(figsize=(8, 7))
    pos = traj.positions
    ax.plot(pos[:, 0], pos[:, 1], lw=2.2, color="darkred",
            label="Траектория материальной точки")
    ax.plot(line[:, 0], line[:, 1], "--", lw=1.8, color="navy",
            label=f"Линия тока через точку (t = {t_stream})")
    ax.plot(*pos[0], "o", color="darkred", ms=7, label="Начало (t = 0)")
    ax.plot(*p0, "*", color="gold", ms=14, mec="black",
            label=f"Положение точки при t = {t_stream}")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title("Сравнение траектории точки с линией тока")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_aspect("equal")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
