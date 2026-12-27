"""Курсовая работа по теории упругости — вариант 9.

Тело: квадрат со стороной 2, центр C0 = (-3; -4).
Поле скоростей: v1 = -ch(t) * x1,  v2 = ln(1 + t) * x2.
Метод: явный Рунге–Кутта, таблица Бутчера №5 (3 стадии).

Сборка всех частей — Кучер Андрей.
"""

from __future__ import annotations

import os

import numpy as np

from geometry import Square, MaterialPoint
from integrators import Variant9Field, RungeKuttaSolver, TABLE5
from visualization import (plot_trajectories, plot_body_shapes,
                           plot_field_and_streamlines,
                           plot_trajectory_vs_streamline)

# Параметры варианта 9
SIDE = 2.0
CENTER = (-3.0, -4.0)
T0, T1 = 0.0, 1.0
N_STEPS = 200
MOMENTS = [0.2, 0.6, 1.0]
POINTS_PER_SIDE = 21

FIGURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def main() -> None:
    os.makedirs(FIGURES, exist_ok=True)

    # Часть 1: задаём тело при t = 0
    body = Square(center=CENTER, side=SIDE,
                  points_per_side=POINTS_PER_SIDE)
    initial = body.boundary_array()
    print(f"Тело: {body}, точек границы: {len(body.boundary)}")

    # Часть 2: интегрируем уравнения движения
    field = Variant9Field()
    solver = RungeKuttaSolver(TABLE5, field)
    trajectories = [solver.integrate_point(p, T0, T1, N_STEPS)
                    for p in body.boundary]
    deformed = np.array([traj.position_at(-1) for traj in trajectories])
    print(f"Интегрирование: {len(trajectories)} траекторий, "
          f"{N_STEPS} шагов от t={T0} до t={T1}")

    # Контроль точности: сравнение с точным решением.
    # dx1/dt = -ch(t)*x1  =>  x1(t) = x1(0) * exp(-sh(t))
    # dx2/dt = ln(1+t)*x2 =>  x2(t) = x2(0) * exp((1+t)ln(1+t) - t)
    test = trajectories[0]
    x0 = test.point.coords
    exact = (x0[0] * np.exp(-np.sinh(T1)),
             x0[1] * np.exp((1 + T1) * np.log1p(T1) - T1))
    numeric = test.position_at(-1)
    err = np.hypot(exact[0] - numeric[0], exact[1] - numeric[1])
    print(f"Контроль точности (точка {x0}): "
          f"численно {numeric}, точно ({exact[0]:.6f}, {exact[1]:.6f}), "
          f"ошибка {err:.2e}")

    # Часть 3: графики
    plot_trajectories(trajectories,
                      os.path.join(FIGURES, "trajectories.png"))
    plot_body_shapes(initial, deformed,
                     os.path.join(FIGURES, "body_shapes.png"))

    all_pos = np.vstack([tr.positions for tr in trajectories])
    xlim = (all_pos[:, 0].min() - 0.5, all_pos[:, 0].max() + 0.5)
    ylim = (all_pos[:, 1].min() - 0.5, all_pos[:, 1].max() + 0.5)
    plot_field_and_streamlines(field, MOMENTS, xlim, ylim,
                               trajectories, initial, deformed,
                               os.path.join(FIGURES, "field_stream"))

    # Сравнение траектории угловой точки с линией тока при t = 0.6
    corner = MaterialPoint(CENTER[0] - SIDE / 2, CENTER[1] - SIDE / 2)
    corner_traj = solver.integrate_point(corner, T0, T1, N_STEPS)
    plot_trajectory_vs_streamline(field, corner_traj, 0.6, xlim, ylim,
                                  os.path.join(
                                      FIGURES, "traj_vs_streamline.png"))

    print(f"Графики сохранены в {FIGURES}")


if __name__ == "__main__":
    main()
