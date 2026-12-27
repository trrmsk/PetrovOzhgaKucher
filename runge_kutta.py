"""Явный метод Рунге–Кутты по таблице Бутчера.

Часть 2 — Ожга Даниил.
"""

from __future__ import annotations

import numpy as np

from geometry import MaterialPoint, Trajectory
from .butcher import ButcherTableau
from .velocity_field import VelocityField


class RungeKuttaSolver:
    """Интегрирование уравнений движения явным методом Рунге–Кутты.

    Один шаг метода с s стадиями:

        k_i = f(t_n + c_i*h,  y_n + h * sum_{j<i} a_ij * k_j),  i = 1..s
        y_{n+1} = y_n + h * sum_{i} b_i * k_i
    """

    def __init__(self, tableau: ButcherTableau, field: VelocityField) -> None:
        self.tableau = tableau
        self.field = field

    def step(self, t: float, y: np.ndarray, h: float) -> np.ndarray:
        """Один шаг метода от (t, y) с шагом h."""
        tb = self.tableau
        s = tb.stages
        k = np.empty((s, 2))
        for i in range(s):
            y_stage = y + h * (tb.a[i, :i] @ k[:i])
            k[i] = self.field(t + tb.c[i] * h, y_stage)
        return y + h * (tb.b @ k)

    def integrate_point(self, point: MaterialPoint, t0: float, t1: float,
                        n_steps: int) -> Trajectory:
        """Траектория одной материальной точки от t0 до t1."""
        h = (t1 - t0) / n_steps
        traj = Trajectory(point)
        y = np.array(point.coords)
        t = t0
        traj.append(t, y[0], y[1])
        for _ in range(n_steps):
            y = self.step(t, y, h)
            t += h
            traj.append(t, y[0], y[1])
        return traj

    def integrate_array(self, coords: np.ndarray, t0: float, t1: float,
                        n_steps: int) -> np.ndarray:
        """Провести набор точек от t0 до t1; вернуть конечные положения.

        coords — массив формы (N, 2). Используется для деформации тела.
        """
        h = (t1 - t0) / n_steps
        y = coords.astype(float).copy()
        t = t0
        for _ in range(n_steps):
            y = np.array([self.step(t, row, h) for row in y])
            t += h
        return y
