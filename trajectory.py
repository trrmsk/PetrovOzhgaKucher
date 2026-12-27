"""Траектория материальной точки.

Часть 1 — Петров Никита.
"""

from __future__ import annotations

import numpy as np

from .point import MaterialPoint


class Trajectory:
    """Траектория материальной точки.

    Результат интегрирования уравнений движения для одной точки:
    набор моментов времени и соответствующих им положений.
    """

    def __init__(self, point: MaterialPoint) -> None:
        self.point = point
        self._t: list[float] = []
        self._positions: list[tuple[float, float]] = []

    def append(self, t: float, x1: float, x2: float) -> None:
        """Добавить положение точки в момент времени t."""
        self._t.append(float(t))
        self._positions.append((float(x1), float(x2)))

    @property
    def t(self) -> np.ndarray:
        return np.asarray(self._t)

    @property
    def positions(self) -> np.ndarray:
        """Массив формы (N, 2): положения точки."""
        return np.asarray(self._positions)

    def position_at(self, index: int) -> tuple[float, float]:
        return self._positions[index]

    def __len__(self) -> int:
        return len(self._t)

    def __repr__(self) -> str:
        return f"Trajectory(point={self.point!r}, steps={len(self)})"
