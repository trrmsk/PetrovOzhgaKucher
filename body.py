"""Твёрдое (деформируемое) тело на плоскости.

Часть 1 — Петров Никита.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .point import MaterialPoint


class Body(ABC):
    """Абстрактное плоское тело.

    Тело задаётся набором материальных точек своей границы.
    Наследники реализуют построение конкретной формы.
    """

    def __init__(self, center: tuple[float, float]) -> None:
        self.center = (float(center[0]), float(center[1]))
        self._boundary = self._build_boundary()

    @abstractmethod
    def _build_boundary(self) -> list[MaterialPoint]:
        """Построить набор материальных точек границы тела."""
        raise NotImplementedError

    @property
    def boundary(self) -> list[MaterialPoint]:
        return self._boundary

    def boundary_array(self) -> np.ndarray:
        """Координаты точек границы, массив формы (N, 2)."""
        return np.array([p.coords for p in self._boundary])


class Square(Body):
    """Квадрат со сторонами, параллельными осям координат.

    Вариант 9: сторона a = 2, центр C0 = (-3, -4).
    Тело целиком лежит в третьей четверти и не касается осей.
    """

    def __init__(self, center: tuple[float, float], side: float,
                 points_per_side: int = 21) -> None:
        self.side = float(side)
        self.points_per_side = int(points_per_side)
        super().__init__(center)
        self._check_not_touching_axes()

    def _check_not_touching_axes(self) -> None:
        half = self.side / 2
        cx, cy = self.center
        if cx - half <= 0 <= cx + half or cy - half <= 0 <= cy + half:
            raise ValueError(
                "Квадрат пересекает или касается осей координат — "
                "это запрещено условием задачи.")

    def _build_boundary(self) -> list[MaterialPoint]:
        half = self.side / 2
        cx, cy = self.center
        n = self.points_per_side
        points: list[MaterialPoint] = []

        # Нижняя сторона: слева направо
        for x in np.linspace(cx - half, cx + half, n, endpoint=False):
            points.append(MaterialPoint(x, cy - half))
        # Правая сторона: снизу вверх
        for y in np.linspace(cy - half, cy + half, n, endpoint=False):
            points.append(MaterialPoint(cx + half, y))
        # Верхняя сторона: справа налево
        for x in np.linspace(cx + half, cx - half, n, endpoint=False):
            points.append(MaterialPoint(x, cy + half))
        # Левая сторона: сверху вниз
        for y in np.linspace(cy + half, cy - half, n, endpoint=False):
            points.append(MaterialPoint(cx - half, y))

        return points

    def __repr__(self) -> str:
        return f"Square(center={self.center}, side={self.side})"
