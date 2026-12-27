"""Поле скоростей плоского тела.

Часть 2 — Ожга Даниил.

Вариант 9:  v1 = -A(t) * x1,  v2 = B(t) * x2,
где A(t) = ch(t) (гиперболический косинус), B(t) = ln(1 + t).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class VelocityField(ABC):
    """Абстрактное поле скоростей на плоскости."""

    @abstractmethod
    def at(self, t: float, x1: float, x2: float) -> tuple[float, float]:
        """Скорость (v1, v2) в точке (x1, x2) в момент времени t."""
        raise NotImplementedError

    def __call__(self, t: float, state: np.ndarray) -> np.ndarray:
        """Интерфейс для метода Рунге–Кутты: f(t, y)."""
        v1, v2 = self.at(t, float(state[0]), float(state[1]))
        return np.array([v1, v2])


class Variant9Field(VelocityField):
    """Поле скоростей варианта 9.

    A(t) = ch(t) = (e^t + e^-t) / 2  — гиперболический косинус;
    B(t) = ln(1 + t)                 — натуральный логарифм.

    Уравнения движения материальной точки:
        dx1/dt = -ch(t) * x1,
        dx2/dt = ln(1 + t) * x2.

    Так как x1 < 0 (тело в третьей четверти), то dx1/dt > 0:
    точки движутся вправо и вверх, тело растягивается.
    """

    @staticmethod
    def A(t: float) -> float:
        """Коэффициент A(t) = ch(t)."""
        return float(np.cosh(t))

    @staticmethod
    def B(t: float) -> float:
        """Коэффициент B(t) = ln(1 + t)."""
        return float(np.log1p(t))

    def at(self, t: float, x1: float, x2: float) -> tuple[float, float]:
        v1 = -self.A(t) * x1
        v2 = self.B(t) * x2
        return (v1, v2)
