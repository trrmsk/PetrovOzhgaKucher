"""Материальная точка плоского тела.

Часть 1 — Петров Никита.
"""

from __future__ import annotations


class MaterialPoint:
    """Материальная точка на плоскости.

    Хранит начальное (лагранжево) положение точки. Текущее положение
    в момент времени t получается интегрированием уравнений движения
    (см. пакет integrators).
    """

    def __init__(self, x1: float, x2: float) -> None:
        self.x1 = float(x1)
        self.x2 = float(x2)

    @property
    def coords(self) -> tuple[float, float]:
        """Координаты точки в виде кортежа (x1, x2)."""
        return (self.x1, self.x2)

    def __repr__(self) -> str:
        return f"MaterialPoint(x1={self.x1}, x2={self.x2})"
