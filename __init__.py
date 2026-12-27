"""Пакет geometry: классы, описывающие объекты задачи.

Часть 1 — Петров Никита.
Содержит классы материальной точки, траектории и тела (квадрата).
"""

from .point import MaterialPoint
from .trajectory import Trajectory
from .body import Body, Square

__all__ = ["MaterialPoint", "Trajectory", "Body", "Square"]
