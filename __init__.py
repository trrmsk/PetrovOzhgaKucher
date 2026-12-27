"""Пакет integrators: операции над объектами задачи.

Часть 2 — Ожга Даниил.
Содержит поле скоростей, таблицу Бутчера и явный метод Рунге–Кутты.
"""

from .velocity_field import VelocityField, Variant9Field
from .butcher import ButcherTableau, TABLE5
from .runge_kutta import RungeKuttaSolver

__all__ = ["VelocityField", "Variant9Field", "ButcherTableau", "TABLE5",
           "RungeKuttaSolver"]
