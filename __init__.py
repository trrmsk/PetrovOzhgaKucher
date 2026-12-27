"""Пакет visualization: построение графиков.

Часть 3 — Кучер Андрей.
Траектории, деформация тела, поля скоростей и линии тока.
"""

from .plots import (plot_trajectories, plot_body_shapes,
                    plot_field_and_streamlines,
                    plot_trajectory_vs_streamline)

__all__ = ["plot_trajectories", "plot_body_shapes",
           "plot_field_and_streamlines", "plot_trajectory_vs_streamline"]
