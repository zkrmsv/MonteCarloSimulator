"""
Monte Carlo Pi Estimation
Vectorized Pi estimation using numpy.
"""

from __future__ import annotations

import json
import logging
import os
from typing import TypedDict

import numpy as np
import numpy.typing as npt

from .base import Simulator
from .logging_config import get_logger

TRUE_PI: float = 3.141592653589793


class PiStats(TypedDict):
    estimate: float
    points_in_circle: int
    points_outside: int
    total_points: int
    ratio: float
    error: float
    error_percent: float


def _compute_pi_chunk(args: tuple[int]) -> npt.NDArray[np.int64]:
    """Worker function for multiprocessing Pi estimation."""
    (size,) = args
    x: npt.NDArray[np.float64] = np.random.random(size)
    y: npt.NDArray[np.float64] = np.random.random(size)
    inside: npt.NDArray[np.bool_] = (x**2 + y**2) <= 1.0
    return inside.astype(np.int64)


class PiSimulator(Simulator):
    """Vectorized Monte Carlo Pi estimation."""

    def __init__(self, iterations: int) -> None:
        super().__init__(iterations)
        self.x_coords: npt.NDArray[np.float64] = np.array([])
        self.y_coords: npt.NDArray[np.float64] = np.array([])
        self.in_circle: npt.NDArray[np.bool_] = np.array([])
        self.inside_x: npt.NDArray[np.float64] = np.array([])
        self.inside_y: npt.NDArray[np.float64] = np.array([])
        self.outside_x: npt.NDArray[np.float64] = np.array([])
        self.outside_y: npt.NDArray[np.float64] = np.array([])

    def run(self, verbose: bool = True) -> float:
        """Run vectorized simulation."""
        log = get_logger()
        if verbose:
            log.info("Starting Pi estimation with %d points", self.iterations)

        self.x_coords = np.random.random(self.iterations)
        self.y_coords = np.random.random(self.iterations)
        self.in_circle = (self.x_coords**2 + self.y_coords**2) <= 1.0

        self.inside_x = self.x_coords[self.in_circle]
        self.inside_y = self.y_coords[self.in_circle]
        self.outside_x = self.x_coords[~self.in_circle]
        self.outside_y = self.y_coords[~self.in_circle]

        self.results = self.in_circle.astype(int)

        points_in_circle: int = int(np.sum(self.in_circle))
        estimate: float = 4.0 * points_in_circle / self.iterations

        if verbose:
            log.info("Pi estimation complete: %.6f", estimate)

        return float(estimate)

    def run_parallel(self, workers: int = 4) -> float:
        """Run with multiprocessing for true parallelism."""
        from multiprocessing import Pool

        log: logging.Logger = get_logger()
        log.info("Starting parallel Pi estimation with %d workers", workers)

        chunk_size: int = self.iterations // workers
        chunks: list[tuple[int]] = [(chunk_size,) for _ in range(workers)]

        with Pool(workers) as pool:
            results_list: list[npt.NDArray[np.int64]] = pool.map(_compute_pi_chunk, chunks)

        self.results = np.concatenate(results_list)
        self.in_circle = self.results.astype(np.bool_)

        self.inside_x = self.x_coords[self.in_circle] if self.x_coords.size > 0 else np.array([])
        self.inside_y = self.y_coords[self.in_circle] if self.y_coords.size > 0 else np.array([])
        self.outside_x = self.x_coords[~self.in_circle] if self.x_coords.size > 0 else np.array([])
        self.outside_y = self.y_coords[~self.in_circle] if self.y_coords.size > 0 else np.array([])

        points_in_circle = int(np.sum(self.results))
        return 4.0 * points_in_circle / self.iterations

    def get_stats(self) -> PiStats | dict[str, str]:
        """Get statistics."""
        if self.results.size == 0:
            return {"error": "No results"}

        points: int = int(np.sum(self.results))
        total: int = self.results.size
        estimate: float = 4.0 * points / total

        return PiStats(
            estimate=estimate,
            points_in_circle=points,
            points_outside=total - points,
            total_points=total,
            ratio=points / total,
            error=abs(TRUE_PI - estimate),
            error_percent=abs(TRUE_PI - estimate) / TRUE_PI * 100
        )

    def get_confidence_interval(self) -> str:
        """Get 95% CI as string."""
        lower: float
        upper: float
        lower, upper = self.confidence_interval()
        return f"[{lower:.6f}, {upper:.6f}]"

    def save_cumulative(self, filepath: str = "output/data/pi_data.json") -> None:
        """Save results for cumulative analysis."""
        os.makedirs("output/data", exist_ok=True)

        data: dict[str, list[float] | int] = {
            "inside_x": self.inside_x.tolist(),
            "inside_y": self.inside_y.tolist(),
            "outside_x": self.outside_x.tolist(),
            "outside_y": self.outside_y.tolist(),
            "total_runs": 1
        }
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                existing: dict = json.load(f)
            data["inside_x"] = existing.get("inside_x", []) + self.inside_x.tolist()
            data["inside_y"] = existing.get("inside_y", []) + self.inside_y.tolist()
            data["outside_x"] = existing.get("outside_x", []) + self.outside_x.tolist()
            data["outside_y"] = existing.get("outside_y", []) + self.outside_y.tolist()
            data["total_runs"] = existing.get("total_runs", 0) + 1

        with open(filepath, 'w') as f:
            json.dump(data, f)

    def load_cumulative(self, filepath: str = "output/data/pi_data.json") -> bool:
        """Load cumulative data."""
        if not os.path.exists(filepath):
            return False

        with open(filepath, 'r') as f:
            data: dict = json.load(f)
        self.inside_x = np.array(data.get("inside_x", []))
        self.inside_y = np.array(data.get("inside_y", []))
        self.outside_x = np.array(data.get("outside_x", []))
        self.outside_y = np.array(data.get("outside_y", []))
        self.x_coords = np.concatenate([self.inside_x, self.outside_x])
        self.y_coords = np.concatenate([self.inside_y, self.outside_y])
        self.in_circle = np.concatenate([
            np.ones(len(self.inside_x), dtype=np.bool_),
            np.zeros(len(self.outside_x), dtype=np.bool_)
        ])
        self.results = np.concatenate([
            np.ones(len(self.inside_x), dtype=np.int64),
            np.zeros(len(self.outside_x), dtype=np.int64)
        ])
        self.points_in_circle = len(self.inside_x)
        return True

    def to_csv(self, filepath: str = "output/pi_results.csv") -> None:
        """Export points to CSV."""
        import csv

        os.makedirs("output", exist_ok=True)

        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["x", "y", "in_circle"])
            for i in range(len(self.results)):
                in_c: str = "Yes" if self.results[i] == 1 else "No"
                writer.writerow([self.x_coords[i], self.y_coords[i], in_c])