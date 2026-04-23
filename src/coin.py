"""
Monte Carlo Coin Flip Simulation
Vectorized coin flip simulation.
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

HEADS: str = "H"
TAILS: str = "T"
CHI_SQUARE_CRITICAL: float = 3.84


class CoinStats(TypedDict):
    """Coin flip statistics dictionary."""
    heads: int
    tails: int
    heads_pct: float
    tails_pct: float
    is_fair: str
    chi_square: float
    max_heads_streak: int
    max_tails_streak: int


def _compute_coin_chunk(args: tuple[int]) -> npt.NDArray[np.str_]:
    """Worker function for multiprocessing coin flip."""
    (size,) = args
    flips: npt.NDArray[np.int64] = np.random.randint(0, 2, size)
    return np.where(flips == 0, HEADS, TAILS)


class CoinSimulator(Simulator):
    """Vectorized Monte Carlo coin flip simulation."""

    def __init__(self, iterations: int) -> None:
        super().__init__(iterations)
        self.heads: int = 0
        self.tails: int = 0

    def run(self) -> None:
        """Run vectorized simulation."""
        log = get_logger()
        log.info("Starting coin flip simulation with %d flips", self.iterations)

        flips: npt.NDArray[np.int64] = np.random.randint(0, 2, self.iterations)
        self.results = np.where(flips == 0, HEADS, TAILS)

        self.heads = int(np.sum(flips == 0))
        self.tails = self.iterations - self.heads

        log.info("Coin flip simulation complete: %d heads, %d tails", self.heads, self.tails)

    def run_parallel(self, workers: int = 4) -> None:
        """Run with multiprocessing for true parallelism."""
        from multiprocessing import Pool

        log = get_logger()
        log.info("Starting parallel coin flip with %d workers", workers)

        chunk_size: int = self.iterations // workers
        chunks: list[tuple[int]] = [(chunk_size,) for _ in range(workers)]

        with Pool(workers) as pool:
            flat_results: list[npt.NDArray[np.str_]] = pool.map(_compute_coin_chunk, chunks)

        self.results = np.concatenate(flat_results)
        self.heads = int(np.sum(self.results == HEADS))
        self.tails = self.iterations - self.heads

    def get_stats(self) -> CoinStats | dict[str, str]:
        """Get statistics."""
        if self.results.size == 0:
            return {"error": "No results"}

        n: int = self.results.size
        expected: float = n / 2.0

        observed: npt.NDArray[np.float64] = np.array([self.heads, self.tails])
        expected_arr: npt.NDArray[np.float64] = np.array([expected, expected])
        chi_sq: float = float(np.sum((observed - expected_arr) ** 2 / expected_arr))

        return CoinStats(
            heads=self.heads,
            tails=self.tails,
            heads_pct=self.heads / n * 100,
            tails_pct=self.tails / n * 100,
            is_fair="Yes" if chi_sq < CHI_SQUARE_CRITICAL else "No",
            chi_square=chi_sq,
            max_heads_streak=self._max_streak(HEADS),
            max_tails_streak=self._max_streak(TAILS)
        )

    def _max_streak(self, side: str) -> int:
        """Get maximum consecutive streak."""
        if self.results.size == 0:
            return 0

        streaks: npt.NDArray[np.int64] = (self.results == side).astype(np.int64)
        padded: npt.NDArray[np.int64] = np.concatenate([[0], streaks, [0]])
        diff: npt.NDArray[np.int64] = np.diff(padded)
        starts: npt.NDArray[np.int64] = np.where(diff == 1)[0]
        ends: npt.NDArray[np.int64] = np.where(diff == -1)[0]

        if len(starts) == 0:
            return 0

        return int(np.max(ends - starts))

    def calculate_streaks(self, side: str) -> list[int]:
        """Get all streak lengths."""
        if self.results.size == 0:
            return []

        streaks: npt.NDArray[np.int64] = (self.results == side).astype(np.int64)
        padded: npt.NDArray[np.int64] = np.concatenate([[0], streaks, [0]])
        diff: npt.NDArray[np.int64] = np.diff(padded)
        starts: npt.NDArray[np.int64] = np.where(diff == 1)[0]
        ends: npt.NDArray[np.int64] = np.where(diff == -1)[0]

        return (ends - starts).tolist()

    def save_cumulative(self, filepath: str = "output/data/coin_data.json") -> None:
        """Save results for cumulative."""
        os.makedirs("output/data", exist_ok=True)

        data: dict[str, list[str] | int] = {
            "results": self.results.tolist(),
            "total_runs": 1
        }
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                existing: dict = json.load(f)
            data["results"] = existing.get("results", []) + self.results.tolist()
            data["total_runs"] = existing.get("total_runs", 0) + 1

        with open(filepath, 'w') as f:
            json.dump(data, f)

    def load_cumulative(self, filepath: str = "output/data/coin_data.json") -> bool:
        """Load cumulative data."""
        if not os.path.exists(filepath):
            return False

        with open(filepath, 'r') as f:
            data: dict = json.load(f)
        self.results = np.array(data.get("results", []))
        self.heads = int(np.sum(self.results == HEADS))
        self.tails = int(np.sum(self.results == TAILS))
        return True

    def to_csv(self, filepath: str = "output/coin_results.csv") -> None:
        """Export flips to CSV."""
        import csv

        os.makedirs("output", exist_ok=True)

        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["flip_number", "result"])
            for i, result in enumerate(self.results, 1):
                writer.writerow([i, result])