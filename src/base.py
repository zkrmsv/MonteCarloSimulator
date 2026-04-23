"""
Base Monte Carlo Simulator
Vectorized base class for all simulations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.stats as st


class Simulator(ABC):
    """Vectorized base class for Monte Carlo simulations."""

    def __init__(self, iterations: int) -> None:
        if iterations <= 0:
            raise ValueError("iterations must be positive")
        self.iterations: int = iterations
        self.results: npt.NDArray = np.array([])

    @abstractmethod
    def run(self, verbose: bool = True) -> Any:
        """Run the simulation."""
        pass

    def get_mean(self) -> float:
        """Get mean of results."""
        if self.results.size == 0:
            return 0.0
        return float(np.mean(self.results))

    def get_std(self) -> float:
        """Get standard deviation of results."""
        if self.results.size < 2:
            return 0.0
        return float(np.std(self.results, ddof=1))

    def confidence_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Calculate confidence interval."""
        if self.results.size == 0:
            return 0.0, 0.0
        n: int = self.results.size
        mean: float = float(np.mean(self.results))
        if n < 2:
            return mean, mean
        std: float = float(np.std(self.results, ddof=1))
        if n < 30:
            t: float = st.t.ppf((1 + level) / 2, n - 1)
        else:
            t = st.norm.ppf((1 + level) / 2)
        margin: float = t * std / np.sqrt(n)
        return float(mean - margin), float(mean + margin)