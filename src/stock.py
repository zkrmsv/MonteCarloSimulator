"""
Stock Price Simulation.
Downloads real data and simulates future price paths.
Supports GBM, Jump-Diffusion, and Stress Test models.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import TypedDict, Literal

import numpy as np
import numpy.typing as npt
import yfinance as yf

from .base import Simulator
from .logging_config import get_logger

RISK_FREE_RATE: float = 0.02


STRESS_SCENARIOS = {
    "2008": {
        "name": "2008 Financial Crisis",
        "description": "Lehman Brothers collapse, global recession",
        "returns": [
            -0.0304, -0.0412, -0.0092, -0.0331, -0.0154, 0.0112, -0.0023, -0.0198,
            -0.0456, -0.0177, -0.0023, -0.0112, 0.0321, 0.0212, -0.0333, -0.0221,
            -0.0177, -0.0033, -0.0298, -0.0089, 0.0021, 0.0112, -0.0123, -0.0056,
            -0.0254, -0.0189, 0.0156, 0.0234, -0.0089, -0.0445, -0.0223, 0.0198,
            -0.0277, -0.0112, 0.0034, -0.0234, -0.0156, 0.0312, 0.0123, -0.0045,
            -0.0277, -0.0178, -0.0089, 0.0056, -0.0345, -0.0112, 0.0212, -0.0034,
            -0.0189, -0.0001, 0.0123, 0.0156, -0.0356, -0.0223, 0.0223, 0.0112,
        ],
    },
    "2020": {
        "name": "COVID-19 Crash",
        "description": "Fastest bear market in history, V-shaped recovery",
        "returns": [
            -0.0312, -0.0345, -0.0112, -0.0289, -0.0445, -0.0623, -0.0445, -0.0312,
            -0.0334, 0.0445, 0.0556, 0.0234, 0.0334, 0.0156, 0.0412, 0.0223,
            -0.0123, 0.0256, 0.0156, 0.0334, -0.0012, 0.0212, 0.0112, -0.0056,
            0.0345, 0.0123, 0.0256, 0.0156, -0.0034, 0.0223, 0.0112, 0.0256,
            -0.0056, 0.0323, 0.0156, -0.0034, -0.0156, 0.0334, 0.0112, 0.0256,
            0.0056, -0.0123, -0.0012, 0.0223, 0.0156, 0.0312, -0.0023, 0.0256,
            0.0112, -0.0056, 0.0156, -0.0012, 0.0334, 0.0212, 0.0034, -0.0123,
        ],
    },
    "2022": {
        "name": "2022 Bear Market",
        "description": "Inflation shock, rate hikes, tech crash",
        "returns": [
            -0.0234, -0.0312, 0.0156, -0.0223, -0.0334, -0.0123, -0.0445, -0.0334,
            -0.0156, 0.0256, -0.0056, -0.0345, -0.0256, -0.0112, -0.0334, -0.0223,
            -0.0156, -0.0034, -0.0445, -0.0156, 0.0112, -0.0123, -0.0345, -0.0256,
            0.0156, -0.0223, -0.0334, -0.0112, -0.0445, -0.0156, 0.0256, 0.0112,
            -0.0034, -0.0345, -0.0223, 0.0156, -0.0123, -0.0445, -0.0334, -0.0056,
            -0.0256, 0.0112, -0.0034, -0.0345, -0.0223, -0.0112, -0.0445, -0.0334,
            -0.0156, 0.0256, -0.0056, -0.0345, -0.0256, -0.0112, -0.0334, -0.0223,
        ],
    },
    "black_monday": {
        "name": "1987 Black Monday",
        "description": "Single day -22% crash, fast recovery",
        "returns": [
            -0.2234, 0.0556, 0.0334, 0.0156, -0.0112, 0.0223, 0.0112, -0.0056,
            0.0256, 0.0156, -0.0034, 0.0334, 0.0112, -0.0012, 0.0223, 0.0156,
            -0.0056, 0.0256, 0.0112, -0.0034, -0.0112, 0.0334, 0.0156, 0.0056,
            -0.0123, 0.0223, 0.0112, -0.0056, 0.0256, 0.0156, -0.0034, -0.0112,
            0.0334, 0.0112, -0.0012, 0.0223, 0.0156, -0.0056, 0.0256, 0.0112,
            -0.0034, -0.0112, 0.0334, 0.0156, 0.0056, -0.0123, 0.0223, 0.0112,
            -0.0056, 0.0256, 0.0156, -0.0034, -0.0112, 0.0334, 0.0156, 0.0056,
        ],
    },
    "dotcom": {
        "name": "2000 Dot-com Bust",
        "description": "Tech bubble burst, multi-year decline",
        "returns": [
            -0.0256, -0.0334, -0.0156, -0.0445, -0.0256, -0.0112, -0.0556, -0.0334,
            -0.0156, -0.0445, -0.0256, 0.0156, -0.0034, -0.0445, -0.0334, -0.0112,
            -0.0556, -0.0256, 0.0112, -0.0034, -0.0445, -0.0334, -0.0156, -0.0112,
            -0.0556, -0.0256, 0.0156, -0.0034, -0.0445, -0.0334, -0.0156, -0.0112,
            -0.0556, -0.0256, 0.0112, -0.0034, -0.0445, -0.0334, -0.0156, -0.0112,
            -0.0556, -0.0256, 0.0156, -0.0034, -0.0445, -0.0334, -0.0156, -0.0112,
            -0.0556, -0.0256, 0.0112, -0.0034, -0.0445, -0.0334, -0.0156, -0.0112,
        ],
    },
}


class StockStats(TypedDict):
    symbol: str
    model: str
    current_price: float
    daily_return_mean: float
    daily_volatility: float
    annual_volatility: float
    simulated_mean: float
    simulated_std: float
    var_95: float
    var_99: float


class StockSimulator(Simulator):
    """Stock price simulator using GBM or Jump-Diffusion."""

    def __init__(
        self,
        symbol: str,
        days: int = 252,
        paths: int = 10000,
        model: Literal["gbm", "jump-diffusion", "stress"] = "gbm"
    ) -> None:
        """
        Initialize stock simulator.

        Args:
            symbol: Stock ticker (e.g., "AAPL", "BTC-USD")
            days: Trading days to simulate (default 252 = 1 year)
            paths: Number of simulation paths
            model: "gbm", "jump-diffusion", or "stress"
        """
        symbol = symbol.upper()

        crypto_symbols = ["BTC", "ETH", "SOL", "DOGE", "XRP", "ADA", "DOT", "LINK"]
        if symbol in crypto_symbols:
            symbol = symbol + "-USD"

        super().__init__(iterations=paths)
        self.symbol: str = symbol
        self.days: int = days
        self.paths: int = paths
        self.model: str = model
        self.historical_prices: npt.NDArray[np.float64] = np.array([])
        self.historical_ohlc: list = []
        self.daily_returns: npt.NDArray[np.float64] = np.array([])
        self.current_price: float = 0.0
        self.mu: float = 0.0
        self.sigma: float = 0.0
        self.simulated_prices: npt.NDArray[np.float64] = np.array([])
        
        self.jump_lambda: float = 0.1
        self.jump_mu: float = -0.05
        self.jump_sigma: float = 0.3

    def download_data(self, start: str = None, end: str = None) -> bool:
        """
        Download historical stock data from Yahoo Finance.

        Args:
            start: Start date (YYYY-MM-DD), default 2 years ago
            end: End date (YYYY-MM-DD), default today

        Returns:
            True if successful, False otherwise
        """
        log: logging.Logger = get_logger()

        if start is None:
            start_date = datetime.now() - timedelta(days=730)
            start = start_date.strftime("%Y-%m-%d")
        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")

        log.info("Downloading %s from %s to %s", self.symbol, start, end)

        try:
            ticker = yf.Ticker(self.symbol)
            data = ticker.history(start=start, end=end)

            if data.empty:
                log.error("No data found for %s", self.symbol)
                return False

            self.historical_prices = data["Close"].values

            self.historical_ohlc = [
                {"Open": float(row.Open), "High": float(row.High),
                 "Low": float(row.Low), "Close": float(row.Close),
                 "Volume": int(row.Volume)}
                for row in data.itertuples(index=True)
            ]

            self.current_price = float(self.historical_prices[-1])

            if len(self.historical_prices) < 30:
                log.error("Need at least 30 days of data")
                return False

            log.info("Downloaded %d days of data", len(self.historical_prices))
            log.info("Current price: $%.2f", self.current_price)

            return True

        except Exception as e:
            log.error("Download failed: %s", str(e))
            return False

    def calculate_metrics(self) -> None:
        """Calculate historical returns and volatility."""
        log: logging.Logger = get_logger()

        if len(self.historical_prices) < 2:
            raise ValueError("No historical data. Run download_data() first.")

        self.results = np.diff(np.log(self.historical_prices))
        self.daily_returns = self.results

        self.mu = float(np.mean(self.daily_returns))
        self.sigma = float(np.std(self.daily_returns, ddof=1))

        log.info("Daily return mean: %.4f%%", self.mu * 100)
        log.info("Daily volatility: %.4f%%", self.sigma * 100)
        log.info("Annual volatility: %.2f%%", self.sigma * np.sqrt(252) * 100)

    def run(self, verbose: bool = True) -> float:
        """
        Run simulation using selected model.

        Returns:
            Final price statistics
        """
        log: logging.Logger = get_logger()

        if self.model == "jump-diffusion":
            return self._run_jump_diffusion(verbose)
        elif self.model == "stress":
            return self._run_stress(verbose)
        else:
            return self._run_gbm(verbose)

    def _run_gbm(self, verbose: bool = True) -> float:
        """
        Run Geometric Brownian Motion simulation.
        """
        log: logging.Logger = get_logger()

        if verbose:
            log.info("Simulating %d paths for %d days (GBM)", self.paths, self.days)

        dt: float = 1 / 252
        n: int = self.days

        Z: npt.NDArray[np.float64] = np.random.standard_normal((n, self.paths))
        drift: npt.NDArray[np.float64] = (self.mu - 0.5 * self.sigma ** 2) * dt
        diffusion: npt.NDArray[np.float64] = self.sigma * np.sqrt(dt) * Z

        returns: npt.NDArray[np.float64] = np.exp(drift + diffusion)
        log_returns: npt.NDArray[np.float64] = np.cumprod(returns, axis=0)

        self.simulated_prices = self.current_price * log_returns

        final_prices: npt.NDArray[np.float64] = self.simulated_prices[-1, :]
        self.results = final_prices

        mean_price: float = float(np.mean(final_prices))
        std_price: float = float(np.std(final_prices))

        if verbose:
            log.info("Simulated mean: $%.2f", mean_price)
            log.info("Simulated std: $%.2f", std_price)

        return mean_price

    def _run_jump_diffusion(self, verbose: bool = True) -> float:
        """
        Run Jump-Diffusion (Merton) simulation.
        
        Adds random jumps to GBM to capture crash risk.
        Formula: S(t+dt) = S(t) * exp((mu - sigma^2/2 - lambda*mu_j)*dt + sigma*sqrt(dt)*Z + J)
        where J = jump amplitude
        """
        log: logging.Logger = get_logger()

        if verbose:
            log.info("Simulating %d paths for %d days (Jump-Diffusion)", self.paths, self.days)
            log.info("Jump params: lambda=%.2f, mu_j=%.2f, sigma_j=%.2f",
                   self.jump_lambda, self.jump_mu, self.jump_sigma)

        dt: float = 1 / 252
        n: int = self.days

        Z: npt.NDArray[np.float64] = np.random.standard_normal((n, self.paths))
        
        poisson: npt.NDArray[np.float64] = np.random.poisson(self.jump_lambda * dt, (n, self.paths))
        jump_returns: npt.NDArray[np.float64] = np.random.normal(
            self.jump_mu, self.jump_sigma, (n, self.paths)
        ) * poisson
        
        drift: npt.NDArray[np.float64] = (self.mu - 0.5 * self.sigma ** 2 - self.jump_lambda * self.jump_mu) * dt
        diffusion: npt.NDArray[np.float64] = self.sigma * np.sqrt(dt) * Z

        returns: npt.NDArray[np.float64] = np.exp(drift + diffusion + jump_returns)
        log_returns: npt.NDArray[np.float64] = np.cumprod(returns, axis=0)

        self.simulated_prices = self.current_price * log_returns

        final_prices: npt.NDArray[np.float64] = self.simulated_prices[-1, :]
        self.results = final_prices

        mean_price: float = float(np.mean(final_prices))
        std_price: float = float(np.std(final_prices))
        
        jumps_per_path: float = float(np.mean(np.sum(poisson > 0, axis=0)))

        if verbose:
            log.info("Simulated mean: $%.2f", mean_price)
            log.info("Simulated std: $%.2f", std_price)
            log.info("Avg jumps per path: %.2f", jumps_per_path)

        return mean_price

    def _run_stress(self, verbose: bool = True) -> float:
        """
        Run stress test simulation using historical crash scenarios.
        
        Simulates what would happen if past crashes repeat.
        """
        log: logging.Logger = get_logger()

        if verbose:
            log.info("Running stress test with historical scenarios")

        n: int = self.days
        final_prices_all: list = []

        for scenario_name, scenario in STRESS_SCENARIOS.items():
            scenario_returns = np.array(scenario["returns"])
            if len(scenario_returns) >= n:
                scenario_returns = scenario_returns[:n]
            else:
                repeats = (n // len(scenario_returns)) + 1
                scenario_returns = np.tile(scenario_returns, repeats)[:n]

            returns = np.exp(scenario_returns)
            prices = self.current_price * np.cumprod(returns)
            final_prices_all.append(float(prices[-1]))

        final_prices = np.array(final_prices_all)
        self.simulated_prices = np.array([[self.current_price] * len(final_prices_all)] + [final_prices] * 1)
        self.simulated_prices = np.tile(self.simulated_prices, (self.days, 1))
        self.results = final_prices

        mean_price: float = float(np.mean(final_prices))
        std_price: float = float(np.std(final_prices))
        max_loss: float = float((self.current_price - np.min(final_prices)) / self.current_price * 100)
        max_gain: float = float((np.max(final_prices) - self.current_price) / self.current_price * 100)

        if verbose:
            log.info("Stress test complete")
            log.info("Max loss: %.2f%%", max_loss)
            log.info("Max gain: %.2f%%", max_gain)

        return mean_price

    def get_stats(self) -> StockStats | dict[str, str]:
        """Get simulation statistics."""
        if self.simulated_prices.size == 0:
            return {"error": "No results. Run simulation first."}

        final_prices: npt.NDArray[np.float64] = self.simulated_prices[-1, :]

        returns_95: float = np.percentile(final_prices, 5)
        returns_99: float = np.percentile(final_prices, 1)

        var_95: float = float((self.current_price - returns_95) / self.current_price * 100)
        var_99: float = float((self.current_price - returns_99) / self.current_price * 100)

        return StockStats(
            symbol=self.symbol,
            model=self.model,
            current_price=self.current_price,
            daily_return_mean=self.mu * 100,
            daily_volatility=self.sigma * 100,
            annual_volatility=self.sigma * np.sqrt(252) * 100,
            simulated_mean=float(np.mean(final_prices)),
            simulated_std=float(np.std(final_prices)),
            var_95=var_95,
            var_99=var_99
        )

    def get_path(self, path_idx: int = 0) -> npt.NDArray[np.float64]:
        """Get a specific simulated price path."""
        if path_idx >= self.paths:
            path_idx = 0
        return self.simulated_prices[:, path_idx]

    def get_percentile_paths(self, percentile: float = 50) -> npt.NDArray[np.float64]:
        """Get percentile path across all simulations."""
        return np.percentile(self.simulated_prices, percentile, axis=1)