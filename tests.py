"""
Unit Tests for Monte Carlo Simulator
Run with: python tests.py
"""

import unittest
import numpy as np

from src.pi import PiSimulator
from src.coin import CoinSimulator
from src.blackjack import BlackjackSim, Strategy


class TestPiSimulation(unittest.TestCase):
    def test_basic_run(self):
        sim = PiSimulator(1000)
        result = sim.run()
        self.assertIsNotNone(result)
        self.assertGreater(result, 0)

    def test_accuracy(self):
        sim = PiSimulator(100000)
        result = sim.run()
        self.assertGreater(result, 2.5)
        self.assertLess(result, 4.5)


class TestCoinSimulation(unittest.TestCase):
    def test_basic_run(self):
        sim = CoinSimulator(1000)
        sim.run()
        self.assertTrue(len(sim.results) > 0)

    def test_results_valid(self):
        sim = CoinSimulator(1000)
        sim.run()
        for r in sim.results:
            self.assertIn(r, ["H", "T"])


class TestBlackjackSimulation(unittest.TestCase):
    def test_basic_run(self):
        sim = BlackjackSim(100, Strategy.BASIC)
        sim.run()
        total = sim.wins + sim.losses + sim.pushes
        self.assertGreater(total, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)