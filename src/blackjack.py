"""
Monte Carlo Blackjack Simulation
Simulates blackjack with Hi-Lo card counting.
"""

from __future__ import annotations

import json
import logging
import os
import random
from enum import Enum
from typing import TypedDict

import numpy as np
import numpy.typing as npt
from tqdm import tqdm

from .logging_config import get_logger

HI_LO: dict[int, int] = {2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 0, 8: 0, 9: 0, 10: -1, 11: -1}
EDGE: dict[int, float] = {-6: -1.14, -5: -0.96, -4: -0.77, -3: -0.57, -2: -0.37, -1: -0.17, 0: 0.09, 0.39: 0.39, 2: 0.69, 3: 1.00, 4: 1.31, 5: 1.62}
BET_SIZE: dict[int, int] = {-6: 1, -5: 1, -4: 1, -3: 1, -2: 1, -1: 1, 0: 1, 1: 2, 2: 4, 3: 6, 4: 8, 5: 12}

NUM_DECKS: int = 6
NUM_CARDS: int = NUM_DECKS * 52


class Strategy(Enum):
    BASIC = "basic"
    CARD_COUNTING = "card_counting"


class BlackjackStats(TypedDict):
    strategy: str
    hands_played: int
    wins: int
    losses: int
    pushes: int
    win_pct: float
    loss_pct: float
    money_bet: float
    profit: float
    ev_pct: float


def create_shoe() -> list[int]:
    """Create and shuffle a shoe."""
    values: list[int] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 11]
    shoe: list[int] = []
    for _ in range(NUM_DECKS):
        for _ in range(4):
            for v in values:
                shoe.append(v)
    random.shuffle(shoe)
    return shoe


def hand_value(hand: list[int]) -> int:
    """Calculate hand value, handling aces."""
    total: int = sum(hand)
    aces: int = hand.count(11)
    while total > 21 and aces > 0:
        total -= 10
        aces -= 1
    return total


def hi_lo_count(cards: list[int]) -> int:
    """Calculate Hi-Lo running count."""
    return sum(HI_LO.get(c, 0) for c in cards)


def true_count(running: float, decks_left: float) -> float:
    """Calculate true count."""
    if decks_left <= 0:
        return float(running)
    return running / decks_left


def basic_strategy(hand: list[int], upcard: int) -> str:
    """Basic strategy decisions."""
    n: int = len(hand)
    val: int = hand_value(hand)

    if n == 2 and hand[0] == hand[1]:
        v = hand[0]
        if v in [11, 8]:
            return "split"
        if v == 10:
            return "stand"
        if v == 9:
            return "split" if upcard in [2, 3, 4, 5, 6, 8, 9] else "stand"
        if v == 7:
            return "split" if upcard <= 7 else "hit"
        if v == 6:
            return "split" if upcard <= 6 else "hit"
        if v in [2, 3]:
            return "split" if upcard <= 7 else "hit"
        if v == 5:
            return "double" if val == 10 else "stand"

    if 11 in hand:
        if val >= 19:
            return "stand"
        if val == 18:
            return "stand" if upcard <= 8 else "hit"
        if upcard in [4, 5, 6]:
            return "double"
        return "hit"

    if val <= 8:
        return "hit"
    if val == 9:
        return "double" if 3 <= upcard <= 6 else "hit"
    if val == 10:
        return "double" if 2 <= upcard <= 9 else "hit"
    if val == 11:
        return "double"
    if val == 12:
        return "stand" if 4 <= upcard <= 6 else "hit"
    if val <= 16:
        return "stand" if upcard <= 6 else "hit"
    return "stand"


def play_player(hand, upcard, shoe, idx):
    """Player plays their hand."""
    while True:
        val = hand_value(hand)
        if val > 21:
            break
        action = basic_strategy(hand, upcard)
        if action == "hit":
            hand.append(shoe[idx])
            idx += 1
        elif action == "stand":
            break
        elif action == "double":
            hand.append(shoe[idx])
            idx += 1
            break
        else:
            break
    return hand_value(hand), idx


def play_dealer(hand, shoe, idx):
    """Dealer plays their hand."""
    val = hand_value(hand)
    while val < 17:
        hand.append(shoe[idx])
        idx += 1
        val = hand_value(hand)
    return val, idx


def play_hand(shoe, idx, bet, use_insurance):
    """Play a single hand."""
    player_hand = [shoe[idx], shoe[idx + 2]]
    dealer_hand = [shoe[idx + 1], shoe[idx + 3]]

    vp = hand_value(player_hand)
    vd = hand_value(dealer_hand)

    insurance_profit = 0.0
    if dealer_hand[0] == 11 and use_insurance:
        ins = bet / 2
        if random.random() < 0.3077:
            insurance_profit = ins * 2
        else:
            insurance_profit = -ins

    if vp == 21 and vd == 21:
        return "push", insurance_profit
    if vp == 21:
        return "win", 1.5 * bet + insurance_profit

    next_idx = idx + 4
    vp, next_idx = play_player(player_hand, dealer_hand[0], shoe, next_idx)
    if vp > 21:
        return "lose", -bet + insurance_profit

    vd, _ = play_dealer(dealer_hand, shoe, next_idx)

    if vd > 21:
        return "win", bet + insurance_profit
    if vd > vp:
        return "lose", -bet + insurance_profit
    if vd < vp:
        return "win", bet + insurance_profit
    return "push", insurance_profit


class BlackjackSim:
    """Blackjack Monte Carlo simulator."""

    def __init__(self, iterations: int, strategy: Strategy, unit_bet: int = 10):
        self.iterations = iterations
        self.strategy = strategy
        self.unit_bet = unit_bet
        self.wins = self.losses = self.pushes = 0
        self.profit = 0.0
        self.mises = 0.0
        self.hands_played = 0

    def run(self) -> None:
        """Run the simulation."""
        log = get_logger()
        name = "Basic Strategy" if self.strategy == Strategy.BASIC else "Card Counting (Hi-Lo)"
        log.info("Starting Blackjack simulation: %s, %d hands", name, self.iterations)

        with tqdm(total=self.iterations, desc="Hands") as pbar:
            if self.strategy == Strategy.BASIC:
                for _ in range(self.iterations):
                    shoe = create_shoe()
                    result, profit = play_hand(shoe, 0, 1, False)
                    self.hands_played += 1
                    self._record(result, profit, 1.0)
                    pbar.update(1)
            else:
                shoe = create_shoe()
                idx = 0
                seen = []

                for _ in range(self.iterations):
                    running = hi_lo_count(seen)
                    cards_left = len(shoe) - idx
                    if cards_left < 30:
                        shoe = create_shoe()
                        idx = 0
                        seen = []
                        cards_left = NUM_CARDS

                    decks = max(1, cards_left / 52)
                    tc = true_count(running, decks)
                    bet = BET_SIZE.get(int(round(tc)), 1)

                    if bet == 1 and tc < 0:
                        if idx + 4 <= len(shoe):
                            seen.extend(shoe[idx:idx + 4])
                        idx += 4
                        pbar.update(1)
                        continue

                    self.hands_played += 1
                    take_ins = tc >= 3
                    result, profit = play_hand(shoe, idx, bet, take_ins)
                    self._record(result, profit)

                    seen.extend(shoe[idx:idx + 4])
                    idx += 4
                    pbar.update(1)

        self._print_results()

    def _record(self, result: str, profit: float, bet: float = 1.0) -> None:
        """Record a hand result."""
        self.profit += profit
        self.mises += bet
        if result == "win":
            self.wins += 1
        elif result == "lose":
            self.losses += 1
        else:
            self.pushes += 1

    def _print_results(self) -> None:
        """Print results."""
        from .logging_config import get_logger
        log = get_logger()
        total = self.hands_played or self.iterations
        ev = self.profit / self.mises if self.mises > 0 else 0

        log.info("=" * 50)
        log.info("BLACKJACK RESULTS")
        log.info("=" * 50)
        name = "Basic Strategy" if self.strategy == Strategy.BASIC else "Card Counting (Hi-Lo)"
        log.info("Strategy: %s", name)
        log.info("Hands played: %s", f"{total:,}")
        log.info("-" * 50)
        log.info("Wins: %s", f"{self.wins:,} ({self.wins/total*100:.1f}%)" if total > 0 else "0")
        log.info("Losses: %s", f"{self.losses:,} ({self.losses/total*100:.1f}%)" if total > 0 else "0")
        log.info("Pushes: %s", f"{self.pushes:,}")
        log.info("-" * 50)
        log.info("Money bet: %s", f"{self.mises:,.0f}")
        log.info("Profit: %s", f"{self.profit:,.0f}")
        log.info("EV: %s%%", f"{ev*100:.2f}")
        log.info("=" * 50)

    def to_csv(self, filepath: str = "output/blackjack_results.csv") -> None:
        """Export summary to CSV."""
        import csv
        import os
        
        os.makedirs("output", exist_ok=True)
        
        stats = {
            "strategy": "basic" if self.strategy == Strategy.BASIC else "card-counting",
            "hands_played": self.hands_played,
            "wins": self.wins,
            "losses": self.losses,
            "pushes": self.pushes,
            "win_pct": self.wins / self.hands_played * 100 if self.hands_played > 0 else 0,
            "loss_pct": self.losses / self.hands_played * 100 if self.hands_played > 0 else 0,
            "money_bet": self.mises,
            "profit": self.profit,
            "ev_pct": (self.profit / self.mises * 100) if self.mises > 0 else 0
        }
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=stats.keys())
            writer.writeheader()
            writer.writerow(stats)

    def save_cumulative(self, filepath: str = "output/data/blackjack_data.json") -> None:
        """Save results for cumulative analysis."""
        import json
        import os
        
        os.makedirs("output/data", exist_ok=True)
        
        run_data = {
            "hands_played": self.hands_played,
            "wins": self.wins,
            "losses": self.losses,
            "pushes": self.pushes,
            "profit": self.profit,
            "mises": self.mises,
            "ev_pct": (self.profit / self.mises * 100) if self.mises > 0 else 0
        }
        
        file_data = {"runs": [run_data], "total_runs": 1}
        
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                existing = json.load(f)
            existing_runs = existing.get("runs", [])
            existing_runs.append(run_data)
            file_data["runs"] = existing_runs
            file_data["total_runs"] = existing.get("total_runs", 0) + 1
        
        with open(filepath, 'w') as f:
            json.dump(file_data, f, indent=2)

    def load_cumulative(self, filepath: str = "output/data/blackjack_data.json") -> bool:
        """Load cumulative data."""
        import json
        import os
        
        if not os.path.exists(filepath):
            return False
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        runs = data.get("runs", [])
        if not runs:
            return False
        
        total_runs = data.get("total_runs", 0)
        self.hands_played = sum(r.get("hands_played", 0) for r in runs)
        self.wins = sum(r.get("wins", 0) for r in runs)
        self.losses = sum(r.get("losses", 0) for r in runs)
        self.pushes = sum(r.get("pushes", 0) for r in runs)
        self.profit = sum(r.get("profit", 0) for r in runs)
        self.mises = sum(r.get("mises", 0) for r in runs)
        
        return True