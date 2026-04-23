# Monte Carlo Simulator

Quantitative finance tool for modeling uncertainty and risk. From casino games to stock portfolios.

## What it Does

Models uncertainty and risk through Monte Carlo simulation:
- What outcomes are possible?
- How likely is each outcome?
- What's the risk of losing money?

## Features

- **Pi Estimation** - Monte Carlo method demonstration
- **Coin Flip** - Statistical fairness testing
- **Blackjack** - Casino strategy optimization (Basic + Card Counting)
- **Stock Simulation** - Real market data with multiple models

## Quick Start

```bash
# Interactive menu
python run.py

# Command line
python main.py stock AAPL -d 30
python main.py pi -i 100000
python main.py coin -i 10000
python main.py blackjack -i 1000
```

---

## Stock Price Simulation

### Models

**GBM (Geometric Brownian Motion)**
- Standard model for stock prices
- Assumes continuous, smooth price movements
- Used by quants worldwide
- Best for: Normal market conditions

**Jump-Diffusion (Merton)**
- Adds random "jumps" to GBM
- Better captures crash risk
- Good for: Volatile assets (crypto, penny stocks)

**Stress Test**
- Tests against historical crashes
- Scenarios: 2008, COVID-19, 2022, 1987, Dot-com
- Best for: Risk assessment, worst-case planning

### Examples

```bash
# GBM model (default)
python main.py stock AAPL -d 30 -m gbm

# Jump-Diffusion (crash risk)
python main.py stock BTC-USD -d 30 -m jump-diffusion

# Stress test (historical crashes)
python main.py stock AAPL -d 30 -m stress

# 1 year simulation
python main.py stock TSLA -d 252 -p 5000
```

---

## Pi Estimation

Monte Carlo demonstration - estimate π by throwing random darts at a square.

### How it works

1. Generate random (x, y) in unit square
2. Count inside quarter circle
3. π ≈ 4 × inside / total

---

## Coin Flip

Test if a coin is fair using chi-square test.

### How it works

- Flip N times
- Compare heads/tails to expected 50/50
- χ² < 3.84 → fair at 95% confidence

---

## Blackjack

Simulate blackjack with two strategies:

- **Basic Strategy** - Optimal fixed decisions
- **Card Counting** - Hi-Lo system, skip when count negative (wonging)

### Expected Value

EV per hand. Negative = house edge.

---

## Project Structure

```
MontecarloSimulator/
├── src/
│   ├── base.py      # Simulation base class
│   ├── pi.py       # Pi estimation
│   ├── coin.py     # Coin flip test
│   ├── blackjack.py
│   ├── stock.py   # Stock simulation (GBM, Jump-Diffusion, Stress)
│   └── viz.py     # Matplotlib charts
├── main.py         # CLI
├── run.py          # Interactive menu
└── output/data/    # PNG outputs (overwritten each run)
```

## Output

All visualizations saved as PNG to `output/data/`:
- `pi_simulation.png`
- `coin_simulation.png`
- `blackjack_simulation.png`
- `AAPL_simulation.png`

## Requirements

- Python 3.8+
- numpy
- scipy
- matplotlib
- yfinance
- tqdm

## License

MIT