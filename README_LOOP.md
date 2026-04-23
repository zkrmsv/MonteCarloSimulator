# Monte Carlo Simulator - All-in-One Loop

This script runs all Monte Carlo simulations continuously in a loop.

## Usage

```bash
python run_all.py
```

## What it does

The script will:
1. Run Pi estimation simulation (10,000 iterations)
2. Run coin flip simulation (10,000 flips)
3. Run blackjack simulation (1,000 hands)
4. Display comprehensive statistics for each simulation
5. Ask if you want to run again

## Features

- **Pi Estimation**: Monte Carlo method using random points in a unit square
- **Coin Flip**: Tests fairness with chi-square analysis and streak tracking
- **Blackjack**: Simulates basic strategy with expected value calculation
- **Loop Mode**: Continues running until you choose to stop
- **Progress Bars**: Visual feedback during simulations
- **Statistical Analysis**: Confidence intervals, error analysis, and more

## Controls

- Press `y` or Enter to run another loop
- Press `n` to exit the program
- Press `Ctrl+C` to interrupt at any time

## Example Output

```
============================================================
         MONTE CARLO SIMULATOR - LOOP MODE
============================================================
Running all simulations continuously...
============================================================

🔄 LOOP #1
============================================================

🔢 PI ESTIMATION (10,000 iterations, 4 threads)
--------------------------------------------------
Estimated π: 3.144400
True π:     3.141593
Error:      0.002807
CI 95%:     [0.778063, 0.794137]
Points in circle: 7,861
Total points:     10,000
Ratio:      0.7861

🪙 COIN FLIP SIMULATION (10,000 flips, 4 threads)
--------------------------------------------------
Heads: 4,947 (49.47%)
Tails: 5,053 (50.53%)
Fair coin: Yes
Chi-square: 1.1236
Max heads streak: 12
Max tails streak: 13

🃏 BLACKJACK SIMULATION (1,000 hands, Basic Strategy)
--------------------------------------------------
Hands played: 1,000
Wins: 439 (43.9%)
Losses: 460 (46.0%)
Pushes: 101 (10.1%)
Total bet: $1,000
Profit: $-4
EV: -0.35%

✅ Loop #1 completed!

🔄 Run again? (y/n) [y]:
```