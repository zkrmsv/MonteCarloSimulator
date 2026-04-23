"""
Monte Carlo Simulator - Interactive Menu
Terminal-based quantitative finance tool.
"""

from src.pi import PiSimulator
from src.coin import CoinSimulator
from src.blackjack import BlackjackSim, Strategy
from src.stock import StockSimulator


def main():
    print("\n" + "=" * 50)
    print("  Monte Carlo Simulator")
    print("  Quantitative Finance Risk Modeling Tool")
    print("=" * 50)
    print()
    print("  1. Pi Estimation")
    print("  2. Coin Flip Test")
    print("  3. Blackjack Simulation")
    print("  4. Stock Price Simulation")
    print("  5. Batch Mode")
    print("  6. Clear All Data")
    print("  0. Exit")
    print()

    choice = input("  Select: ").strip()

    import sys
    import os

    if choice == "0":
        print("  Goodbye!\n")
        return

    elif choice == "1":
        iters = input("  Iterations [10000]: ").strip()
        iters = int(iters) if iters else 10000
        print()
        os.system(f'python main.py pi -i {iters}')

    elif choice == "2":
        iters = input("  Iterations [10000]: ").strip()
        iters = int(iters) if iters else 10000
        print()
        os.system(f'python main.py coin -i {iters}')

    elif choice == "3":
        hands = input("  Hands [1000]: ").strip()
        hands = int(hands) if hands else 1000
        strat = input("  Strategy (basic/card-counting) [basic]: ").strip()
        strat = strat if strat else "basic"
        print()
        os.system(f'python main.py blackjack -i {hands} -s {strat}')

    elif choice == "4":
        symbol = input("  Symbol [AAPL]: ").strip()
        symbol = symbol if symbol else "AAPL"
        
        import yfinance
        ticker = yfinance.Ticker(symbol)
        try:
            info = ticker.info
            company_name = info.get('shortName', info.get('longName', 'Unknown'))
            print(f"  Company: {company_name}")
            confirm = input(f"  Confirm {symbol}? (y/n): ").strip().lower()
            if confirm != "y":
                print("  Cancelled.")
                print()
                main()
                return
        except:
            print(f"  Could not verify {symbol}, continuing...")
        
        model = input("  Model (gbm/jump-diffusion/stress) [gbm]: ").strip()
        model = model if model else "gbm"
        if model not in ["gbm", "jump-diffusion", "stress"]:
            model = "gbm"
        
        days = input("  Days [252]: ").strip()
        days = int(days) if days else 252
        paths = input("  Paths [1000]: ").strip()
        paths = int(paths) if paths else 1000
        print()
        os.system(f'python main.py stock {symbol} -d {days} -p {paths} -m {model}')

    elif choice == "5":
        sim = input("  Simulation (pi/coin/blackjack) [pi]: ").strip()
        sim = sim if sim else "pi"
        runs = input("  Runs [10]: ").strip()
        runs = int(runs) if runs else 10
        iters = input("  Iterations [10000]: ").strip()
        iters = int(iters) if iters else 10000
        print()
        os.system(f'python main.py batch {sim} -n {runs} -i {iters}')

    elif choice == "6":
        data_dir = "output/data"
        if os.path.exists(data_dir):
            files = [f for f in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, f))]
            if files:
                confirm = input("  Confirm clear all data? (y/n): ").strip().lower()
                if confirm == "y":
                    for f in files:
                        filepath = os.path.join(data_dir, f)
                        os.remove(filepath)
                    print("  All data cleared.")
                else:
                    print("  Cancelled.")
            else:
                print("  No data to clear.")
        else:
            print("  No data to clear.")

    else:
        print("  Invalid choice.")

    print()
    main()


if __name__ == "__main__":
    main()