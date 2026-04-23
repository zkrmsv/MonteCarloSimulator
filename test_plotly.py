from src.coin import CoinSimulator
from src.plotly_viz import plot_coin_interactive
from src.pi import PiSimulator
from src.plotly_viz import plot_pi_interactive
from src.blackjack import BlackjackSim, Strategy
from src.plotly_viz import plot_blackjack_interactive

print("TestingPlotly...")

print("\n1. Coin Flip:")
sim = CoinSimulator(500)
sim.run()
stats = sim.get_stats()
plot_coin_interactive(sim.results, stats)
print("Done!")

print("\n2. Pi Estimation:")
sim = PiSimulator(500)
sim.run()
plot_pi_interactive(sim.inside_x, sim.inside_y, sim.outside_x, sim.outside_y, sim.results)
print("Done!")

print("\n3. Blackjack:")
sim = BlackjackSim(100, Strategy.BASIC)
sim.run()
plot_blackjack_interactive(sim.wins, sim.losses, sim.pushes, sim.profit, sim.mises, "Basic")
print("Done!")