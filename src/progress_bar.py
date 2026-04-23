"""
Progress bar animations for terminal.
"""

import sys
import time

try:
    from colorama import init, Fore, Style
    init(autoreset=True)
except ImportError:
    class Fore:
        RED = GREEN = BLUE = CYAN = YELLOW = MAGENTA = WHITE = RESET = ''
    class Style:
        RESET_ALL = BRIGHT = DIM = ''


class ProgressAnimation:
    """Animated progress bar for simulations."""
    
    def __init__(self, total: int, desc: str = "Running", width: int = 40):
        self.total = total
        self.desc = desc
        self.width = width
        self.current = 0
        self.start_time = time.time()
        self.last_update = 0
        self.update_interval = max(1, total // 100)
    
    def update(self, current: int = None, force: bool = False):
        """Update progress bar."""
        if current is not None:
            self.current = current
        else:
            self.current += 1
        
        if not force and (time.time() - self.last_update) < 0.05:
            return
        
        self.last_update = time.time()
        elapsed = time.time() - self.start_time
        pct = self.current / self.total if self.total > 0 else 0
        filled = int(self.width * pct)
        bar = '█' * filled + '░' * (self.width - filled)
        
        eta = ""
        if pct > 0:
            remaining = elapsed / pct * (1 - pct)
            eta = f" ETA: {int(remaining)}s"
        
        line = f"\r{Fore.CYAN}{self.desc}: {bar} {pct*100:5.1f}% {self.current:,}/{self.total:,}{eta}   "
        sys.stdout.write(line)
        sys.stdout.flush()
    
    def finish(self):
        """Complete the progress bar."""
        self.current = self.total
        self.update(force=True)
        elapsed = time.time() - self.start_time
        sys.stdout.write(f" Done in {elapsed:.2f}s!\n")
        sys.stdout.flush()


def animate_pi_dots(n: int, desc: str = "Dropping points"):
    """Show animated dots dropping effect."""
    import numpy as np
    
    print(f"\n{Fore.CYAN}{desc}:\n")
    
    x = np.random.random(n)
    y = np.random.random(n)
    inside = (x**2 + y**2) <= 1.0
    
    batch = max(1, n // 30)
    for i in range(0, n, batch):
        end = min(i + batch, n)
        
        inside_count = np.sum(inside[:end])
        estimate = 4.0 * inside_count / end
        
        bar = '●' * inside_count + '○' * (end - inside_count)
        if len(bar) > 100:
            bar = bar[:50] + '..' + bar[-50:]
        
        sys.stdout.write(f"\r{Fore.GREEN}In: {Fore.RED}{inside_count:,} {bar[:50]} Est: {estimate:.4f}   ")
        sys.stdout.flush()
        time.sleep(0.02)
    
    print(f"\n{Fore.GREEN}Final estimate: {estimate:.6f}")


def animate_coin_flips(n: int, results: list):
    """Show animated coin flip results."""
    print(f"\n{Fore.YELLOW}Coin Flips:\n")
    
    batch = max(1, n // 30)
    for i in range(0, n, batch):
        end = min(i + batch, n)
        segment = results[:end]
        
        heads = sum(1 for r in segment if r == 'H')
        tails = end - heads
        
        h_bar = Fore.GREEN + 'H' * min(heads, 50)
        t_bar = Fore.RED + 'T' * min(tails, 50)
        
        sys.stdout.write(f"\r{h_bar}{t_bar} H:{heads:,} T:{tails:,} ({heads/end*100:.1f}%)     ")
        sys.stdout.flush()
        time.sleep(0.01)
    
    print()


def spinning_cursor(task: str = "Running"):
    """Show spinning cursor animation."""
    symbols = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧']
    for i, s in enumerate(symbols * 10):
        sys.stdout.write(f"\r{Fore.CYAN}{s} {task}...")
        sys.stdout.flush()
        time.sleep(0.1)
        if i > 50:
            break