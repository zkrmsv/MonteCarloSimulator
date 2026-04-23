"""
Performance Benchmarks
Compare vectorized vs threaded implementations.
"""

import time
import numpy as np

from src.pi import PiSimulator
from src.coin import CoinSimulator


def benchmark_pi():
    """Benchmark Pi estimation."""
    print("=" * 60)
    print("PI ESTIMATION BENCHMARKS")
    print("=" * 60)
    
    iterations_list = [1000, 10000, 50000, 100000, 500000]
    
    print(f"\n{'Iterations':<12} {'Vectorized':<12} {'Threaded (4)':<12} {'Speedup':<10}")
    print("-" * 50)
    
    for iters in iterations_list:
        # Vectorized
        s1 = PiSimulator(iters)
        t1 = time.perf_counter()
        est1 = s1.run()
        t_vec = time.perf_counter() - t1
        
        # Threaded
        s2 = PiSimulator(iters)
        t2 = time.perf_counter()
        est2 = s2.run_threaded(4)
        t_thr = time.perf_counter() - t2
        
        speedup = t_thr / t_vec if t_vec > 0 else 0
        print(f"{iters:<12} {t_vec:<12.4f} {t_thr:<12.4f} {speedup:<10.2f}x")


def benchmark_coin():
    """Benchmark coin flip."""
    print("\n" + "=" * 60)
    print("COIN FLIP BENCHMARKS")
    print("=" * 60)
    
    iterations_list = [1000, 10000, 50000, 100000, 500000]
    
    print(f"\n{'Iterations':<12} {'Vectorized':<12} {'Threaded (4)':<12} {'Speedup':<10}")
    print("-" * 50)
    
    for iters in iterations_list:
        # Vectorized
        s1 = CoinSimulator(iters)
        t1 = time.perf_counter()
        s1.run()
        t_vec = time.perf_counter() - t1
        
        # Threaded
        s2 = CoinSimulator(iters)
        t2 = time.perf_counter()
        s2.run_threaded(4)
        t_thr = time.perf_counter() - t2
        
        speedup = t_thr / t_vec if t_vec > 0 else 0
        print(f"{iters:<12} {t_vec:<12.4f} {t_thr:<12.4f} {speedup:<10.2f}x")


def benchmark_comparison():
    """Show improvement over original."""
    print("\n" + "=" * 60)
    print("NUMPY VECTORIZATION BENEFITS")
    print("=" * 60)
    
    print("""
1. SINGLE-EXECUTION OVERHEAD: numpy operations are compiled C 
   routines - no Python loop overhead for millions of points

2. MEMORY EFFICIENCY: contiguous memory blocks, cache-friendly

3. PARALLELIZATION: numpy uses MKL/OpenBLAS for multi-threaded 
   math operations automatically

4. VECTORIZATION: operations apply to entire array at once:
   
   BEFORE (slow):  for i in range(1000000): check point
   AFTER (fast): points = random(1000000); inside = (x**2 + y**2) <= 1
""")
    
    print("\nExample - 1M points:")
    from src.pi import PiSimulator
    s = PiSimulator(1000000)
    t = time.perf_counter()
    est = s.run()
    t = time.perf_counter() - t
    print(f"  Vectorized: {t:.4f}s -> {est:.6f}")


if __name__ == "__main__":
    benchmark_pi()
    benchmark_coin()
    benchmark_comparison()