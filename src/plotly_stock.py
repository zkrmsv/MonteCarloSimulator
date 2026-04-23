"""
Stock Visualization - Full analysis with Lightweight Charts.
"""

import numpy as np
import pandas as pd
import os


def plot_stock_combined_html(
    symbol: str,
    historical_prices: list,
    simulated_prices: list,
    ohlc_data: list,
    current_price: float,
    days: int,
    output_path: str = "output/images/stock_analysis.html"
) -> str:
    """Create HTML with full Monte Carlo analysis."""
    
    ohlc_df = pd.DataFrame(ohlc_data)
    symbol_clean = symbol.replace("-USD", "").replace("-", "")
    
    prices = ohlc_df['Close'].tolist()
    
    ohlc_js = []
    for i, row in ohlc_df.iterrows():
        ohlc_js.append(f"{{time: {i}, open: {row['Open']}, high: {row['High']}, low: {row['Low']}, close: {row['Close']}}}")
    
    volume_js = []
    for i, row in ohlc_df.iterrows():
        color = "rgba(38,166,154,0.4)" if row['Close'] >= row['Open'] else "rgba(239,83,80,0.4)"
        volume_js.append(f"{{time: {i}, value: {row['Volume']}, color: '{color}'}}")
    
    sim_arr = np.array(simulated_prices)
    num_paths = min(50, sim_arr.shape[1])
    sim_days = sim_arr.shape[0]
    
    sim_paths_js = []
    for p in range(num_paths):
        path_data = f"[{{time: {len(ohlc_df)}, value: {sim_arr[0, p]}}}"
        for d in range(1, sim_days):
            path_data += f", {{time: {len(ohlc_df) + d}, value: {sim_arr[d, p]}}}"
        path_data += "]"
        sim_paths_js.append(path_data)
    
    final_prices = sim_arr[-1, :].tolist()
    sim_mean = float(np.mean(final_prices))
    sim_std = float(np.std(final_prices))
    
    p5 = float(np.percentile(final_prices, 5))
    p95 = float(np.percentile(final_prices, 95))
    p25 = float(np.percentile(final_prices, 25))
    p75 = float(np.percentile(final_prices, 75))
    p50 = float(np.percentile(final_prices, 50))
    
    returns = np.diff(np.log(np.array(prices))) * 100
    returns = returns[~np.isnan(returns)]
    returns = returns[~np.isinf(returns)]
    mu = float(np.mean(returns))
    sigma = float(np.std(returns))
    
    returns_js = returns.tolist()
    
    hist_bins = 40
    min_ret = float(np.min(returns))
    max_ret = float(np.max(returns))
    ret_bin_width = (max_ret - min_ret) / hist_bins
    returns_hist = []
    for i in range(hist_bins):
        bin_start = min_ret + i * ret_bin_width
        count = sum(1 for r in returns if bin_start <= r < bin_start + ret_bin_width)
        center = bin_start + ret_bin_width / 2
        color = "rgba(239,83,80,0.7)" if center < 0 else "rgba(38,166,154,0.7)"
        returns_hist.append(f"{{x: {center:.2f}, y: {count}, color: '{color}'}}")
    
    dist_min = min(final_prices)
    dist_max = max(final_prices)
    dist_bin_width = (dist_max - dist_min) / hist_bins
    dist_hist = []
    for i in range(hist_bins):
        bin_start = dist_min + i * dist_bin_width
        count = sum(1 for p in final_prices if bin_start <= p < bin_start + dist_bin_width)
        center = bin_start + dist_bin_width / 2
        color = "rgba(38,166,154,0.7)" if center >= current_price else "rgba(239,83,80,0.7)"
        dist_hist.append(f"{{x: {center:.2f}, y: {count}, color: '{color}'}}")

    full_html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{symbol_clean} Stock Analysis</title>
<script src="https://cdn.jsdelivr.net/npm/lightweight-charts@4.1.3/lightweight-charts.standalone.production.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  
  :root {{
    --bg:        #131722;
    --surface:   #1a1d29;
    --border:    #2a2e39;
    --text:      #d1d4dc;
    --muted:     #787b86;
    --green:     #0ecb81;
    --red:       #e94560;
    --blue:      #2962ff;
  }}
  
  html, body {{ height: 100%; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; overflow: hidden; }}
  
  .app {{ display: flex; flex-direction: column; height: 100vh; }}
  
  .header {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 20px; background: var(--surface); border-bottom: 1px solid var(--border);
  }}
  
  .header-left {{ display: flex; align-items: center; gap: 20px; }}
  .ticker {{ display: flex; align-items: baseline; gap: 10px; }}
  .ticker .sym {{ font-size: 20px; font-weight: 600; color: #fff; }}
  .ticker .price {{ font-size: 20px; font-weight: 600; color: var(--green); font-family: monospace; }}
  
  .header-right {{ display: flex; gap: 16px; font-size: 12px; color: var(--muted); }}
  .header-stat {{ text-align: right; }}
  .header-stat .label {{ font-size: 10px; text-transform: uppercase; color: var(--muted); }}
  .header-stat .value {{ font-size: 14px; color: var(--text); font-weight: 500; }}
  
  .tabs {{
    display: flex; gap: 4px; padding: 10px 20px; background: var(--surface);
    border-bottom: 1px solid var(--border);
  }}
  .tab {{
    padding: 8px 16px; background: transparent; border: none; color: var(--muted);
    font-size: 13px; font-weight: 500; cursor: pointer; border-radius: 6px;
    transition: all 0.2s;
  }}
  .tab:hover {{ background: var(--border); color: var(--text); }}
  .tab.active {{ background: var(--blue); color: #fff; }}
  
  .content {{ flex: 1; overflow: auto; }}
  .tab-content {{ display: none; height: 100%; }}
  .tab-content.active {{ display: block; }}
  
  .chart-view {{ height: 100%; display: flex; flex-direction: column; }}
  .main-chart {{ flex: 1; position: relative; min-height: 400px; }}
  #tv-chart {{ width: 100%; height: 100%; }}
  
  .stats-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 16px; padding: 20px;
  }}
  .stat-card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    padding: 16px;
  }}
  .stat-card .label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; margin-bottom: 4px; }}
  .stat-card .value {{ font-size: 22px; font-weight: 600; color: #fff; }}
  .stat-card .value.green {{ color: var(--green); }}
  .stat-card .value.red {{ color: var(--red); }}
  .stat-card .sub {{ font-size: 11px; color: var(--muted); margin-top: 4px; }}
  
  .chart-section {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    margin: 20px; padding: 20px;
  }}
  .chart-section h3 {{ font-size: 14px; font-weight: 500; margin-bottom: 15px; color: var(--text); }}
  .bar-chart {{ height: 250px; display: flex; align-items: flex-end; gap: 2px; }}
  .bar {{ flex: 1; transition: opacity 0.2s; min-width: 2px; }}
  .bar:hover {{ opacity: 0.8; }}
  
  .dist-chart {{ height: 250px; position: relative; }}
  #distCanvas, #returnsCanvas {{ width: 100%; height: 100%; }}
  
  .legend {{
    display: flex; gap: 20px; padding: 10px 20px; background: var(--surface);
    border-top: 1px solid var(--border); font-size: 12px; color: var(--muted);
  }}
  .legend-item {{ display: flex; align-items: center; gap: 6px; }}
  .legend-dot {{ width: 10px; height: 10px; border-radius: 2px; }}
  
  .info-box {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    margin: 20px; padding: 16px;
  }}
  .info-box h4 {{ font-size: 13px; font-weight: 500; margin-bottom: 8px; color: #fff; }}
  .info-box p {{ font-size: 12px; color: var(--muted); line-height: 1.5; }}
</style>
</head>
<body>
<div class="app">
  <div class="header">
    <div class="header-left">
      <div class="ticker">
        <span class="sym">{symbol_clean}</span>
        <span class="price">${current_price:,.2f}</span>
      </div>
    </div>
    <div class="header-right">
      <div class="header-stat">
        <div class="label">Simulated Days</div>
        <div class="value">{days}</div>
      </div>
      <div class="header-stat">
        <div class="label">Scenarios</div>
        <div class="value">{sim_arr.shape[1]:,}</div>
      </div>
      <div class="header-stat">
        <div class="label">Forecast Mean</div>
        <div class="value">${sim_mean:,.2f}</div>
      </div>
      <div class="header-stat">
        <div class="label">Volatility (Daily)</div>
        <div class="value">{sigma*100:.2f}%</div>
      </div>
    </div>
  </div>
  
  <div class="tabs">
    <button class="tab active" onclick="switchTab('chart')">📈 Candlestick</button>
    <button class="tab" onclick="switchTab('simulation')">🎯 Simulation Paths</button>
    <button class="tab" onclick="switchTab('distribution')">📊 Final Distribution</button>
    <button class="tab" onclick="switchTab('returns')">📉 Daily Returns</button>
    <button class="tab" onclick="switchTab('stats')">📋 Statistics</button>
  </div>
  
  <div class="content">
    <!-- Candlestick Chart Tab -->
    <div id="tab-chart" class="tab-content active">
      <div class="chart-view">
        <div class="main-chart">
          <div id="tv-chart"></div>
        </div>
        <div class="legend">
          <div class="legend-item"><span class="legend-dot" style="background:#0ecb81"></span> Bullish candle</div>
          <div class="legend-item"><span class="legend-dot" style="background:#e94560"></span> Bearish candle</div>
          <div class="legend-item"><span style="width:16px;height:2px;background:#2962ff"></span> Median projection</div>
          <div class="legend-item"><span style="width:16px;height:2px;background:rgba(14,203,129,0.6)"></span> 95th percentile</div>
          <div class="legend-item"><span style="width:16px;height:2px;background:rgba(233,69,96,0.6)"></span> 5th percentile</div>
          <div class="legend-item"><span class="legend-dot" style="background:rgba(255,255,255,0.1)"></span> Simulation paths</div>
        </div>
      </div>
    </div>
    
    <!-- Simulation Paths Tab -->
    <div id="tab-simulation" class="tab-content">
      <div class="stats-grid">
        <div class="stat-card">
          <div class="label">Current Price</div>
          <div class="value">${current_price:,.2f}</div>
        </div>
        <div class="stat-card">
          <div class="label">Median ({days} days)</div>
          <div class="value" style="color: #2962ff;">${p50:,.2f}</div>
          <div class="sub">50% probability</div>
        </div>
        <div class="stat-card">
          <div class="label">Optimistic (95th)</div>
          <div class="value green">${p95:,.2f}</div>
          <div class="sub">Best case scenario</div>
        </div>
        <div class="stat-card">
          <div class="label">Pessimistic (5th)</div>
          <div class="value red">${p5:,.2f}</div>
          <div class="sub">Worst case scenario</div>
        </div>
        <div class="stat-card">
          <div class="label">25th Percentile</div>
          <div class="value">${p25:,.2f}</div>
        </div>
        <div class="stat-card">
          <div class="label">75th Percentile</div>
          <div class="value">${p75:,.2f}</div>
        </div>
        <div class="stat-card">
          <div class="label">Probability of Profit</div>
          <div class="value green">{sum(1 for p in final_prices if p > current_price) / len(final_prices) * 100:.1f}%</div>
          <div class="sub">P(price &gt; ${current_price:,.0f})</div>
        </div>
        <div class="stat-card">
          <div class="label">Standard Deviation</div>
          <div class="value">${sim_std:,.2f}</div>
          <div class="sub">Expected variation</div>
        </div>
      </div>
      
      <div class="info-box">
        <h4>About Monte Carlo Simulation</h4>
        <p>We simulated {sim_arr.shape[1]:,} possible price paths over {days} trading days using Geometric Brownian Motion (GBM). 
        Each path uses historical daily returns (μ = {mu*100:.3f}%, σ = {sigma*100:.2f}%) to model future price movements. 
        The shaded areas show the 5th-95th percentile range (90% confidence), while the blue line shows the median path.</p>
      </div>
    </div>
    
    <!-- Distribution Tab -->
    <div id="tab-distribution" class="tab-content">
      <div class="chart-section">
        <h3>Final Price Distribution after {days} Days ({sim_arr.shape[1]:,} scenarios)</h3>
        <div class="dist-chart">
          <canvas id="distCanvas"></canvas>
        </div>
      </div>
      <div class="legend">
        <div class="legend-item"><span class="legend-dot" style="background:rgba(14,203,129,0.7)"></span> Above current price (profit)</div>
        <div class="legend-item"><span class="legend-dot" style="background:rgba(233,69,96,0.7)"></span> Below current price (loss)</div>
      </div>
    </div>
    
    <!-- Returns Tab -->
    <div id="tab-returns" class="tab-content">
      <div class="chart-section">
        <h3>Daily Returns Distribution ({len(ohlc_df)} historical days)</h3>
        <div class="dist-chart">
          <canvas id="returnsCanvas"></canvas>
        </div>
      </div>
      <div class="stats-grid">
        <div class="stat-card">
          <div class="label">Mean Daily Return</div>
          <div class="value" style="color: {'#0ecb81' if mu > 0 else '#e94560'};">{mu*100:.3f}%</div>
        </div>
        <div class="stat-card">
          <div class="label">Daily Volatility</div>
          <div class="value">{sigma*100:.2f}%</div>
        </div>
        <div class="stat-card">
          <div class="label">Annual Volatility</div>
          <div class="value">{sigma * 252**0.5 * 100:.1f}%</div>
          <div class="sub">σ × √252</div>
        </div>
        <div class="stat-card">
          <div class="label">Max Daily Return</div>
          <div class="value green">{max(returns)*100:.2f}%</div>
        </div>
        <div class="stat-card">
          <div class="label">Min Daily Return</div>
          <div class="value red">{min(returns)*100:.2f}%</div>
        </div>
        <div class="stat-card">
          <div class="label">VaR (95%)</div>
          <div class="value red">{np.percentile(returns, 5)*100:.2f}%</div>
          <div class="sub">Maximum expected daily loss</div>
        </div>
      </div>
    </div>
    
    <!-- Statistics Tab -->
    <div id="tab-stats" class="tab-content">
      <div class="stats-grid">
        <div class="stat-card">
          <div class="label">Symbol</div>
          <div class="value">{symbol_clean}</div>
        </div>
        <div class="stat-card">
          <div class="label">Current Price</div>
          <div class="value">${current_price:,.2f}</div>
        </div>
        <div class="stat-card">
          <div class="label">Historical Data Points</div>
          <div class="value">{len(ohlc_df)}</div>
        </div>
        <div class="stat-card">
          <div class="label">Simulation Days</div>
          <div class="value">{days}</div>
        </div>
        <div class="stat-card">
          <div class="label">Simulation Paths</div>
          <div class="value">{sim_arr.shape[1]:,}</div>
        </div>
        <div class="stat-card">
          <div class="label">Daily Return Mean (μ)</div>
          <div class="value">{mu*100:.4f}%</div>
        </div>
        <div class="stat-card">
          <div class="label">Daily Volatility (σ)</div>
          <div class="value">{sigma*100:.4f}%</div>
        </div>
        <div class="stat-card">
          <div class="label">Annual Return</div>
          <div class="value" style="color: {'#0ecb81' if mu * 252 > 0 else '#e94560'};">{mu * 252 * 100:.1f}%</div>
        </div>
        <div class="stat-card">
          <div class="label">Annual Volatility</div>
          <div class="value">{sigma * 252**0.5 * 100:.1f}%</div>
        </div>
        <div class="stat-card">
          <div class="label">Sharpe Ratio (Rf=2%)</div>
          <div class="value">{(mu * 252 - 0.02) / (sigma * 252**0.5):.2f}</div>
        </div>
        <div class="stat-card">
          <div class="label">Expected Price ({days}d)</div>
          <div class="value">${sim_mean:,.2f}</div>
        </div>
        <div class="stat-card">
          <div class="label">Expected Return</div>
          <div class="value" style="color: {'#0ecb81' if sim_mean > current_price else '#e94560'};">{((sim_mean/current_price)-1)*100:.2f}%</div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
// Distribution chart drawing
function drawDistChart() {{
  const canvas = document.getElementById('distCanvas');
  const ctx = canvas.getContext('2d');
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = rect.width;
  canvas.height = rect.height;
  
  const data = [{', '.join(dist_hist)}];
  const currentPrice = {current_price};
  
  const w = canvas.width;
  const h = canvas.height;
  const padding = {{top: 20, right: 20, bottom: 40, left: 60}};
  const chartW = w - padding.left - padding.right;
  const chartH = h - padding.top - padding.bottom;
  
  // Background
  ctx.fillStyle = '#1a1d29';
  ctx.fillRect(0, 0, w, h);
  
  const maxY = Math.max(...data.map(d => d.y));
  
  // Bars
  data.forEach(d => {{
    const barHeight = (d.y / maxY) * chartH;
    const x = padding.left + (d.x - {dist_min}) / ({dist_max} - {dist_min}) * chartW;
    const barW = chartW / data.length;
    
    ctx.fillStyle = d.color;
    ctx.fillRect(x - barW/2 + 1, padding.top + chartH - barHeight, barW - 2, barHeight);
  }});
  
  // Current price line
  const priceX = padding.left + (currentPrice - {dist_min}) / ({dist_max} - {dist_min}) * chartW;
  ctx.strokeStyle = '#fff';
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  ctx.moveTo(priceX, padding.top);
  ctx.lineTo(priceX, padding.top + chartH);
  ctx.stroke();
  ctx.setLineDash([]);
  
  ctx.fillStyle = '#fff';
  ctx.font = '11px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('Current: $' + currentPrice.toFixed(0), priceX, h - 10);
  
  // Y-axis
  ctx.fillStyle = '#787b86';
  ctx.font = '10px sans-serif';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 5; i++) {{
    const y = padding.top + chartH * (1 - i/5);
    const val = (maxY * i/5).toFixed(0);
    ctx.fillText(val, padding.left - 5, y + 3);
    
    ctx.strokeStyle = '#2a2e39';
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(w - padding.right, y);
    ctx.stroke();
  }}
  
  // X-axis
  ctx.textAlign = 'center';
  for (let i = 0; i <= 4; i++) {{
    const x = padding.left + chartW * i/4;
    const price = {dist_min} + ({dist_max} - {dist_min}) * i/4;
    ctx.fillText('$' + price.toFixed(0), x, h - 10);
  }}
}}

// Returns chart drawing
function drawReturnsChart() {{
  const canvas = document.getElementById('returnsCanvas');
  const ctx = canvas.getContext('2d');
  const rect = canvas.parentElement.getBoundingClientRect();
  canvas.width = rect.width;
  canvas.height = rect.height;
  
  const data = [{', '.join(returns_hist)}];
  
  const w = canvas.width;
  const h = canvas.height;
  const padding = {{top: 20, right: 20, bottom: 40, left: 60}};
  const chartW = w - padding.left - padding.right;
  const chartH = h - padding.top - padding.bottom;
  
  ctx.fillStyle = '#1a1d29';
  ctx.fillRect(0, 0, w, h);
  
  const maxY = Math.max(...data.map(d => d.y));
  
  data.forEach(d => {{
    const barHeight = (d.y / maxY) * chartH;
    const x = padding.left + (d.x - {min_ret}) / ({max_ret} - {min_ret}) * chartW;
    const barW = chartW / data.length;
    
    ctx.fillStyle = d.color;
    ctx.fillRect(x - barW/2 + 1, padding.top + chartH - barHeight, barW - 2, barHeight);
  }});
  
  // Zero line
  const zeroX = padding.left + (0 - {min_ret}) / ({max_ret} - {min_ret}) * chartW;
  ctx.strokeStyle = '#fff';
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(zeroX, padding.top);
  ctx.lineTo(zeroX, padding.top + chartH);
  ctx.stroke();
  ctx.setLineDash([]);
  
  ctx.fillStyle = '#fff';
  ctx.font = '11px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('0%', zeroX, h - 10);
  
  // Y-axis
  ctx.fillStyle = '#787b86';
  ctx.font = '10px sans-serif';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 5; i++) {{
    const y = padding.top + chartH * (1 - i/5);
    const val = (maxY * i/5).toFixed(0);
    ctx.fillText(val, padding.left - 5, y + 3);
    
    ctx.strokeStyle = '#2a2e39';
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(w - padding.right, y);
    ctx.stroke();
  }}
  
  // X-axis labels
  ctx.textAlign = 'center';
  for (let i = 0; i <= 4; i++) {{
    const x = padding.left + chartW * i/4;
    const val = {min_ret} + ({max_ret} - {min_ret}) * i/4;
    ctx.fillText(val.toFixed(1) + '%', x, h - 10);
  }}
}}

// Tab switching
function switchTab(tabId) {{
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + tabId).classList.add('active');
  document.querySelector(`[onclick="switchTab('$'{tabId})"]`).classList.add('active');
  
  if (tabId === 'distribution') {{
    setTimeout(drawDistChart, 50);
  }} else if (tabId === 'returns') {{
    setTimeout(drawReturnsChart, 50);
  }}
}}

// TradingView Chart
const chartEl = document.getElementById('tv-chart');
const chart = LightweightCharts.createChart(chartEl, {{
  layout: {{
    background: {{ type: 'solid', color: '#131722' }},
    textColor: '#787b86',
  }},
  grid: {{
    vertLines: {{ color: '#1a1d29' }},
    horzLines: {{ color: '#1a1d29' }},
  }},
  crosshair: {{
    mode: LightweightCharts.CrosshairMode.Normal,
  }},
  rightPriceScale: {{
    borderColor: '#2a2e39',
  }},
  timeScale: {{
    borderColor: '#2a2e39',
  }},
  handleScroll: {{ mouseWheel: true, pressedMouseMove: true }},
  handleScale: {{ axisPressedMouseMove: true, mouseWheel: true }},
}});

chartEl.clientReady ? null : chart.resize(chartEl.clientWidth, chartEl.clientHeight);

const ro = new ResizeObserver(entries => {{
  const e = entries[0];
  if (e.contentRect.width > 0 && e.contentRect.height > 0) {{
    chart.resize(e.contentRect.width, e.contentRect.height);
  }}
}});
ro.observe(chartEl);

// OHLC data
const ohlcData = [{', '.join(ohlc_js)}];

// Volume
const volumeSeries = chart.addHistogramSeries({{
  priceFormat: {{ type: 'volume' }},
  priceScaleId: 'volume',
}});
chart.priceScale('volume').applyOptions({{
  scaleMargins: {{ top: 0.82, bottom: 0 }},
}});
volumeSeries.setData([{', '.join(volume_js)}]);

// Candlesticks
const candleSeries = chart.addCandlestickSeries({{
  upColor: '#0ecb81',
  downColor: '#e94560',
  borderUpColor: '#0ecb81',
  borderDownColor: '#e94560',
  wickUpColor: '#0ecb81',
  wickDownColor: '#e94560',
}});
candleSeries.setData(ohlcData);

// Simulation paths
const simPaths = [{', '.join(sim_paths_js)}];
const currentPrice = {current_price};

// Add paths
simPaths.forEach(path => {{
  const endVal = path[path.length - 1].value;
  const color = endVal >= currentPrice ? 'rgba(14,203,129,0.08)' : 'rgba(233,69,96,0.06)';
  const line = chart.addLineSeries({{
    color: color,
    lineWidth: 1,
    crosshairMarkerVisible: false,
    lastValueVisible: false,
    priceLineVisible: false,
  }});
  line.setData(path);
}});

// Percentile calculations
const numSimDays = {sim_days};
const startTime = {len(ohlc_df)};

const pct5 = [], pct25 = [], pct50 = [], pct75 = [], pct95 = [];
for (let d = 0; d <= numSimDays; d++) {{
  const vals = simPaths.map(p => p[d] ? p[d].value : currentPrice).sort((a, b) => a - b);
  const getPct = (q) => vals[Math.floor(q * (vals.length - 1))];
  pct5.push({{ time: startTime + d, value: getPct(0.05) }});
  pct25.push({{ time: startTime + d, value: getPct(0.25) }});
  pct50.push({{ time: startTime + d, value: getPct(0.50) }});
  pct75.push({{ time: startTime + d, value: getPct(0.75) }});
  pct95.push({{ time: startTime + d, value: getPct(0.95) }});
}}

// Add percentile lines
chart.addLineSeries({{
  color: 'rgba(14,203,129,0.6)', lineWidth: 1, lineStyle: 2,
  crosshairMarkerVisible: false, lastValueVisible: false, priceLineVisible: false,
}}).setData(pct95);

chart.addLineSeries({{
  color: 'rgba(233,69,96,0.6)', lineWidth: 1, lineStyle: 2,
  crosshairMarkerVisible: false, lastValueVisible: false, priceLineVisible: false,
}}).setData(pct5);

chart.addLineSeries({{
  color: '#2962ff', lineWidth: 2,
  crosshairMarkerVisible: true, lastValueVisible: true, priceLineVisible: false,
}}).setData(pct50);

chart.timeScale().fitContent();

// Initial draw
setTimeout(() => {{
  chart.resize(chartEl.clientWidth, chartEl.clientHeight);
}}, 100);
</script>
</body>
</html>'''

    os.makedirs("output/images", exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(full_html)

    return output_path