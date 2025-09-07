import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os
import shutil
from statsmodels.tsa.stattools import adfuller

# --- Configuration ---
# Use a smaller list for faster testing, expand for full analysis
TICKER_UNIVERSE = [
    "A", "AAL", "AAPL", "ABBV", "ABT", "ACN", "ADBE", "ADI", "ADM", "ADP", "ADSK", "AEE", "AEP", "AES", "AFL", "AIG", "AIZ", "AJG", "AKAM", "ALB", "ALGN", "ALK", "ALL", "ALLE", "AMAT", "AMCR", "AMD", "AME", "AMGN", "AMP", "AMZN", "ANET", "ANSS", "AON", "AOS", "APA", "APD", "APH", "APTV", "ARE", "ARW", "ATO", "AVB", "AVGO", "AVY", "AWK", "AXON", "AXP", "AZO", "BA", "BAC", "BALL", "BAX", "BBWI", "BBY", "BDX", "BEN", "BIIB", "BK", "BKNG", "BKR", "BLK", "BMY", "BR", "BRK-B", "BRO", "BSX", "BURL", "BWA", "BX", "C", "CAG", "CAH", "CAT", "CB", "CBOE", "CBRE", "CCI", "CCL", "CDNS", "CDW", "CE", "CEG", "CF", "CFG", "CHD", "CHRW", "CHTR", "CI", "CINF", "CL", "CLX", "CMA", "CMCSA", "CME", "CMG", "CMI", "CMS", "CNA", "CNP", "COF", "COO", "COST", "CPB", "CPRT", "CPT", "CRI", "CRM", "CSCO", "CSGP", "CSX", "CTAS", "CTLT", "CTRA", "CTSH", "CVS", "CVX", "D", "DAL", "DD", "DE", "DFS", "DG", "DGX", "DHI", "DHR", "DIS", "DLR", "DLTR", "DOV", "DOW", "DPZ", "DRI", "DTE", "DUK", "DVA", "DVN", "DXCM", "EA", "EBAY", "ECL", "ED", "EFX", "EIX", "EL", "ELV", "EMN", "EMR", "ENPH", "EOG", "EPAM", "EQIX", "EQR", "EQT", "ES", "ESS", "ETN", "ETR", "ETSY", "EVRG", "EW", "EXC", "EXPD", "EXPE", "EXR", "F", "FANG", "FAST", "FCX", "FDS", "FDX", "FE", "FFIV", "FIS", "FISV", "FITB", "FLT", "FMC", "FOXA", "FRT", "FSLR", "FTNT", "FTV", "GD", "GE", "GILD", "GIS", "GL", "GLW", "GM", "GNRC", "GOOG", "GOOGL", "GPC", "GPN", "GRMN", "GS", "GWW", "HAL", "HAS", "HBAN", "HCA", "HD", "HES", "HIG", "HII", "HLT", "HOLX", "HON", "HPE", "HPQ", "HRL", "HSIC", "HST", "HSY", "HUM", "HWM", "IBM", "ICE", "IDXX", "IEX", "IFF", "ILMN", "INCY", "INTC", "INTU", "INVH", "IP", "IPG", "IQV", "IRM", "ISRG", "IT", "ITW", "IVZ", "J", "JBHT", "JCI", "JNJ", "JPM", "K", "KDP", "KEY", "KEYS", "KHC", "KIM", "KLAC", "KMB", "KMI", "KMX", "KO", "KR", "L", "LDOS", "LEN", "LH", "LHX", "LIN", "LKQ", "LLY", "LMT", "LNT", "LOW", "LRCX", "LULU", "LUV", "LVS", "LW", "LYB", "LYV", "MA", "MAA", "MAR", "MAS", "MCD", "MCHP", "MCK", "MCO", "MDLZ", "MDT", "MET", "META", "MGM", "MHK", "MKC", "MKTX", "MLM", "MMC", "MMM", "MNST", "MO", "MOH", "MOS", "MPC", "MPWR", "MRK", "MRNA", "MRO", "MS", "MSCI", "MSFT", "MSI", "MTB", "MTD", "MU", "NCLH", "NDAQ", "NEE", "NEM", "NFLX", "NI", "NKE", "NOC", "NOW", "NRG", "NSC", "NTAP", "NTRS", "NUE", "NVDA", "NVR", "NWL", "NWS", "NWSA", "O", "ODFL", "OKE", "OMC", "ON", "ORCL", "ORLY", "OXY", "PANW", "PARA", "PAYC", "PAYX", "PCAR", "PCG", "PEG", "PEP", "PFE", "PFG", "PG", "PGR", "PH", "PHM", "PKG", "PLD", "PM", "PNC", "PNR", "PNW", "PPG", "PPL", "PRU", "PSA", "PSX", "PTC", "PWR", "PXD", "PYPL", "QCOM", "QRVO", "RCL", "REG", "REGN", "RF", "RHI", "RJF", "RL", "RMD", "ROK", "ROL", "ROP", "ROST", "RSG", "RTX", "SBAC", "SBUX", "SCHW", "SEE", "SHW", "SJM", "SLB", "SNA", "SO", "SPG", "SPGI", "SRE", "STE", "STT", "STX", "STZ", "SWK", "SWKS", "SYF", "SYK", "SYY", "T", "TAP", "TDG", "TDY", "TECH", "TEL", "TER", "TFC", "TFX", "TGT", "TJX", "TMO", "TMUS", "TPR", "TRGP", "TRMB", "TROW", "TRV", "TSCO", "TSLA", "TSN", "TT", "TTWO", "TXN", "TXT", "UAL", "UDR", "UHS", "ULTA", "UNH", "UNP", "UPS", "URI", "USB", "V", "VFC", "VICI", "VLO", "VMC", "VRSK", "VRSN", "VRTX", "VTR", "VTRS", "VZ", "WAB", "WBA", "WBD", "WDC", "WEC", "WELL", "WFC", "WHR", "WM", "WMB", "WMT", "WRB", "WRK", "WST", "WTW", "WY", "WYNN", "XEL", "XOM", "XRAY", "XYL", "YUM", "ZBH", "ZBRA", "ZION", "ZTS"
]
CACHE_DIR = 'stock_data_cache'
START_DATE = '2020-01-01'
END_DATE = '2024-12-31'
IN_SAMPLE_END = '2023-12-31'

# --- Phase 1: Screening ---
def screen_stocks(tickers, start_date, end_date):
    """
    Screens a list of tickers for mean-reversion characteristics.
    - Downloads historical data and caches it.
    - Calculates lag-1 autocorrelation and Augmented Dickey-Fuller (ADF) p-value.
    """
    print(f"--- Starting Stock Screening for {len(tickers)} tickers ---")
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)

    results = []
    for i, ticker in enumerate(tickers):
        print(f"Screening {i+1}/{len(tickers)}: {ticker}", end='\r')
        try:
            cache_file = os.path.join(CACHE_DIR, f'{ticker}.csv')
            if os.path.exists(cache_file):
                data = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            else:
                data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, progress=False)
                if not data.empty:
                    data.to_csv(cache_file)

            if data.empty or len(data) < 40: # Need enough data for stats
                continue
            
            daily_returns = data['Close'].pct_change().dropna()
            
            if daily_returns.empty or daily_returns.std() == 0:
                continue

            autocorr = daily_returns.autocorr(lag=1)
            adf_pvalue = adfuller(daily_returns)[1]
            
            results.append({
                'Ticker': ticker,
                'Autocorrelation': autocorr,
                'ADF_p_value': adf_pvalue
            })
        except Exception:
            continue # Ignore tickers that fail to download or process
    print("\nScreening complete.")
    return pd.DataFrame(results)

# --- Phase 2: Selection ---
def select_portfolio(screening_results, top_n=100):
    """
    Selects the top N stocks based on screening criteria.
    - Filters for negative autocorrelation (mean-reversion signal).
    - Filters for low ADF p-value (stationarity).
    - Sorts by the most negative autocorrelation.
    """
    print(f"--- Selecting Top {top_n} Stocks for Portfolio ---")
    filtered = screening_results[
        (screening_results['Autocorrelation'] < -0.05) & # Stricter filter
        (screening_results['ADF_p_value'] < 0.05)
    ].copy()
    
    selected = filtered.sort_values(by='Autocorrelation', ascending=True).head(top_n)
    print(f"Selected {len(selected)} stocks out of {len(screening_results)} screened.")
    return selected['Ticker'].tolist()

# --- Phase 3: Strategy & Simulation ---
def get_portfolio_data(tickers, start_date, end_date):
    """Downloads data for the final selected portfolio."""
    print(f"Downloading data for {len(tickers)} portfolio stocks...")
    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)
    return data

def bollinger_band_portfolio_strategy(data, window, std_dev):
    """
    Generates Bollinger Band trading signals for a portfolio of stocks.
    Returns a DataFrame of positions (1 for long, 0 for flat).
    """
    positions = pd.DataFrame(index=data.index)
    for ticker in data['Close'].columns:
        close_price = data['Close'][ticker]
        ma = close_price.rolling(window=window).mean()
        std = close_price.rolling(window=window).std()
        lower_band = ma - (std * std_dev)

        # Signal generation
        signal = pd.Series(0, index=data.index)
        signal[close_price < lower_band] = 1  # Buy signal
        signal[close_price >= ma] = -1       # Exit signal

        # Position management
        position = 0
        ticker_positions = []
        for i in range(len(data)):
            s = signal.iloc[i]
            if position == 0 and s == 1:
                position = 1
            elif position == 1 and s == -1:
                position = 0
            ticker_positions.append(position)
        positions[ticker] = ticker_positions
    return positions

def simulate_portfolio_performance(data, positions, start_capital, allocation_per_trade):
    """
    Simulates trading a portfolio with a shared cash pool and dynamic allocation.
    """
    cash = start_capital
    shares = {ticker: 0 for ticker in data['Close'].columns}
    portfolio_values = []

    for i in range(len(data)):
        # Trading logic for today
        for ticker in data['Close'].columns:
            current_pos = positions[ticker].iloc[i]
            prev_pos = positions[ticker].iloc[i-1] if i > 0 else 0
            
            if current_pos != prev_pos:
                price = data['Close'][ticker].iloc[i]
                if price > 0:
                    # Buy Signal
                    if current_pos == 1 and prev_pos == 0:
                        portfolio_value_at_trade = cash + sum(shares[t] * data['Close'][t].iloc[i] for t in shares)
                        capital_to_invest = portfolio_value_at_trade * allocation_per_trade
                        if cash >= capital_to_invest:
                            shares_to_buy = capital_to_invest / price
                            shares[ticker] += shares_to_buy
                            cash -= capital_to_invest
                    # Sell Signal
                    elif current_pos == 0 and prev_pos == 1:
                        cash += shares[ticker] * price
                        shares[ticker] = 0

        # Calculate portfolio value at the end of the day
        end_of_day_value = cash + sum(shares[t] * data['Close'][t].iloc[i] for t in shares if not pd.isna(data['Close'][t].iloc[i]))
        portfolio_values.append(end_of_day_value)

    return pd.Series(portfolio_values, index=data.index)

# --- Phase 4: Evaluation & Visualization ---
def evaluate_performance(portfolio_value, start_capital):
    """Calculates key performance metrics for a portfolio equity curve."""
    total_return_pct = ((portfolio_value.iloc[-1] / start_capital) - 1) * 100
    daily_returns = portfolio_value.pct_change().dropna()
    sharpe_ratio = np.sqrt(252) * daily_returns.mean() / daily_returns.std() if daily_returns.std() != 0 else 0
    
    running_max = portfolio_value.cummax()
    drawdown_series = (portfolio_value - running_max) / running_max
    max_drawdown_pct = drawdown_series.min() * 100

    return total_return_pct, sharpe_ratio, max_drawdown_pct, daily_returns, drawdown_series

def plot_results(in_sample_value, out_of_sample_value, benchmark_value, is_returns, is_drawdown, oos_returns, oos_drawdown):
    """Generates a comprehensive plot of the strategy vs. benchmark."""
    print("--- Generating Performance Plot ---")
    from plotly.subplots import make_subplots
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=('Performance vs. Benchmark (Log Scale)', 'Strategy Drawdown', '6-Month Rolling Sharpe Ratio')
    )

    # Plot 1: Equity Curves
    fig.add_trace(go.Scatter(x=in_sample_value.index, y=in_sample_value, mode='lines', name='Strategy (In-Sample)'), row=1, col=1)
    fig.add_trace(go.Scatter(x=out_of_sample_value.index, y=out_of_sample_value, mode='lines', name='Strategy (Out-of-Sample)', line=dict(dash='dash')), row=1, col=1)
    fig.add_trace(go.Scatter(x=benchmark_value.loc[in_sample_value.index[0]:out_of_sample_value.index[-1]].index, y=benchmark_value.loc[in_sample_value.index[0]:out_of_sample_value.index[-1]], mode='lines', name='Benchmark (Buy & Hold)', line=dict(color='grey')), row=1, col=1)
    fig.update_yaxes(title_text="Portfolio Value ($)", type="log", row=1, col=1)

    # Plot 2: Drawdown
    fig.add_trace(go.Scatter(x=is_drawdown.index, y=is_drawdown * 100, mode='lines', name='In-Sample Drawdown', fill='tozeroy', line=dict(color='red')), row=2, col=1)
    fig.add_trace(go.Scatter(x=oos_drawdown.index, y=oos_drawdown * 100, mode='lines', name='Out-of-Sample Drawdown', fill='tozeroy', line=dict(color='salmon', dash='dash')), row=2, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)

    # Plot 3: Rolling Sharpe
    rolling_sharpe_is = is_returns.rolling(window=126).mean() / is_returns.rolling(window=126).std() * np.sqrt(252)
    rolling_sharpe_oos = oos_returns.rolling(window=126).mean() / oos_returns.rolling(window=126).std() * np.sqrt(252)
    fig.add_trace(go.Scatter(x=rolling_sharpe_is.index, y=rolling_sharpe_is, mode='lines', name='In-Sample Rolling Sharpe'), row=3, col=1)
    fig.add_trace(go.Scatter(x=rolling_sharpe_oos.index, y=rolling_sharpe_oos, mode='lines', name='Out-of-Sample Rolling Sharpe', line=dict(dash='dash')), row=3, col=1)
    fig.update_yaxes(title_text="6M Rolling Sharpe", row=3, col=1)


    fig.update_layout(
        height=1000,
        title_text='Comprehensive Strategy Performance Analysis',
        template='plotly_white',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig.show()
    fig.write_html('portfolio_strategy_analysis.html')
    print("Plot saved to 'portfolio_strategy_analysis.html'")


def main():
    """Main pipeline to run the entire quant research process."""
    # 1. SCREEN
    screening_results = screen_stocks(TICKER_UNIVERSE, START_DATE, END_DATE)
    
    # Add a check to ensure the screening was successful
    if screening_results.empty or 'Autocorrelation' not in screening_results.columns:
        print("Screening resulted in no data. Cannot proceed. Exiting.")
        return

    # 2. SELECT
    portfolio_tickers = select_portfolio(screening_results, top_n=100)
    if not portfolio_tickers:
        print("No stocks met the selection criteria. Exiting.")
        return

    # 3. GET DATA for the selected portfolio
    portfolio_data = get_portfolio_data(portfolio_tickers, START_DATE, END_DATE)
    in_sample_data = portfolio_data.loc[:IN_SAMPLE_END]
    out_of_sample_data = portfolio_data.loc[IN_SAMPLE_END:]

    # 4. STRATEGY & SIMULATION
    print("--- Backtesting Strategy ---")
    start_capital = 100000
    bb_params = {'window': 20, 'std_dev': 2.0}
    allocation = 0.02 # Allocate 2% of portfolio value per trade

    # In-Sample
    in_sample_positions = bollinger_band_portfolio_strategy(in_sample_data, **bb_params)
    in_sample_value = simulate_portfolio_performance(in_sample_data, in_sample_positions, start_capital, allocation)

    # Out-of-Sample
    # We need to carry over the final state (cash, shares) from the in-sample period for a continuous simulation, 
    # but for simplicity here, we restart with the end capital.
    oos_start_capital = in_sample_value.iloc[-1]
    out_of_sample_positions = bollinger_band_portfolio_strategy(out_of_sample_data, **bb_params)
    out_of_sample_value = simulate_portfolio_performance(out_of_sample_data, out_of_sample_positions, oos_start_capital, allocation)

    # 5. BENCHMARK
    print("--- Calculating Benchmark Performance ---")
    benchmark_returns = portfolio_data['Close'].pct_change().mean(axis=1) # Equally weighted portfolio
    benchmark_value = start_capital * (1 + benchmark_returns).cumprod()

    # 6. EVALUATION
    print("\n--- Performance Evaluation ---")
    is_ret, is_sharpe, is_mdd, is_returns, is_drawdown = evaluate_performance(in_sample_value, start_capital)
    oos_ret, oos_sharpe, oos_mdd, oos_returns, oos_drawdown = evaluate_performance(out_of_sample_value, oos_start_capital)
    bench_ret, bench_sharpe, bench_mdd, _, _ = evaluate_performance(benchmark_value.loc[in_sample_value.index], start_capital)

    print(f"\nStrategy (In-Sample):")
    print(f"  Total Return: {is_ret:.2f}% | Sharpe Ratio: {is_sharpe:.2f} | Max Drawdown: {is_mdd:.2f}% ")
    print(f"\nStrategy (Out-of-Sample):")
    print(f"  Total Return: {oos_ret:.2f}% | Sharpe Ratio: {oos_sharpe:.2f} | Max Drawdown: {oos_mdd:.2f}% ")
    print(f"\nBenchmark (Buy & Hold, In-Sample):")
    print(f"  Total Return: {bench_ret:.2f}% | Sharpe Ratio: {bench_sharpe:.2f} | Max Drawdown: {bench_mdd:.2f}% ")

    # 7. VISUALIZATION
    plot_results(in_sample_value, out_of_sample_value, benchmark_value, is_returns, is_drawdown, oos_returns, oos_drawdown)

if __name__ == "__main__":
    main()
