import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

# Set the default renderer to open in a browser
pio.renderers.default = "browser"

def get_data(ticker, start_date, end_date):
    """Downloads historical stock data from Yahoo Finance."""
    data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, multi_level_index=False)
    return data

def moving_average_strategy(data, window):
    """
    Generates trading signals based on a simple moving average crossover.
    Position is +1 (long) if Close > MA, and -1 (short) if Close < MA.
    """
    data['MA'] = data['Close'].rolling(window=window).mean()

    # Convert to numpy arrays to bypass pandas alignment issues
    close_prices = data['Close'].to_numpy()
    ma_values = data['MA'].to_numpy()

    # Generate positions using np.where for robustness
    data['Position'] = np.where(close_prices > ma_values, 1, -1)

    # Where MA is NaN at the start, we can't trade, so position should be 0
    data.loc[data['MA'].isna(), 'Position'] = 0

    return data

def calculate_pnl(data):
    """
    Calculates daily and cumulative Profit and Loss (PnL) based on the simple formula
    from the recruitment task PDF.
    PnL_t = Position_{t-1} * (Close_t - Close_{t-1})
    """
    # PnL is calculated based on yesterday's position and today's price change
    data['PnL'] = data['Position'].shift(1) * (data['Close'] - data['Close'].shift(1))
    data['Cumulative_PnL'] = data['PnL'].cumsum()
    data.fillna(0, inplace=True) # Fill any NaNs in PnL with 0
    return data

def evaluate_strategy(data):
    """Calculates key performance metrics for the strategy."""
    daily_returns = data['PnL'] # In this model, PnL represents daily returns in dollars
    
    # Check if there are any returns to analyze
    if daily_returns.std() == 0 or len(daily_returns) == 0:
        return 0, 0, 0

    # Sharpe Ratio (annualized, assuming 252 trading days)
    # We use daily PnL as our returns series.
    sharpe_ratio = np.sqrt(252) * daily_returns.mean() / daily_returns.std()

    # Maximum Drawdown
    cumulative_pnl = data['Cumulative_PnL']
    running_max = cumulative_pnl.cummax()
    drawdown = cumulative_pnl - running_max
    max_drawdown = drawdown.min()

    # Total Return
    total_return = cumulative_pnl.iloc[-1]

    return sharpe_ratio, max_drawdown, total_return

def main():
    """Main function to run the moving average strategy and display results."""
    # --- Configuration ---
    ticker = 'AAPL'
    start_date = '2020-01-01'
    end_date = '2024-12-31'
    ma_window = 20
    
    # --- Run Strategy ---
    print(f"Fetching data for {ticker}...")
    stock_data = get_data(ticker, start_date, end_date)
    
    print(f"Running Moving Average ({ma_window}-day) strategy...")
    strategy_data = moving_average_strategy(stock_data, window=ma_window)
    
    print("Calculating performance...")
    pnl_data = calculate_pnl(strategy_data)
    
    sharpe, max_dd, total_ret = evaluate_strategy(pnl_data)
    
    # --- Print Performance Metrics ---
    print("\n--- Strategy Performance ---")
    print(f"Ticker: {ticker}")
    print(f"Time Period: {start_date} to {end_date}")
    print(f"Total Return: ${total_ret:,.2f}")
    print(f"Sharpe Ratio (Annualized): {sharpe:.2f}")
    print(f"Maximum Drawdown: ${max_dd:,.2f}")

    # --- Plotting ---
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=pnl_data.index, 
        y=pnl_data['Cumulative_PnL'], 
        mode='lines', 
        name='Cumulative PnL'
    ))
    
    fig.update_layout(
        title=f'Moving Average ({ma_window}-day) Strategy on {ticker}',
        xaxis_title='Date',
        yaxis_title='Cumulative PnL ($)',
        template='plotly_white'
    )
    
    fig.show()
    fig.write_html('moving_average_strategy.html')
    print("\nPlot saved to 'moving_average_strategy.html'")


if __name__ == "__main__":
    main()
