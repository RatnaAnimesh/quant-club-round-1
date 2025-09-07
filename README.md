# Quant Club Recruitment Task Submission

This repository contains the submission for the Quant Club Recruitment Task 2025. It includes the implementation of a baseline moving average strategy as per the task description, and a more advanced, systematic mean-reversion portfolio strategy.

## Project Overview

The goal of this project is to demonstrate a systematic approach to quantitative trading research. It follows a complete pipeline:

1.  **Screening:** A universe of ~500 stocks is screened for statistical properties indicative of mean-reversion.
2.  **Selection:** The top 100 most promising candidates are selected to form a portfolio.
3.  **Backtesting:** A Bollinger Band mean-reversion strategy is applied to this portfolio. The backtest manages a simulated portfolio with a starting capital and realistic trade allocations.
4.  **Validation:** The strategy is tested on an in-sample period (2020-2023) and validated on a separate out-of-sample period (2024) to ensure robustness and check for overfitting.
5.  **Benchmarking:** The strategy's performance is compared against an equally-weighted Buy & Hold benchmark of the same portfolio.

## File Structure

-   `moving_average_strategy.py`: A script for the baseline Moving Average strategy as required by the task PDF.
-   `portfolio_mean_reversion_strategy.py`: The main script for the advanced portfolio strategy. This script performs the full screen, select, and backtest pipeline.
-   `stock_data_cache/`: A directory containing cached stock data to significantly speed up the screening process on subsequent runs.
-   `requirements.txt`: A list of all necessary Python dependencies.
-   `README.md`: This file.

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd quant-club-submission
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## How to Run

There are two main scripts that can be executed.

### 1. Baseline Moving Average Strategy

To run the simple moving average strategy on AAPL as described in the task PDF:

```bash
python moving_average_strategy.py
```

This will run the backtest and generate a plot named `moving_average_strategy.html`.

### 2. Advanced Portfolio Strategy

To run the full, end-to-end portfolio strategy:

```bash
python portfolio_mean_reversion_strategy.py
```

This script will:
-   Use the data in `stock_data_cache/` to accelerate the screening process.
-   Screen all stocks, select the top 100, and run the backtest.
-   Print a detailed performance summary to the console.
-   Generate a comprehensive performance analysis plot named `portfolio_strategy_analysis.html`.

**Note:** The first run of this script might still take a few minutes if any stocks are missing from the cache. Subsequent runs will be much faster.
