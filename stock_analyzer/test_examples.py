"""
Advanced example demonstrating all features of the Stock Market Analyzer
Run this script to test the core functionality independently
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.fetcher import StockDataFetcher
from src.models.regression import RegressionModels
from src.visualization.charts import StockChartBuilder
from src.utils.helpers import (
    format_currency, calculate_change_percentage, 
    calculate_volatility, get_trend_direction
)
import pandas as pd
import numpy as np


def example_basic_analysis():
    """Example 1: Basic stock data analysis"""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Stock Analysis")
    print("="*60)
    
    # Fetch data
    print("\n1. Fetching AAPL data for last 6 months...")
    data = StockDataFetcher.fetch_stock_data("AAPL", period="6mo", interval="1d")
    
    if data.empty:
        print("Failed to fetch data")
        return
    
    print(f"✓ Loaded {len(data)} data points")
    
    # Calculate metrics
    current_price = data["Close"].iloc[-1]
    prev_price = data["Close"].iloc[0]
    change_pct = calculate_change_percentage(prev_price, current_price)
    volatility = calculate_volatility(data["Close"].values)
    trend = get_trend_direction(data["Close"].values)
    
    print(f"\n2. Stock Metrics:")
    print(f"   Current Price: {format_currency(current_price)}")
    print(f"   Period Change: {change_pct:+.2f}%")
    print(f"   Volatility: {volatility:.2f}%")
    print(f"   Trend: {trend}")
    print(f"   High: {format_currency(data['High'].max())}")
    print(f"   Low: {format_currency(data['Low'].min())}")


def example_regression_models():
    """Example 2: Test all regression models"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Regression Model Predictions")
    print("="*60)
    
    # Fetch data
    print("\n1. Fetching GOOGL data for last 1 year...")
    data = StockDataFetcher.fetch_stock_data("GOOGL", period="1y", interval="1d")
    
    if data.empty:
        print("Failed to fetch data")
        return
    
    # Prepare data
    prepared_data, prices = StockDataFetcher.prepare_data(data)
    print(f"✓ Loaded {len(data)} data points")
    
    # Create regression models
    print("\n2. Calculating regression models...")
    regression = RegressionModels(prices.values, data.index)
    
    # Linear Regression
    pred_linear, fitted_linear, r2_linear = regression.linear_regression(future_days=30)
    print(f"\n   Linear Regression:")
    print(f"      R² Score: {r2_linear:.4f}")
    print(f"      30-Day Prediction Avg: {format_currency(np.mean(pred_linear))}")
    print(f"      Range: {format_currency(np.min(pred_linear))} - {format_currency(np.max(pred_linear))}")
    
    # Polynomial Regression Degree 2
    pred_poly2, fitted_poly2, r2_poly2 = regression.polynomial_regression(degree=2, future_days=30)
    print(f"\n   Polynomial Regression (Degree 2):")
    print(f"      R² Score: {r2_poly2:.4f}")
    print(f"      30-Day Prediction Avg: {format_currency(np.mean(pred_poly2))}")
    print(f"      Range: {format_currency(np.min(pred_poly2))} - {format_currency(np.max(pred_poly2))}")
    
    # Polynomial Regression Degree 3
    pred_poly3, fitted_poly3, r2_poly3 = regression.polynomial_regression(degree=3, future_days=30)
    print(f"\n   Polynomial Regression (Degree 3):")
    print(f"      R² Score: {r2_poly3:.4f}")
    print(f"      30-Day Prediction Avg: {format_currency(np.mean(pred_poly3))}")
    print(f"      Range: {format_currency(np.min(pred_poly3))} - {format_currency(np.max(pred_poly3))}")
    
    # Spline Interpolation
    pred_spline, fitted_spline, r2_spline = regression.interpolate_cubic(future_days=30)
    print(f"\n   Cubic Spline Interpolation:")
    print(f"      R² Score: {r2_spline:.4f}")
    print(f"      30-Day Prediction Avg: {format_currency(np.mean(pred_spline))}")
    print(f"      Range: {format_currency(np.min(pred_spline))} - {format_currency(np.max(pred_spline))}")
    
    # Moving Averages
    ma7 = regression.moving_average(window=7)
    ma14 = regression.moving_average(window=14)
    ma30 = regression.moving_average(window=30)
    ema = regression.exponential_moving_average(span=12)
    
    print(f"\n   Moving Averages (Latest):")
    print(f"      MA 7-day: {format_currency(ma7[-1])}")
    print(f"      MA 14-day: {format_currency(ma14[-1])}")
    print(f"      MA 30-day: {format_currency(ma30[-1])}")
    print(f"      EMA 12: {format_currency(ema[-1])}")
    
    # Best model
    models = {
        "Linear": r2_linear,
        "Poly 2": r2_poly2,
        "Poly 3": r2_poly3,
        "Spline": r2_spline,
    }
    best_model = max(models, key=models.get)
    print(f"\n   ✓ Best Model: {best_model} (R² = {models[best_model]:.4f})")


def example_technical_analysis():
    """Example 3: Technical analysis with indicators"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Technical Analysis")
    print("="*60)
    
    # Fetch data
    print("\n1. Fetching MSFT data for last 3 months...")
    data = StockDataFetcher.fetch_stock_data("MSFT", period="3mo", interval="1d")
    
    if data.empty:
        print("Failed to fetch data")
        return
    
    # Prepare data with technical indicators
    prepared_data, _ = StockDataFetcher.prepare_data(data)
    print(f"✓ Loaded {len(data)} data points with technical indicators")
    
    print("\n2. Technical Indicators (Latest):")
    print(f"   Close Price: {format_currency(prepared_data['Close'].iloc[-1])}")
    print(f"   MA 7-day: {format_currency(prepared_data['MA_7'].iloc[-1])}")
    print(f"   MA 14-day: {format_currency(prepared_data['MA_14'].iloc[-1])}")
    print(f"   MA 30-day: {format_currency(prepared_data['MA_30'].iloc[-1])}")
    print(f"   EMA: {format_currency(prepared_data['EMA'].iloc[-1])}")
    
    print("\n3. Signal Analysis:")
    price = prepared_data['Close'].iloc[-1]
    ma7 = prepared_data['MA_7'].iloc[-1]
    ma30 = prepared_data['MA_30'].iloc[-1]
    
    if price > ma7 > ma30:
        print("   ✓ Golden Cross: Strong Uptrend Detected!")
    elif price < ma7 < ma30:
        print("   ✓ Death Cross: Strong Downtrend Detected!")
    elif price > ma30:
        print("   ✓ Above 30-day MA: Neutral to Positive Signal")
    else:
        print("   ✓ Below 30-day MA: Neutral to Negative Signal")


def example_compare_stocks():
    """Example 4: Compare multiple stocks"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Multi-Stock Comparison")
    print("="*60)
    
    stocks = ["AAPL", "GOOGL", "MSFT"]
    print(f"\nAnalyzing: {', '.join(stocks)}")
    
    results = {}
    for symbol in stocks:
        print(f"\n   Processing {symbol}...", end=" ")
        data = StockDataFetcher.fetch_stock_data(symbol, period="6mo")
        
        if data.empty:
            print("❌ Failed")
            continue
        
        change_pct = calculate_change_percentage(data["Close"].iloc[0], data["Close"].iloc[-1])
        volatility = calculate_volatility(data["Close"].values)
        
        results[symbol] = {
            "price": data["Close"].iloc[-1],
            "change": change_pct,
            "volatility": volatility,
        }
        print("✓ Success")
    
    print("\n2. Comparison Results:")
    print(f"\n{'Stock':<10} {'Price':<15} {'6M Change':<12} {'Volatility':<12}")
    print("-" * 50)
    for symbol, data in results.items():
        print(f"{symbol:<10} {format_currency(data['price']):<15} {data['change']:>+7.2f}%    {data['volatility']:>7.2f}%")


def main():
    """Run all examples"""
    print("\n" + "="*60)
    print("AI STOCK MARKET TREND ANALYZER - EXAMPLES")
    print("="*60)
    
    try:
        example_basic_analysis()
        example_regression_models()
        example_technical_analysis()
        example_compare_stocks()
        
        print("\n" + "="*60)
        print("ALL EXAMPLES COMPLETED SUCCESSFULLY! ✓")
        print("="*60)
        print("\nNow run the full dashboard with:")
        print("   streamlit run app.py")
        print("\n")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
