"""
AI Stock Market Trend Approximation System - Professional Dashboard
Main Streamlit Application with Advanced Analytics
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sys
import os

# Add src to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)        # /mount/src/stock_analyzer/stock_analyzer
sys.path.insert(0, PARENT_DIR)      # /mount/src/stock_analyzer
sys.path.insert(0, os.path.dirname(PARENT_DIR))  # /mount/src
from src import config
from src.data.fetcher import StockDataFetcher
from src.data.data_loader import MultiStockDataLoader
from src.models.regression import RegressionModels
from src.models.signals import SignalGenerator
from src.models.error_analysis import ErrorAnalyzer
from src.models.prediction import MLPredictor
from src.visualization.charts import StockChartBuilder
from src.visualization.advanced import AdvancedChartBuilder
from src.utils.helpers import (
    format_currency,
    calculate_change_percentage,
    format_large_number,
    get_trend_direction,
    calculate_volatility,
    calculate_support_resistance,
    compute_rsi,
    compute_macd,
    export_predictions_csv,
    export_report_pdf,
)


# Page Configuration
st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=config.PAGE_ICON,
    layout=config.LAYOUT,
    initial_sidebar_state="expanded",
)

# Professional Dark Theme CSS with Glassmorphism
st.markdown(
    """
    <style>
    :root {
        --primary: #00d4ff;
        --success: #2ca02c;
        --danger: #d62728;
        --warning: #ff7f0e;
        --dark: #0a0e27;
        --darker: #050811;
        --light: #e0e0e0;
    }
    
    * {
        color-scheme: dark;
    }
    
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 100%);
        color: #e0e0e0;
    }
    
    [data-testid="stHeader"] {
        background: transparent !important;
    }
    
    [data-testid="stToolbar"] {
        right: 2rem;
    }
    
    /* Metric Cards */
    [data-testid="stMetricValue"] {
        font-size: 32px;
        font-weight: bold;
        color: #00d4ff;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 14px;
        color: #b0b0b0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    [data-testid="stMetricContainer"] {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(44, 160, 44, 0.1) 100%);
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(0, 212, 255, 0.2);
        box-shadow: 0 8px 32px 0 rgba(0, 212, 255, 0.1);
        backdrop-filter: blur(10px);
    }
    
    /* Main Title */
    .main-title {
        text-align: center;
        font-size: 3.5em;
        font-weight: 800;
        background: linear-gradient(45deg, #00d4ff, #2ca02c, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 5px;
        text-shadow: 0 0 20px rgba(0, 212, 255, 0.3);
    }
    
    .subtitle {
        text-align: center;
        font-size: 1.3em;
        color: #b0b0b0;
        margin-bottom: 30px;
        letter-spacing: 1px;
    }
    
    /* Gradient Cards */
    .gradient-card {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.05) 0%, rgba(44, 160, 44, 0.05) 100%);
        border: 1px solid rgba(0, 212, 255, 0.2);
        box-shadow: 0 8px 32px 0 rgba(0, 212, 255, 0.1);
        backdrop-filter: blur(10px);
        margin: 15px 0;
    }
    
    .info-box {
        padding: 20px;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.05) 0%, rgba(255, 127, 14, 0.05) 100%);
        border: 1px solid rgba(0, 212, 255, 0.15);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        margin: 15px 0;
    }
    
    .signal-box {
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #00d4ff;
        background: rgba(0, 212, 255, 0.05);
        margin: 10px 0;
    }
    
    .buy-signal {
        border-left-color: #2ca02c;
        background: rgba(44, 160, 44, 0.05);
    }
    
    .sell-signal {
        border-left-color: #d62728;
        background: rgba(214, 39, 40, 0.05);
    }
    
    /* Charts Container */
    .chart-container {
        border-radius: 12px;
        background: rgba(26, 31, 58, 0.5);
        border: 1px solid rgba(0, 212, 255, 0.1);
        padding: 20px;
        margin: 20px 0;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    }
    
    /* Tabs */
    [role="tablist"] {
        border-bottom: 1px solid rgba(0, 212, 255, 0.2);
    }
    
    [role="tab"] {
        color: #b0b0b0;
        border-radius: 8px 8px 0 0;
        border: 1px solid transparent;
    }
    
    [role="tab"][aria-selected="true"] {
        color: #00d4ff;
        border-color: rgba(0, 212, 255, 0.3);
        background: rgba(0, 212, 255, 0.1);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1f3a 0%, #0a0e27 100%);
        border-right: 1px solid rgba(0, 212, 255, 0.1);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff 0%, #2ca02c 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 12px 24px;
        box-shadow: 0 4px 15px rgba(0, 212, 255, 0.3);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        box-shadow: 0 6px 25px rgba(0, 212, 255, 0.5);
        transform: translateY(-2px);
    }
    
    /* Selectbox and Inputs */
    .stSelectbox, .stSlider, .stNumberInput, .stTextInput {
        color: #e0e0e0;
    }
    
    /* Warnings and Alerts */
    .stWarning {
        background: rgba(255, 127, 14, 0.1);
        border: 1px solid #ff7f0e;
        border-radius: 10px;
    }
    
    .stSuccess {
        background: rgba(44, 160, 44, 0.1);
        border: 1px solid #2ca02c;
        border-radius: 10px;
    }
    
    .stError {
        background: rgba(214, 39, 40, 0.1);
        border: 1px solid #d62728;
        border-radius: 10px;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #1a1f3a;
    }
    
    ::-webkit-scrollbar-thumb {
        background: #00d4ff;
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #00ffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_data(symbol: str, period: str, interval: str):
    """Load stock data with error handling"""
    data = StockDataFetcher.fetch_stock_data(symbol, period, interval)
    if data.empty:
        st.error(f"❌ Unable to fetch data for {symbol}. Please check the symbol and try again.")
        return None
    return data


def display_stock_info(symbol: str):
    """Display stock information metrics"""
    info = StockDataFetcher.get_stock_info(symbol)
    
    if "error" in info:
        st.warning(f"⚠️ Could not load detailed info: {info['error']}")
        return
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🏢 Company", info.get("name", "N/A"))
    with col2:
        st.metric("🏭 Sector", info.get("sector", "N/A"))
    with col3:
        st.metric("🔧 Industry", info.get("industry", "N/A"))
    with col4:
        pe = info.get("pe_ratio", "N/A")
        pe_display = f"{pe:.2f}" if isinstance(pe, (int, float)) else pe
        st.metric("📊 P/E Ratio", pe_display)


def display_price_analytics(df: pd.DataFrame):
    """Display price analytics with gradient cards"""
    current_price = float(df["Close"].iloc[-1])
    prev_price = float(df["Close"].iloc[0])
    change = current_price - prev_price
    change_pct = calculate_change_percentage(prev_price, current_price)
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        delta_color = "inverse" if change < 0 else "normal"
        st.metric(
            "💰 Current Price",
            format_currency(current_price),
            f"{change_pct:+.2f}%",
            delta_color=delta_color,
        )
    
    with col2:
        st.metric("📈 High (Period)", format_currency(float(df["High"].max())))
    
    with col3:
        st.metric("📉 Low (Period)", format_currency(float(df["Low"].min())))
    
    with col4:
        volatility = calculate_volatility(df["Close"].values)
        st.metric("⚡ Volatility", f"{volatility:.2f}%")
    
    with col5:
        support, resistance = calculate_support_resistance(df["Close"].values)
        avg_price = (support + resistance) / 2
        st.metric("🎯 Mid Price", format_currency(avg_price))

def main():
    """Main Streamlit Application"""
    
    # Header
    st.markdown('<div class="main-title">📈 AI Stock Market Analyzer PRO</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Advanced Trend Analysis & Predictive Intelligence</div>', unsafe_allow_html=True)
    
    # Sidebar Configuration
    with st.sidebar:
        st.markdown("---")
        st.header("⚙️ Market Configuration")
        
        symbol = st.text_input("Stock Symbol", value=config.DEFAULT_STOCK_SYMBOL, placeholder="e.g., AAPL, GOOGL, MSFT").upper()
        
        col_period, col_interval = st.columns(2)
        with col_period:
            period = st.selectbox("📊 Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y"], index=3)
        
        with col_interval:
            interval = st.selectbox("⏱️ Interval", ["1d", "1wk", "1mo"], index=0)
        
        st.markdown("---")
        
        prediction_days = st.slider("🔮 Prediction Days", 7, 90, config.PREDICTION_DAYS, step=5)
        
        st.markdown("---")
        st.header("🤖 Model Selection")
        
        selected_models = st.multiselect(
            "Choose prediction models:",
            list(config.MODELS.values()),
            default=["linear", "poly_2", "spline", "ma_7", "ema"],
        )
        
        st.markdown("---")
        
        # Feature toggles
        st.header("🎨 Features")
        show_signals = st.checkbox("Buy/Sell Signals", value=True)
        show_error_analysis = st.checkbox("Error Analysis", value=True)
        show_candlestick = st.checkbox("Candlestick Chart", value=True)
        show_curve_fitting = st.checkbox("Curve Fitting", value=True)
    
    # Load data
    if symbol:
        with st.spinner(f"🔄 Loading data for {symbol}..."):
            data = load_data(symbol, period, interval)
        
        if data is not None:
            # Display stock info
            st.markdown("### 📋 Stock Information")
            display_stock_info(symbol)
            
            st.markdown("---")
            
            # Display price analytics
            st.markdown("### 💰 Price Analytics")
            display_price_analytics(data)
            
            st.markdown("---")
            
            # Prepare data
            prepared_data, prices = StockDataFetcher.prepare_data(data, "Close")
            
            # Create tabs for different views
            tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
                "📈 Technical Analysis",
                "🤖 Predictions",
                "🎯 Signals & Trends",
                "📊 Error Analysis",
                "🏆 Model Comparison",
                "🧠 ML Predictions",
                "🔗 Multi-Stock",
                "💾 Export"
            ])
            
            with tab1:
                st.markdown("### 📊 Technical Analysis")
                
                col_chart1, col_chart2 = st.columns([3, 1])
                
                with col_chart1:
                    # Candlestick chart if selected
                    if show_candlestick:
                        st.markdown("#### Candlestick Chart")
                        candlestick_chart = AdvancedChartBuilder.create_candlestick_chart(
                            data, title=f"{symbol} Candlestick Chart"
                        )
                        st.plotly_chart(candlestick_chart, use_container_width=True)
                    
                    # Price chart
                    price_chart = StockChartBuilder.create_price_chart(
                        data, title=f"{symbol} Price Trend", height=500
                    )
                    st.plotly_chart(price_chart, use_container_width=True)
                
                with col_chart2:
                    trend = get_trend_direction(data["Close"].values)
                    volatility = calculate_volatility(data["Close"].values)
                    support, resistance = calculate_support_resistance(data["Close"].values)
                    
                    st.markdown("#### 📍 Market Status")
                    st.info(
                        f"""
                        **Trend** {trend}
                        
                        **Volatility** {volatility:.2f}%
                        
                        **Support** {format_currency(support)}
                        
                        **Resistance** {format_currency(resistance)}
                        
                        **Data Points** {len(data)}
                        """
                    )
                
                # Moving Averages
                st.markdown("#### 📊 Moving Averages")
                ma_chart = StockChartBuilder.create_moving_averages_chart(
                    prepared_data, title="Moving Averages Analysis"
                )
                st.plotly_chart(ma_chart, use_container_width=True)
                
                # Volume Chart
                st.markdown("#### 📉 Trading Volume")
                volume_chart = StockChartBuilder.create_volume_chart(
                    data, title="Trading Volume"
                )
                st.plotly_chart(volume_chart, use_container_width=True)
            
            with tab2:
                st.markdown("### 🤖 Trend Predictions")
                
                if selected_models:
                    with st.spinner("🔄 Calculating predictions..."):
                        regression = RegressionModels(prices.values, data.index)
                        models_results = regression.calculate_all_models(prediction_days)
                        
                        # Filter by selected models
                        filtered_results = {k: v for k, v in models_results.items() if k in selected_models}
                        
                        # Curve fitting visualization
                        if show_curve_fitting and len(filtered_results) > 0:
                            st.markdown("#### 📐 Curve Fitting Comparison")
                            
                            # Prepare fitted curves for visualization
                            fitted_curves = {}
                            for model_key, (_, fitted, _) in filtered_results.items():
                                if len(fitted) == len(data.index):
                                    model_name = config.MODELS.get(model_key, model_key)
                                    fitted_curves[model_name] = fitted
                            
                            if fitted_curves:
                                curve_fitting_chart = AdvancedChartBuilder.create_curve_fitting_chart(
                                    data.index.tolist(),
                                    prices.values,
                                    fitted_curves,
                                )
                                st.plotly_chart(curve_fitting_chart, use_container_width=True)
                        
                        # Predictions by model
                        st.markdown("#### 📊 Model Predictions")
                        
                        prediction_tabs = st.tabs([f"📊 {config.MODELS.get(key, key).split('(')[0].strip()}" 
                                                   for key in filtered_results.keys()])
                        
                        for tab, (model_key, (predictions, fitted, r2)) in zip(prediction_tabs, filtered_results.items()):
                            with tab:
                                col_chart, col_stats = st.columns([3, 1])
                                
                                with col_chart:
                                    if len(predictions) > 0 and len(fitted) > 0:
                                        chart = StockChartBuilder.create_regression_chart(
                                            data.index,
                                            prices.values,
                                            predictions,
                                            fitted,
                                            model_name=config.MODELS.get(model_key, model_key),
                                        )
                                        st.plotly_chart(chart, use_container_width=True)
                                
                                with col_stats:
                                    st.markdown(f"**{config.MODELS.get(model_key, model_key)}**")
                                    st.metric("R² Score", f"{r2:.4f}")
                                    if len(predictions) > 0:
                                        st.metric("7-Day Avg", format_currency(np.mean(predictions[:7])))
                                        st.metric("Range", f"{format_currency(np.min(predictions))}\n-\n{format_currency(np.max(predictions))}")
                        
                        # Confidence intervals
                        st.markdown("#### 📊 Forecast with Confidence Intervals")
                        
                        best_model_key = max(filtered_results.items(), key=lambda x: x[1][2])[0]
                        best_predictions = filtered_results[best_model_key][0]
                        
                        if len(best_predictions) > 0:
                            residuals = prices.values[-len(best_predictions):] - best_predictions[:len(prices.values[-len(best_predictions):])]
                            lower_bound, upper_bound = ErrorAnalyzer.estimate_confidence_interval(
                                best_predictions, residuals
                            )
                            
                            forecast_chart = AdvancedChartBuilder.create_forecast_with_confidence(
                                data.index.tolist(),
                                prices.values,
                                best_predictions,
                                lower_bound,
                                upper_bound,
                            )
                            st.plotly_chart(forecast_chart, use_container_width=True)
            
            with tab3:
                st.markdown("### 🎯 Buy/Sell Signals & Trends")
                
                if show_signals:
                    with st.spinner("🔄 Generating signals..."):
                        signal_gen = SignalGenerator(prepared_data, prices.values)
                        
                        # Get all signals
                        all_signals = signal_gen.get_all_signals()
                        
                        # Display signals
                        st.markdown("#### 📡 Trading Signals")
                        
                        signal_tabs = st.tabs(list(all_signals.keys()))
                        
                        for sig_tab, (strategy_name, (buy_sig, sell_sig)) in zip(signal_tabs, all_signals.items()):
                            with sig_tab:
                                col1, col2 = st.columns([3, 1])
                                
                                with col1:
                                    # Create signals chart
                                    signals_chart = AdvancedChartBuilder.create_signals_chart(
                                        prepared_data.index.tolist(),
                                        prices.values,
                                        buy_sig,
                                        sell_sig,
                                        title=f"{strategy_name} - Buy/Sell Signals",
                                    )
                                    st.plotly_chart(signals_chart, use_container_width=True)
                                
                                with col2:
                                    buy_count = int(buy_sig.sum())
                                    sell_count = int(sell_sig.sum())
                                    
                                    st.markdown(f"**{strategy_name}**")
                                    st.metric("Buy Signals", buy_count)
                                    st.metric("Sell Signals", sell_count)
                                    
                                    if buy_count > 0:
                                        st.success("✅ Buy opportunities detected!")
                                    if sell_count > 0:
                                        st.warning("⚠️ Sell signals detected!")
                        
                        # Consensus signals
                        st.markdown("#### 🔄 Consensus Signals (Multi-Strategy)")
                        
                        consensus_buy, consensus_sell = signal_gen.consensus_signals(threshold=0.5)
                        
                        consensus_chart = AdvancedChartBuilder.create_signals_chart(
                            prepared_data.index.tolist(),
                            prices.values,
                            consensus_buy,
                            consensus_sell,
                            title="Consensus Buy/Sell Signals (≥50% agreement)",
                        )
                        st.plotly_chart(consensus_chart, use_container_width=True)
                        
                        # Latest signals
                        st.markdown("#### 🚨 Latest Signals")
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            latest_buys = int(consensus_buy.tail(10).sum())
                            st.markdown(
                                f'<div class="signal-box buy-signal">🟢 <b>Buy Signals (Last 10)</b><br>{latest_buys}</div>',
                                unsafe_allow_html=True
                            )
                        
                        with col2:
                            latest_sells = int(consensus_sell.tail(10).sum())
                            st.markdown(
                                f'<div class="signal-box sell-signal">🔴 <b>Sell Signals (Last 10)</b><br>{latest_sells}</div>',
                                unsafe_allow_html=True
                            )
                        
                        with col3:
                            trend = get_trend_direction(prices.values)
                            st.markdown(
                                f'<div class="signal-box">{trend}<br><b>Current Trend</b></div>',
                                unsafe_allow_html=True
                            )
            
            with tab4:
                st.markdown("### 📊 Error Analysis & Model Diagnostics")
                
                if show_error_analysis and selected_models:
                    with st.spinner("🔄 Analyzing errors..."):
                        regression = RegressionModels(prices.values, data.index)
                        models_results = regression.calculate_all_models(prediction_days)
                        filtered_results = {k: v for k, v in models_results.items() if k in selected_models}
                        
                        # Calculate errors for best model
                        best_model_key = max(filtered_results.items(), key=lambda x: x[1][2])[0]
                        best_predictions = filtered_results[best_model_key][0]
                        
                        # Compare predictions with last known prices
                        if len(best_predictions) > 0:
                            # Use recent historical data
                            historical_for_eval = prices.values[-len(best_predictions):]
                            
                            # Error distribution
                            st.markdown("#### 📈 Error Distribution")
                            errors = historical_for_eval - best_predictions[:len(historical_for_eval)]
                            error_dist_chart = AdvancedChartBuilder.create_error_distribution_chart(errors)
                            st.plotly_chart(error_dist_chart, use_container_width=True)
                            
                            # Residuals over time
                            st.markdown("#### ⏱️ Residuals Over Time")
                            residuals_chart = AdvancedChartBuilder.create_residual_chart(
                                data.index[-(len(errors)):].tolist(),
                                errors,
                            )
                            st.plotly_chart(residuals_chart, use_container_width=True)
                            
                            # Comprehensive error dashboard
                            st.markdown("#### 🔍 Detailed Error Analysis")
                            error_dashboard = AdvancedChartBuilder.create_error_analysis_dashboard(
                                historical_for_eval,
                                best_predictions[:len(historical_for_eval)],
                                errors,
                            )
                            st.plotly_chart(error_dashboard, use_container_width=True)
                            
                            # Statistics
                            st.markdown("#### 📊 Error Metrics")
                            error_stats = ErrorAnalyzer.analyze_residuals(
                                historical_for_eval,
                                best_predictions[:len(historical_for_eval)]
                            )
                            
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Mean Error", f"{error_stats['Mean Residual']:.4f}")
                            with col2:
                                st.metric("Std Dev Error", f"{error_stats['Std Residual']:.4f}")
                            with col3:
                                st.metric("Max Error", f"{error_stats['Max Residual']:.4f}")
                            with col4:
                                st.metric("Min Error", f"{error_stats['Min Residual']:.4f}")
            
            with tab5:
                st.markdown("### 🏆 Model Performance Comparison")
                
                if selected_models:
                    with st.spinner("🔄 Comparing models..."):
                        regression = RegressionModels(prices.values, data.index)
                        models_results = regression.calculate_all_models(prediction_days)
                        filtered_results = {k: v for k, v in models_results.items() if k in selected_models}
                        
                        # Model Performance Comparison
                        st.markdown("#### 📊 Accuracy Metrics")
                        r2_scores = {config.MODELS.get(k, k): v[2] for k, v in filtered_results.items()}
                        performance_chart = StockChartBuilder.create_performance_metrics_chart(r2_scores)
                        st.plotly_chart(performance_chart, use_container_width=True)
                        
                        # Detailed comparison
                        st.markdown("#### 📈 All Predictions Comparison")
                        comparison_chart = StockChartBuilder.create_comparison_chart(
                            data.index, prices.values, filtered_results
                        )
                        st.plotly_chart(comparison_chart, use_container_width=True)
                        
                        # Accuracy metrics table
                        st.markdown("#### 🎯 Detailed Metrics")
                        
                        metrics_data = {}
                        for model_key, (predictions, fitted, r2) in filtered_results.items():
                            if len(fitted) > 0:
                                metrics_data[config.MODELS.get(model_key, model_key)] = {
                                    "R² Score": f"{r2:.4f}",
                                    "Prediction Avg": format_currency(np.mean(predictions)) if len(predictions) > 0 else "N/A",
                                }
                        
                        metrics_df = pd.DataFrame(metrics_data).T
                        st.dataframe(metrics_df, use_container_width=True)
                        
                        # Best model highlight
                        st.markdown("#### 🌟 Best Performing Model")
                        
                        best_model_key = max(filtered_results.items(), key=lambda x: x[1][2])[0]
                        best_r2 = filtered_results[best_model_key][2]
                        best_model_name = config.MODELS.get(best_model_key, best_model_key)
                        
                        st.success(f"🏆 {best_model_name} (R² = {best_r2:.4f})")
            
            # Key Insights Section
            st.markdown("---")
            st.markdown("### 💡 Key Market Insights")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("#### 📊 Price Summary")
                st.info(
                    f"""
                    **Latest Price** {format_currency(data['Close'].iloc[-1])}
                    
                    **Period High** {format_currency(data['High'].max())}
                    
                    **Period Low** {format_currency(data['Low'].min())}
                    """
                )
            
            with col2:
                volatility = calculate_volatility(data["Close"].values)
                trend_direction = get_trend_direction(data["Close"].values)
                
                st.markdown("#### ⚡ Market Conditions")
                st.info(
                    f"""
                    **Volatility** {volatility:.2f}%
                    
                    **Trend** {trend_direction}
                    
                    **Avg Volume** {format_large_number(data['Volume'].mean())}
                    """
                )
            
            with col3:
                support, resistance = calculate_support_resistance(data["Close"].values)
                current = data['Close'].iloc[-1]
                dist_to_support = ((current - support) / support) * 100
                dist_to_resistance = ((resistance - current) / current) * 100
                
                st.markdown("#### 🎯 Levels")
                st.info(
                    f"""
                    **Support** {format_currency(support)}
                    ({dist_to_support:.1f}% below)
                    
                    **Resistance** {format_currency(resistance)}
                    ({dist_to_resistance:.1f}% above)
                    """
                )
            
            with tab6:
                st.markdown("### 🧠 Machine Learning Predictions")
                
                with st.spinner("🔄 Training ML models..."):
                    ml_predictor = MLPredictor(prices.values, lookback=20)
                    scores = ml_predictor.train_ensemble()
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Random Forest", f"{scores.get('Random Forest', 0):.3f}")
                    with col2:
                        st.metric("Gradient Boost", f"{scores.get('Gradient Boosting', 0):.3f}")
                    with col3:
                        st.metric("SVM", f"{scores.get('SVM', 0):.3f}")
                    with col4:
                        st.metric("Neural Net", f"{scores.get('Neural Network', 0):.3f}")
                    
                    st.markdown("---")
                    
                    ensemble_preds, rf_preds, gb_preds, svm_preds = ml_predictor.predict(prediction_days)
                    confidence = ml_predictor.calculate_prediction_confidence(ensemble_preds)
                    explanation = ml_predictor.get_prediction_explanation(ensemble_preds)
                    
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        # ML prediction chart
                        future_dates = pd.date_range(start=data.index[-1], periods=len(ensemble_preds)+1, freq='D')[1:]
                        
                        fig_ml = go.Figure()
                        fig_ml.add_trace(go.Scatter(x=data.index, y=prices.values, mode='lines', name='Historical', line=dict(color='#1f77b4')))
                        fig_ml.add_trace(go.Scatter(x=list(future_dates), y=ensemble_preds, mode='lines', name='ML Ensemble', line=dict(color='#2ca02c', dash='dash')))
                        fig_ml.add_trace(go.Scatter(x=list(future_dates), y=rf_preds, mode='lines', name='RF', line=dict(color='#ff7f0e', width=1), opacity=0.5))
                        fig_ml.add_trace(go.Scatter(x=list(future_dates), y=gb_preds, mode='lines', name='GB', line=dict(color='#d62728', width=1), opacity=0.5))
                        fig_ml.update_layout(template='plotly_dark', title='ML Ensemble Prediction', hovermode='x unified')
                        st.plotly_chart(fig_ml, use_container_width=True)
                    
                    with col2:
                        st.markdown(f"**Confidence**: {confidence:.1f}%")
                        st.info(
                            f"""
                            **Trend**: {explanation.get('trend', 'N/A')}
                            
                            **Outlook**: {explanation.get('outlook', 'N/A')}
                            
                            **Movement**: {explanation.get('price_movement', 'N/A')}
                            
                            **Predicted High**: {explanation.get('predicted_high', 'N/A')}
                            
                            **Predicted Low**: {explanation.get('predicted_low', 'N/A')}
                            """
                        )
            
            with tab7:
                st.markdown("### 🔗 Multi-Stock Comparison & Correlation")
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    comparison_symbols = st.multiselect(
                        "Select stocks to compare (including current):",
                        ["AAPL", "GOOGL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "JPM"],
                        default=[symbol, "AAPL"]
                    )
                
                with col2:
                    comparison_period = st.selectbox("Comparison Period:", ["3mo", "6mo", "1y", "2y"], index=2)
                
                if comparison_symbols and len(comparison_symbols) > 1:
                    with st.spinner(f"Loading {len(comparison_symbols)} stocks..."):
                        data_loader = MultiStockDataLoader()
                        
                        # Multi-stock comparison
                        st.markdown("#### 📈 Price Comparison (Normalized to 100)")
                        norm_prices = data_loader.get_normalized_prices(comparison_symbols, period=comparison_period)
                        
                        if norm_prices is not None:
                            fig_comp = AdvancedChartBuilder.create_multi_stock_comparison(norm_prices)
                            st.plotly_chart(fig_comp, use_container_width=True)
                        
                        # Correlation heatmap
                        st.markdown("#### 🔗 Correlation Matrix")
                        corr_matrix = data_loader.get_correlation_matrix(comparison_symbols, period=comparison_period)
                        
                        if corr_matrix is not None:
                            fig_corr = AdvancedChartBuilder.create_correlation_heatmap(pd.DataFrame({
                                s: data_loader.fetch_single_stock(s, comparison_period)['Close'] if data_loader.fetch_single_stock(s, comparison_period) is not None else []
                                for s in comparison_symbols
                            }))
                            st.plotly_chart(fig_corr, use_container_width=True)
                        
                        # Performance stats
                        st.markdown("#### 📊 Performance Statistics")
                        perf_stats = data_loader.get_performance_stats(comparison_symbols, period=comparison_period)
                        
                        stats_df = pd.DataFrame(perf_stats).T
                        st.dataframe(stats_df, use_container_width=True)
            
            with tab8:
                st.markdown("### 💾 Export & Download Data")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown("#### 📥 Technical Indicators")
                    
                    # RSI
                    st.markdown("**RSI (14)**")
                    rsi_vals = compute_rsi(prices.values, window=14)
                    fig_rsi = AdvancedChartBuilder.create_rsi_chart(data.index.tolist(), prices.values)
                    st.plotly_chart(fig_rsi, use_container_width=True)
                    
                    # MACD
                    st.markdown("**MACD (12,26,9)**")
                    fig_macd = AdvancedChartBuilder.create_macd_chart(data.index.tolist(), prices.values)
                    st.plotly_chart(fig_macd, use_container_width=True)
                
                with col2:
                    st.markdown("#### 📊 Download Reports")
                    
                    # Prepare export data
                    export_df = pd.DataFrame({
                        'Date': data.index,
                        'Open': data['Open'],
                        'High': data['High'],
                        'Low': data['Low'],
                        'Close': data['Close'],
                        'Volume': data['Volume'],
                        'RSI': rsi_vals,
                    })
                    
                    # CSV Download
                    csv_data = export_predictions_csv(export_df)
                    st.download_button(
                        label="📥 Download CSV",
                        data=csv_data,
                        file_name=f"{symbol}_analysis_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv"
                    )
                    
                    st.markdown("---")
                    
                    # Summary Report
                    st.markdown("#### 📋 Summary Report")
                    current_price = data['Close'].iloc[-1]
                    report_text = f"""
                    Stock Analysis Report - {symbol}
                    Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    
                    Current Price: ${current_price:.2f}
                    Period: {period}
                    High: ${data['High'].max():.2f}
                    Low: ${data['Low'].min():.2f}
                    
                    Volatility: {calculate_volatility(prices.values):.2f}%
                    Trend: {get_trend_direction(prices.values)}
                    
                    RSI (14): {rsi_vals[-1]:.2f}
                    
                    Models Analyzed: {len(selected_models)}
                    """
                    
                    st.text(report_text)
                    st.download_button(
                        label="📄 Download Report",
                        data=report_text.encode(),
                        file_name=f"{symbol}_report_{datetime.now().strftime('%Y%m%d')}.txt",
                        mime="text/plain"
                    )
                
                with col3:
                    st.markdown("#### 📈 Chart Export")
                    st.info("Use your browser's screenshot tool or Plotly's download button on each chart to save visualizations.")
            
if __name__ == "__main__":
    main()
