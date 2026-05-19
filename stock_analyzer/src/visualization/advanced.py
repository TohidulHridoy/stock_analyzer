"""Advanced visualizations for professional financial charting"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict
import matplotlib.pyplot as plt
import seaborn as sns
from src import config
from src.utils.helpers import compute_rsi, compute_macd


class AdvancedChartBuilder:
    """Build professional financial visualizations"""

    @staticmethod
    def create_candlestick_chart(
        df: pd.DataFrame, title: str = "Candlestick Chart", height: int = 600
    ) -> go.Figure:
        """
        Create professional candlestick chart with volume
        
        Args:
            df: DataFrame with OHLCV data
            title: Chart title
            height: Chart height
            
        Returns:
            Plotly figure with candlestick and volume
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
            row_heights=[0.7, 0.3],
            specs=[[{"secondary_y": False}], [{"secondary_y": False}]],
        )

        # Candlestick chart
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="OHLC",
                increasing_line_color=config.COLOR_UPTREND if hasattr(config, 'COLOR_UPTREND') else "#2ca02c",
                decreasing_line_color=config.COLOR_DOWNTREND if hasattr(config, 'COLOR_DOWNTREND') else "#d62728",
            ),
            row=1, col=1,
        )

        # Volume bars with color
        colors = [
            config.COLOR_UPTREND if close >= open_val else config.COLOR_DOWNTREND
            for close, open_val in zip(df["Close"], df["Open"])
        ] if hasattr(config, 'COLOR_UPTREND') else ["#2ca02c" if close >= open_val else "#d62728" 
                                                      for close, open_val in zip(df["Close"], df["Open"])]

        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["Volume"],
                marker_color=colors,
                name="Volume",
                showlegend=False,
            ),
            row=2, col=1,
        )

        fig.update_yaxes(title_text="Price", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)

        fig.update_layout(
            title=title,
            yaxis_title="Price",
            xaxis_title="Date",
            template="plotly_dark",
            hovermode="x unified",
            height=height,
            margin=dict(l=0, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_curve_fitting_chart(
        dates: list,
        prices: np.ndarray,
        fitted_curves: Dict[str, np.ndarray],
        title: str = "Curve Fitting Analysis",
        height: int = 600,
    ) -> go.Figure:
        """
        Create curve fitting visualization comparing multiple techniques
        
        Args:
            dates: List of dates
            prices: Historical prices
            fitted_curves: Dictionary of fit_name -> fitted_values
            title: Chart title
            height: Chart height
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()

        # Original data
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=prices,
                mode="markers",
                name="Actual Prices",
                marker=dict(size=5, color=config.COLOR_PRICE, opacity=0.7),
            )
        )

        # Fitted curves
        colors_cycle = [
            "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", 
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"
        ]

        for idx, (fit_name, fit_values) in enumerate(fitted_curves.items()):
            if len(fit_values) == len(dates):
                fig.add_trace(
                    go.Scatter(
                        x=dates,
                        y=fit_values,
                        mode="lines",
                        name=fit_name,
                        line=dict(width=2, color=colors_cycle[idx % len(colors_cycle)]),
                    )
                )

        fig.update_layout(
            title=title,
            yaxis_title="Price",
            xaxis_title="Date",
            template="plotly_dark",
            hovermode="x unified",
            height=height,
            margin=dict(l=0, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_signals_chart(
        dates: list,
        prices: np.ndarray,
        buy_signals: pd.Series,
        sell_signals: pd.Series,
        title: str = "Buy/Sell Signals",
        height: int = 600,
    ) -> go.Figure:
        """
        Create chart with buy/sell signal markers
        
        Args:
            dates: List of dates
            prices: Historical prices
            buy_signals: Series with buy signal locations
            sell_signals: Series with sell signal locations
            title: Chart title
            height: Chart height
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()

        # Price line
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=prices,
                mode="lines",
                name="Price",
                line=dict(color=config.COLOR_PRICE, width=2),
            )
        )

        # Buy signals
        buy_x = [dates[i] for i in range(len(buy_signals)) if buy_signals.iloc[i] > 0]
        buy_y = [prices[i] for i in range(len(buy_signals)) if buy_signals.iloc[i] > 0]
        
        if buy_x:
            fig.add_trace(
                go.Scatter(
                    x=buy_x,
                    y=buy_y,
                    mode="markers",
                    name="Buy Signal",
                    marker=dict(
                        size=12,
                        color="#2ca02c",
                        symbol="triangle-up",
                        line=dict(width=2, color="white"),
                    ),
                )
            )

        # Sell signals
        sell_x = [dates[i] for i in range(len(sell_signals)) if sell_signals.iloc[i] > 0]
        sell_y = [prices[i] for i in range(len(sell_signals)) if sell_signals.iloc[i] > 0]
        
        if sell_x:
            fig.add_trace(
                go.Scatter(
                    x=sell_x,
                    y=sell_y,
                    mode="markers",
                    name="Sell Signal",
                    marker=dict(
                        size=12,
                        color="#d62728",
                        symbol="triangle-down",
                        line=dict(width=2, color="white"),
                    ),
                )
            )

        fig.update_layout(
            title=title,
            yaxis_title="Price",
            xaxis_title="Date",
            template="plotly_dark",
            hovermode="x unified",
            height=height,
            margin=dict(l=0, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_error_distribution_chart(
        errors: np.ndarray,
        title: str = "Prediction Error Distribution",
        height: int = 500,
    ) -> go.Figure:
        """
        Create error distribution histogram
        
        Args:
            errors: Array of prediction errors
            title: Chart title
            height: Chart height
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()

        fig.add_trace(
            go.Histogram(
                x=errors,
                nbinsx=50,
                name="Error Distribution",
                marker_color="#1f77b4",
                opacity=0.7,
            )
        )

        # Add mean line
        mean_error = np.mean(errors)
        fig.add_vline(
            x=mean_error,
            line_dash="dash",
            line_color="#ff7f0e",
            annotation_text=f"Mean: {mean_error:.2f}",
            annotation_position="top right",
        )

        fig.update_layout(
            title=title,
            xaxis_title="Prediction Error",
            yaxis_title="Frequency",
            template="plotly_dark",
            height=height,
            margin=dict(l=0, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_residual_chart(
        dates: list,
        residuals: np.ndarray,
        title: str = "Prediction Residuals",
        height: int = 400,
    ) -> go.Figure:
        """
        Create residual plot
        
        Args:
            dates: List of dates
            residuals: Array of residuals
            title: Chart title
            height: Chart height
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()

        # Residuals
        colors = ["#2ca02c" if r >= 0 else "#d62728" for r in residuals]
        
        fig.add_trace(
            go.Bar(
                x=dates[:len(residuals)],
                y=residuals,
                marker_color=colors,
                name="Residuals",
                showlegend=False,
            )
        )

        # Zero line
        fig.add_hline(y=0, line_dash="dash", line_color="white", opacity=0.5)

        fig.update_layout(
            title=title,
            yaxis_title="Residual Value",
            xaxis_title="Date",
            template="plotly_dark",
            height=height,
            margin=dict(l=0, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_forecast_with_confidence(
        dates: list,
        historical_prices: np.ndarray,
        predicted_prices: np.ndarray,
        lower_bound: np.ndarray,
        upper_bound: np.ndarray,
        title: str = "Forecast with Confidence Interval",
        height: int = 600,
    ) -> go.Figure:
        """
        Create forecast chart with confidence intervals
        
        Args:
            dates: List of historical dates
            historical_prices: Historical price data
            predicted_prices: Predicted prices
            lower_bound: Lower confidence bound
            upper_bound: Upper confidence bound
            title: Chart title
            height: Chart height
            
        Returns:
            Plotly figure
        """
        future_dates = pd.date_range(
            start=dates[-1], periods=len(predicted_prices) + 1, freq="D"
        )[1:]

        fig = go.Figure()

        # Historical data
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=historical_prices,
                mode="lines",
                name="Historical",
                line=dict(color=config.COLOR_PRICE, width=2),
            )
        )

        # Confidence interval (filled area)
        fig.add_trace(
            go.Scatter(
                x=list(future_dates) + list(reversed(future_dates)),
                y=list(upper_bound) + list(reversed(lower_bound)),
                fill="toself",
                fillcolor="rgba(31, 119, 180, 0.2)",
                line=dict(color="rgba(255,255,255,0)"),
                showlegend=False,
                name="Confidence Interval",
            )
        )

        # Prediction
        fig.add_trace(
            go.Scatter(
                x=list(dates[-1:]) + list(future_dates),
                y=list(historical_prices[-1:]) + list(predicted_prices),
                mode="lines",
                name="Forecast",
                line=dict(color=config.COLOR_PREDICTION, width=2),
            )
        )

        fig.update_layout(
            title=title,
            yaxis_title="Price",
            xaxis_title="Date",
            template="plotly_dark",
            hovermode="x unified",
            height=height,
            margin=dict(l=0, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_model_accuracy_heatmap(
        comparison_df: pd.DataFrame,
        title: str = "Model Accuracy Comparison",
        height: int = 500,
    ) -> go.Figure:
        """
        Create heatmap of model metrics
        
        Args:
            comparison_df: DataFrame with model metrics
            title: Chart title
            height: Chart height
            
        Returns:
            Plotly figure
        """
        # Normalize metrics for better visualization
        normalized_df = comparison_df.copy()
        for col in normalized_df.columns:
            max_val = normalized_df[col].max()
            min_val = normalized_df[col].min()
            if max_val != min_val:
                normalized_df[col] = (normalized_df[col] - min_val) / (max_val - min_val)

        fig = go.Figure(
            data=go.Heatmap(
                z=normalized_df.values,
                x=normalized_df.columns,
                y=normalized_df.index,
                colorscale="Viridis",
                text=comparison_df.values,
                texttemplate="%.3f",
                textfont={"size": 10},
            )
        )

        fig.update_layout(
            title=title,
            height=height,
            template="plotly_dark",
            margin=dict(l=100, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_correlation_heatmap(
        price_df: pd.DataFrame,
        title: str = "Correlation Heatmap",
        height: int = 600,
    ) -> go.Figure:
        """
        Create a correlation heatmap for multiple stocks' returns

        Args:
            price_df: DataFrame with columns per ticker containing Close prices
        """
        returns = price_df.pct_change().dropna()
        corr = returns.corr()

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, cmap='vlag', center=0, ax=ax, fmt='.2f')
        plt.title(title)

        # Convert to plotly image for consistent dark theme
        plotly_fig = px.imshow(corr.values, x=corr.columns, y=corr.index, color_continuous_scale='RdYlBu', zmin=-1, zmax=1)
        plotly_fig.update_layout(template='plotly_dark', title=title, height=height)
        return plotly_fig

    @staticmethod
    def create_multi_stock_comparison(
        price_df: pd.DataFrame,
        title: str = 'Multi-Stock Comparison',
        height: int = 600,
    ) -> go.Figure:
        """
        Compare multiple stocks on a single interactive chart (normalized)
        """
        # Normalize prices to start at 100 for comparison
        norm = price_df / price_df.iloc[0] * 100

        fig = go.Figure()
        for col in norm.columns:
            fig.add_trace(
                go.Scatter(
                    x=norm.index,
                    y=norm[col],
                    mode='lines',
                    name=col,
                    hovertemplate='%{y:.2f}<extra>' + col + '</extra>'
                )
            )

        fig.update_layout(title=title, template='plotly_dark', hovermode='x unified', height=height)
        return fig

    @staticmethod
    def create_rsi_chart(
        dates: list,
        prices: np.ndarray,
        window: int = 14,
        title: str = 'RSI (14)') -> go.Figure:
        """
        RSI indicator chart under price series
        """
        rsi = compute_rsi(prices, window=window)

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05)

        fig.add_trace(go.Scatter(x=dates, y=prices, mode='lines', name='Price', line=dict(color=config.COLOR_PRICE)), row=1, col=1)

        fig.add_trace(go.Scatter(x=dates, y=rsi, mode='lines', name=f'RSI({window})', line=dict(color='#9467bd')), row=2, col=1)
        fig.add_hline(y=70, line_dash='dash', line_color='red', row=2, col=1)
        fig.add_hline(y=30, line_dash='dash', line_color='green', row=2, col=1)

        fig.update_yaxes(title_text='Price', row=1, col=1)
        fig.update_yaxes(title_text='RSI', row=2, col=1)
        fig.update_layout(title=title, template='plotly_dark', hovermode='x unified')
        return fig

    @staticmethod
    def create_macd_chart(
        dates: list,
        prices: np.ndarray,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
        title: str = 'MACD') -> go.Figure:
        """
        MACD indicator chart below price series
        """
        macd_line, signal_line, hist = compute_macd(prices, fast=fast, slow=slow, signal=signal)

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05)
        fig.add_trace(go.Scatter(x=dates, y=prices, mode='lines', name='Price', line=dict(color=config.COLOR_PRICE)), row=1, col=1)

        fig.add_trace(go.Scatter(x=dates, y=macd_line, mode='lines', name='MACD', line=dict(color='#00d4ff')), row=2, col=1)
        fig.add_trace(go.Scatter(x=dates, y=signal_line, mode='lines', name='Signal', line=dict(color='#ff7f0e')), row=2, col=1)
        fig.add_trace(go.Bar(x=dates, y=hist, name='Histogram', marker_color=['#2ca02c' if h >= 0 else '#d62728' for h in hist]), row=2, col=1)

        fig.update_yaxes(title_text='Price', row=1, col=1)
        fig.update_yaxes(title_text='MACD', row=2, col=1)
        fig.update_layout(title=title, template='plotly_dark', hovermode='x unified')
        return fig

    @staticmethod
    def create_algorithm_comparison_radar(
        comparison_df: pd.DataFrame,
        title: str = "Algorithm Performance Metrics",
    ) -> go.Figure:
        """
        Create radar chart comparing algorithms
        
        Args:
            comparison_df: DataFrame with metrics
            title: Chart title
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()

        # Use R² and inverse of RMSE for positive metrics
        for model in comparison_df.index:
            metrics_values = comparison_df.loc[model].copy()
            
            # Normalize metrics to [0, 100] scale
            r2 = max(0, min(100, (metrics_values.get("R²", 0) + 1) * 50))
            rmse_inv = max(0, 100 - min(100, metrics_values.get("RMSE", 0) * 10))
            dir_acc = metrics_values.get("Direction Accuracy", 50)
            
            fig.add_trace(
                go.Scatterpolar(
                    r=[r2, rmse_inv, dir_acc],
                    theta=["R² Score", "Accuracy (Inv RMSE)", "Direction Accuracy"],
                    fill="toself",
                    name=model,
                )
            )

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            title=title,
            template="plotly_dark",
            height=500,
        )

        return fig

    @staticmethod
    def create_error_analysis_dashboard(
        actual: np.ndarray,
        predicted: np.ndarray,
        residuals: np.ndarray,
    ):
        """
        Create comprehensive error analysis dashboard
        
        Args:
            actual: Actual values
            predicted: Predicted values
            residuals: Residual values
            
        Returns:
            Plotly subplots figure
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=("Actual vs Predicted", "Error Distribution", 
                          "Residuals Over Time", "Q-Q Plot"),
            specs=[[{"type": "scatter"}, {"type": "histogram"}],
                   [{"type": "bar"}, {"type": "scatter"}]],
        )

        # Actual vs Predicted
        fig.add_trace(
            go.Scatter(
                x=actual,
                y=predicted,
                mode="markers",
                name="Predictions",
                marker=dict(color="#1f77b4", size=5),
            ),
            row=1, col=1,
        )
        
        # Perfect fit line
        min_val = min(min(actual), min(predicted))
        max_val = max(max(actual), max(predicted))
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="Perfect Fit",
                line=dict(color="#ff7f0e", dash="dash"),
                showlegend=False,
            ),
            row=1, col=1,
        )

        # Error Distribution
        fig.add_trace(
            go.Histogram(
                x=residuals - np.mean(residuals),
                nbinsx=30,
                name="Errors",
                marker_color="#d62728",
                showlegend=False,
            ),
            row=1, col=2,
        )

        # Residuals
        fig.add_trace(
            go.Bar(
                y=residuals,
                marker_color=["#2ca02c" if r >= 0 else "#d62728" for r in residuals],
                showlegend=False,
            ),
            row=2, col=1,
        )

        # Q-Q Plot
        from scipy import stats
        theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(residuals)))
        sample_quantiles = np.sort(residuals)
        
        fig.add_trace(
            go.Scatter(
                x=theoretical_quantiles,
                y=sample_quantiles,
                mode="markers",
                marker=dict(color="#9467bd", size=6),
                showlegend=False,
            ),
            row=2, col=2,
        )

        fig.update_xaxes(title_text="Actual", row=1, col=1)
        fig.update_yaxes(title_text="Predicted", row=1, col=1)
        fig.update_xaxes(title_text="Error", row=1, col=2)
        fig.update_yaxes(title_text="Frequency", row=1, col=2)
        fig.update_yaxes(title_text="Residual", row=2, col=1)
        fig.update_xaxes(title_text="Theoretical Quantiles", row=2, col=2)
        fig.update_yaxes(title_text="Sample Quantiles", row=2, col=2)

        fig.update_layout(
            template="plotly_dark",
            height=700,
            showlegend=True,
            margin=dict(l=0, r=0, t=60, b=0),
        )

        return fig
