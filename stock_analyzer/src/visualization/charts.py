"""Interactive chart creation using Plotly"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src import config


class StockChartBuilder:
    """Build interactive and animated stock market charts"""

    @staticmethod
    def create_price_chart(
        df: pd.DataFrame,
        title: str = "Stock Price Trend",
        height: int = 500,
    ) -> go.Figure:
        """
        Create basic stock price chart
        
        Args:
            df: DataFrame with OHLCV data
            title: Chart title
            height: Chart height
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()

        # Add candlestick or line chart
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"],
                mode="lines",
                name="Close Price",
                line=dict(color=config.COLOR_PRICE, width=2),
                fill="tozeroy",
                fillcolor="rgba(31, 119, 180, 0.1)",
            )
        )

        fig.update_layout(
            title=title,
            yaxis_title="Price",
            xaxis_title="Date",
            hovermode="x unified",
            height=height,
            template="plotly_dark",
            margin=dict(l=0, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_regression_chart(
        dates: list,
        prices: np.ndarray,
        predictions: np.ndarray,
        fitted_line: np.ndarray,
        title: str = "Trend Analysis",
        model_name: str = "Linear Regression",
        height: int = 500,
    ) -> go.Figure:
        """
        Create chart with regression predictions
        
        Args:
            dates: List of historical dates
            prices: Historical prices
            predictions: Predicted prices
            fitted_line: Fitted trend line
            title: Chart title
            model_name: Name of the model
            height: Chart height
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()

        # Historical prices
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=prices,
                mode="lines",
                name="Historical Price",
                line=dict(color=config.COLOR_PRICE, width=2),
            )
        )

        # Fitted line
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=fitted_line,
                mode="lines",
                name="Trend Line",
                line=dict(color=config.COLOR_TREND, width=2, dash="dash"),
            )
        )

        # Predictions
        future_dates = pd.date_range(start=dates[-1], periods=len(predictions) + 1, freq="D")[
            1:
        ]
        fig.add_trace(
            go.Scatter(
                x=list(dates[-1:]) + list(future_dates),
                y=list(prices[-1:]) + list(predictions),
                mode="lines",
                name="Prediction",
                line=dict(color=config.COLOR_PREDICTION, width=2, dash="dot"),
            )
        )

        fig.update_layout(
            title=f"{title} - {model_name}",
            yaxis_title="Price",
            xaxis_title="Date",
            hovermode="x unified",
            height=height,
            template="plotly_dark",
            margin=dict(l=0, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_moving_averages_chart(
        df: pd.DataFrame,
        title: str = "Moving Averages",
        height: int = 500,
    ) -> go.Figure:
        """
        Create chart with moving averages
        
        Args:
            df: DataFrame with Close price and MA columns
            title: Chart title
            height: Chart height
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"],
                mode="lines",
                name="Close Price",
                line=dict(color=config.COLOR_PRICE, width=2),
            )
        )

        if "MA_7" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["MA_7"],
                    mode="lines",
                    name="MA 7-day",
                    line=dict(color="#1f77b4", width=1),
                )
            )

        if "MA_14" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["MA_14"],
                    mode="lines",
                    name="MA 14-day",
                    line=dict(color="#ff7f0e", width=1),
                )
            )

        if "MA_30" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["MA_30"],
                    mode="lines",
                    name="MA 30-day",
                    line=dict(color="#2ca02c", width=1),
                )
            )

        if "EMA" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df["EMA"],
                    mode="lines",
                    name="EMA 12",
                    line=dict(color=config.COLOR_EMA, width=1, dash="dash"),
                )
            )

        fig.update_layout(
            title=title,
            yaxis_title="Price",
            xaxis_title="Date",
            hovermode="x unified",
            height=height,
            template="plotly_dark",
            margin=dict(l=0, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_comparison_chart(
        dates: list,
        prices: np.ndarray,
        models_data: dict,
        height: int = 600,
    ) -> go.Figure:
        """
        Create comparison chart of all models
        
        Args:
            dates: List of historical dates
            prices: Historical prices
            models_data: Dictionary of model results
            height: Chart height
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()

        # Historical prices
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=prices,
                mode="lines",
                name="Historical Price",
                line=dict(color=config.COLOR_PRICE, width=2),
            )
        )

        # Add model predictions
        future_dates = pd.date_range(start=dates[-1], periods=31, freq="D")[1:]
        
        colors = [
            "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", 
            "#8c564b", "#e377c2", "#7f7f7f"
        ]
        
        for idx, (model_name, (predictions, _, _)) in enumerate(models_data.items()):
            if len(predictions) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=list(dates[-1:]) + list(future_dates[: len(predictions)]),
                        y=list(prices[-1:]) + list(predictions),
                        mode="lines",
                        name=model_name.replace("_", " ").title(),
                        line=dict(color=colors[idx % len(colors)], width=1, dash="dot"),
                    )
                )

        fig.update_layout(
            title="Model Predictions Comparison",
            yaxis_title="Price",
            xaxis_title="Date",
            hovermode="x unified",
            height=height,
            template="plotly_dark",
            margin=dict(l=0, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_volume_chart(
        df: pd.DataFrame,
        title: str = "Trading Volume",
        height: int = 300,
    ) -> go.Figure:
        """
        Create volume chart
        
        Args:
            df: DataFrame with volume data
            title: Chart title
            height: Chart height
            
        Returns:
            Plotly figure
        """
        fig = go.Figure()

        colors = ["green" if df["Close"].iloc[i] >= df["Open"].iloc[i] else "red"
                  for i in range(len(df))]

        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df["Volume"],
                marker_color=colors,
                name="Volume",
                showlegend=False,
            )
        )

        fig.update_layout(
            title=title,
            yaxis_title="Volume",
            xaxis_title="Date",
            height=height,
            template="plotly_dark",
            margin=dict(l=0, r=0, t=40, b=0),
        )

        return fig

    @staticmethod
    def create_performance_metrics_chart(
        models_r2: dict,
        height: int = 400,
    ) -> go.Figure:
        """
        Create bar chart for model performance (R² scores)
        
        Args:
            models_r2: Dictionary of model names and R² scores
            height: Chart height
            
        Returns:
            Plotly figure
        """
        df = pd.DataFrame(list(models_r2.items()), columns=["Model", "R² Score"])
        df = df.sort_values("R² Score", ascending=False)

        fig = px.bar(
            df,
            x="Model",
            y="R² Score",
            color="R² Score",
            color_continuous_scale="Viridis",
            title="Model Performance Comparison (R² Score)",
            height=height,
        )

        fig.update_layout(
            template="plotly_dark",
            margin=dict(l=0, r=0, t=40, b=0),
            showlegend=False,
        )

        return fig

    @staticmethod
    def create_animated_prediction_chart(
        dates: list,
        prices: np.ndarray,
        predictions: np.ndarray,
        title: str = "Animated Prediction",
        height: int = 500,
    ) -> go.Figure:
        """
        Create animated chart showing gradual prediction
        
        Args:
            dates: List of historical dates
            prices: Historical prices
            predictions: Predicted prices
            title: Chart title
            height: Chart height
            
        Returns:
            Plotly figure with animation
        """
        future_dates = pd.date_range(start=dates[-1], periods=len(predictions) + 1, freq="D")[1:]
        
        fig = go.Figure()

        # Static historical line
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=prices,
                mode="lines",
                name="Historical Price",
                line=dict(color=config.COLOR_PRICE, width=2),
            )
        )

        # Animation frames for predictions
        frames = []
        for i in range(1, len(predictions) + 1):
            frame = go.Frame(
                data=[
                    go.Scatter(
                        x=list(dates[-1:]) + list(future_dates[:i]),
                        y=list(prices[-1:]) + list(predictions[:i]),
                        mode="lines",
                        name="Prediction",
                        line=dict(color=config.COLOR_PREDICTION, width=2),
                    )
                ]
            )
            frames.append(frame)

        fig.frames = frames

        fig.update_layout(
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    buttons=[
                        dict(
                            label="Play",
                            method="animate",
                            args=[None, {"frame": {"duration": 100, "redraw": True}}],
                        ),
                        dict(
                            label="Pause",
                            method="animate",
                            args=[[None], {"frame": {"duration": 0, "redraw": False}}],
                        ),
                    ],
                )
            ],
            title=title,
            yaxis_title="Price",
            xaxis_title="Date",
            hovermode="x unified",
            height=height,
            template="plotly_dark",
            margin=dict(l=0, r=0, t=60, b=0),
        )

        return fig
