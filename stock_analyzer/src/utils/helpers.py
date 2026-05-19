"""Helper utility functions"""

import pandas as pd
import numpy as np
from typing import List, Tuple


def format_currency(value: float, decimals: int = 2) -> str:
    """Format value as currency"""
    return f"${value:,.{decimals}f}"


def calculate_change_percentage(old_value, new_value) -> float:
    """Calculate percentage change safely"""

    try:
        # Convert pandas Series / numpy values to float
        if hasattr(old_value, "item"):
            old_value = old_value.item()

        if hasattr(new_value, "item"):
            new_value = new_value.item()

        old_value = float(old_value)
        new_value = float(new_value)

        if old_value == 0:
            return 0.0

        return ((new_value - old_value) / old_value) * 100

    except Exception:
        return 0.0


def format_large_number(value: float) -> str:
    """Format large numbers with K, M, B suffixes"""
    if value is None or pd.isna(value):
        return "N/A"
    
    if isinstance(value, str):
        return value
    
    if abs(value) >= 1e9:
        return f"{value / 1e9:.2f}B"
    elif abs(value) >= 1e6:
        return f"{value / 1e6:.2f}M"
    elif abs(value) >= 1e3:
        return f"{value / 1e3:.2f}K"
    else:
        return f"{value:.2f}"


def get_trend_direction(prices: np.ndarray) -> str:
    """Determine trend direction"""
    if len(prices) < 2:
        return "Neutral"
    
    change = prices[-1] - prices[0]
    if change > 0:
        return "🟢 Uptrend"
    elif change < 0:
        return "🔴 Downtrend"
    else:
        return "⚪ Neutral"


def calculate_volatility(prices: np.ndarray, window: int = 20) -> float:
    """Calculate price volatility (standard deviation of returns)"""
    returns = np.diff(prices) / prices[:-1]
    return np.std(returns[-window:]) * 100


def calculate_support_resistance(prices: np.ndarray, window: int = 14) -> Tuple[float, float]:
    """Calculate support and resistance levels"""
    support = np.min(prices[-window:])
    resistance = np.max(prices[-window:])
    return support, resistance


def generate_dates(start_date: pd.Timestamp, periods: int, freq: str = "D") -> List[pd.Timestamp]:
    """Generate date range"""
    return pd.date_range(start=start_date, periods=periods, freq=freq).tolist()


def normalize_data(data: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Normalize data to [0, 1] range"""
    min_val = np.min(data)
    max_val = np.max(data)
    normalized = (data - min_val) / (max_val - min_val) if max_val > min_val else data
    return normalized, min_val, max_val


def denormalize_data(
    normalized_data: np.ndarray, min_val: float, max_val: float
) -> np.ndarray:
    """Denormalize data from [0, 1] range"""
    if max_val == min_val:
        return normalized_data
    return normalized_data * (max_val - min_val) + min_val


def estimate_forecast_confidence(
    actual: np.ndarray, predicted: np.ndarray
) -> float:
    """Estimate forecast confidence as percentage"""
    if len(actual) == 0 or len(predicted) == 0:
        return 0.0
    
    mae = np.mean(np.abs(actual - predicted[:len(actual)]))
    mean_value = np.mean(actual)
    
    if mean_value == 0:
        return 0.0
    
    mape = (mae / mean_value) * 100
    confidence = max(0, 100 - mape)
    return min(100, confidence)


def compute_rsi(prices: np.ndarray, window: int = 14) -> np.ndarray:
    """
    Compute Relative Strength Index (RSI)

    Args:
        prices: 1D array of prices
        window: lookback window (default 14)

    Returns:
        RSI values (same length as prices, with NaN for initial values)
    """
    deltas = np.diff(prices)
    rsi = np.full(len(prices), np.nan)
    if len(deltas) < window:
        return rsi

    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = np.convolve(gains, np.ones(window) / window, mode='valid')
    avg_loss = np.convolve(losses, np.ones(window) / window, mode='valid')

    rs = np.zeros_like(avg_gain)
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = avg_gain / (avg_loss + 1e-12)

    rsi_vals = 100 - (100 / (1 + rs))

    rsi[window:] = rsi_vals
    return rsi


def compute_macd(prices: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9):
    """
    Compute MACD (Moving Average Convergence Divergence)

    Returns:
        macd_line, signal_line, histogram (all numpy arrays aligned with prices)
    """
    series = pd.Series(prices)
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = (ema_fast - ema_slow).to_numpy()
    signal_line = pd.Series(macd_line).ewm(span=signal, adjust=False).mean().to_numpy()
    # Histogram: difference between MACD line and its signal line
    hist = macd_line - signal_line

    # Align lengths
    return macd_line, signal_line, hist


def export_predictions_csv(df: pd.DataFrame) -> bytes:
    """
    Return CSV bytes for download
    """
    return df.to_csv(index=True).encode("utf-8")


def export_report_pdf(figures: list) -> bytes:
    """
    Create a multi-page PDF from a list of Matplotlib/Plotly figures and return bytes.
    """
    from matplotlib.backends.backend_pdf import PdfPages
    import io

    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        for fig in figures:
            try:
                # If it's a Plotly figure, render as image and insert
                if hasattr(fig, 'to_image'):
                    img_bytes = fig.to_image(format='png')
                    from PIL import Image
                    img = Image.open(io.BytesIO(img_bytes))
                    plt.figure(figsize=(10, 6))
                    plt.imshow(img)
                    plt.axis('off')
                    pdf.savefig()
                    plt.close()
                else:
                    pdf.savefig(fig)
            except Exception:
                continue

    buffer.seek(0)
    return buffer.read()
