"""Configuration settings for Stock Analyzer"""

# Data Configuration
DEFAULT_STOCK_SYMBOL = "AAPL"
DEFAULT_PERIOD = "1y"  # 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y
DEFAULT_INTERVAL = "1d"  # 1m, 5m, 15m, 30m, 60m, 1d, 1wk, 1mo

# Analysis Configuration
PREDICTION_DAYS = 30
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Models Configuration
MODELS = {
    "Linear Regression": "linear",
    "Polynomial Regression (Degree 2)": "poly_2",
    "Polynomial Regression (Degree 3)": "poly_3",
    "Cubic Spline": "spline",
    "Moving Average (7-day)": "ma_7",
    "Moving Average (14-day)": "ma_14",
    "Moving Average (30-day)": "ma_30",
    "Exponential Moving Average": "ema",
}

# Visualization Configuration
COLOR_PRICE = "#1f77b4"
COLOR_TREND = "#ff7f0e"
COLOR_PREDICTION = "#2ca02c"
COLOR_MA = "#d62728"
COLOR_EMA = "#9467bd"
COLOR_UPTREND = "#2ca02c"      # Green for up
COLOR_DOWNTREND = "#d62728"    # Red for down
COLOR_NEUTRAL = "#7f7f7f"      # Gray for neutral
COLOR_SIGNAL_BUY = "#00ff41"   # Bright green
COLOR_SIGNAL_SELL = "#ff1744"  # Bright red
COLOR_GRID = "#333333"         # Dark grid

# Dark Theme Configuration
THEME_BG_PRIMARY = "#0a0e27"       # Deep blue-black
THEME_BG_SECONDARY = "#1a1f3a"     # Slightly lighter
THEME_TEXT_PRIMARY = "#e0e0e0"     # Light gray
THEME_TEXT_SECONDARY = "#b0b0b0"   # Medium gray
THEME_ACCENT = "#00d4ff"           # Cyan accent
THEME_SUCCESS = "#2ca02c"          # Green
THEME_WARNING = "#ff7f0e"          # Orange
THEME_DANGER = "#d62728"           # Red

# UI Configuration
PAGE_TITLE = "AI Stock Market Trend Approximation System"
PAGE_ICON = "📈"
LAYOUT = "wide"
