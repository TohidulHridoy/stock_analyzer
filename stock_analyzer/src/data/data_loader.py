"""Data loader for real-time and historical stock data with caching"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import time


def _flatten_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns from yfinance download"""
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


class MultiStockDataLoader:
    """Load and manage data for multiple stocks with caching and real-time updates"""

    def __init__(self, cache_duration: int = 300):
        self.cache = {}
        self.cache_time = {}
        self.cache_duration = cache_duration

    def _is_cache_valid(self, symbol: str) -> bool:
        if symbol not in self.cache_time:
            return False
        elapsed = time.time() - self.cache_time[symbol]
        return elapsed < self.cache_duration

    def fetch_single_stock(
        self,
        symbol: str,
        period: str = "6mo",
        interval: str = "1d",
        use_cache: bool = True
    ) -> Optional[pd.DataFrame]:
        cache_key = f"{symbol}_{period}_{interval}"

        if use_cache and self._is_cache_valid(cache_key):
            return self.cache[cache_key]

        try:
            data = yf.download(
                symbol, period=period, interval=interval,
                progress=False, auto_adjust=True
            )
            if data.empty:
                return None

            # ← MultiIndex fix
            data = _flatten_columns(data)

            keep_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in data.columns]
            data = data[keep_cols].dropna()

            self.cache[cache_key] = data
            self.cache_time[cache_key] = time.time()

            return data
        except Exception as e:
            print(f"Error fetching {symbol}: {e}")
            return None

    def fetch_multiple_stocks(
        self,
        symbols: List[str],
        period: str = "1y",
        interval: str = "1d",
        use_cache: bool = True
    ) -> Dict[str, pd.DataFrame]:
        results = {}
        for symbol in symbols:
            data = self.fetch_single_stock(symbol, period, interval, use_cache)
            if data is not None:
                results[symbol] = data
        return results

    def get_correlation_matrix(
        self,
        symbols: List[str],
        period: str = "1y",
        interval: str = "1d"
    ) -> Optional[pd.DataFrame]:
        stocks_data = self.fetch_multiple_stocks(symbols, period, interval)

        if not stocks_data:
            return None

        # ← প্রতিটা stock এর Close কে Series হিসেবে নাও
        close_dict = {}
        for symbol, data in stocks_data.items():
            close = data["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]  # extra safety
            close_dict[symbol] = close

        close_prices = pd.DataFrame(close_dict)
        returns = close_prices.pct_change()
        correlation = returns.corr()

        return correlation

    def get_normalized_prices(
        self,
        symbols: List[str],
        period: str = "1y",
        interval: str = "1d"
    ) -> Optional[pd.DataFrame]:
        stocks_data = self.fetch_multiple_stocks(symbols, period, interval)

        if not stocks_data:
            return None

        normalized = pd.DataFrame()
        for symbol, data in stocks_data.items():
            close = data["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            normalized[symbol] = (close / close.iloc[0]) * 100

        return normalized

    def get_performance_stats(
        self,
        symbols: List[str],
        period: str = "1y",
        interval: str = "1d"
    ) -> Dict[str, Dict[str, float]]:
        stocks_data = self.fetch_multiple_stocks(symbols, period, interval)
        stats = {}

        for symbol, data in stocks_data.items():
            if data.empty:
                continue

            close = data["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]

            returns = close.pct_change()

            stats[symbol] = {
                "current_price": float(close.iloc[-1]),
                "period_return": float(((close.iloc[-1] - close.iloc[0]) / close.iloc[0]) * 100),
                "daily_return_avg": float(returns.mean() * 100),
                "daily_return_std": float(returns.std() * 100),
                "sharpe_ratio": float((returns.mean() / (returns.std() + 1e-10)) * np.sqrt(252)),
                "max_drawdown": float(((close / close.cummax()) - 1).min() * 100),
                "high_52w": float(close.tail(252).max() if len(close) >= 252 else close.max()),
                "low_52w": float(close.tail(252).min() if len(close) >= 252 else close.min()),
            }

        return stats

    def get_sector_performance(
        self,
        sector_symbols: Dict[str, List[str]],
        period: str = "1y"
    ) -> Dict[str, float]:
        sector_returns = {}

        for sector, symbols in sector_symbols.items():
            data = self.fetch_multiple_stocks(symbols, period=period)
            returns = []

            for symbol, df in data.items():
                if not df.empty:
                    close = df["Close"]
                    if isinstance(close, pd.DataFrame):
                        close = close.iloc[:, 0]
                    ret = float(((close.iloc[-1] - close.iloc[0]) / close.iloc[0]) * 100)
                    returns.append(ret)

            if returns:
                sector_returns[sector] = float(np.mean(returns))

        return sector_returns

    def get_stock_info(self, symbol: str) -> Dict:
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            return {
                "name": info.get("longName", "N/A"),
                "sector": info.get("sector", "N/A"),
                "industry": info.get("industry", "N/A"),
                "pe_ratio": info.get("trailingPE", "N/A"),
                "market_cap": info.get("marketCap", "N/A"),
                "dividend_yield": info.get("dividendYield", "N/A"),
                "52_week_high": info.get("fiftyTwoWeekHigh", "N/A"),
                "52_week_low": info.get("fiftyTwoWeekLow", "N/A"),
            }
        except Exception as e:
            return {"error": str(e)}

    def clear_cache(self, symbol: Optional[str] = None) -> None:
        if symbol is None:
            self.cache.clear()
            self.cache_time.clear()
        else:
            keys_to_delete = [k for k in self.cache.keys() if k.startswith(symbol)]
            for key in keys_to_delete:
                del self.cache[key]
                if key in self.cache_time:
                    del self.cache_time[key]