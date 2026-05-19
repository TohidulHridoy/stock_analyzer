"""Stock data fetcher using Yahoo Finance API"""

import yfinance as yf
import pandas as pd
from typing import Tuple, Optional
import streamlit as st


class StockDataFetcher:
    """Fetches and manages stock market data"""

    @staticmethod
    @st.cache_data(ttl=3600)
    def fetch_stock_data(
        symbol: str, period: str = "1y", interval: str = "1d"
    ) -> pd.DataFrame:
        try:
            data = yf.download(
                symbol,
                period=period,
                interval=interval,
                progress=False,
                auto_adjust=True,
                group_by="column",   # ← এটা যোগ করো
            )

            if data.empty:
                st.error(f"No data found for symbol: {symbol}")
                return pd.DataFrame()

            # MultiLevel column fix করো
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            # শুধু দরকারি columns রাখো
            keep_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in data.columns]
            data = data[keep_cols]

            return data

        except Exception as e:
            st.error(f"Error fetching data: {str(e)}")
            return pd.DataFrame()

    @staticmethod
    def get_stock_info(symbol: str) -> dict:
        """Get basic stock information"""
        try:
            ticker = yf.Ticker(symbol)
            info = {
                "name": ticker.info.get("longName", "N/A"),
                "sector": ticker.info.get("sector", "N/A"),
                "industry": ticker.info.get("industry", "N/A"),
                "market_cap": ticker.info.get("marketCap", "N/A"),
                "pe_ratio": ticker.info.get("trailingPE", "N/A"),
                "dividend_yield": ticker.info.get("dividendYield", "N/A"),
                "fifty_two_week_high": ticker.info.get("fiftyTwoWeekHigh", "N/A"),
                "fifty_two_week_low": ticker.info.get("fiftyTwoWeekLow", "N/A"),
            }
            return info
        except Exception as e:
            return {"error": str(e)}

    @staticmethod
    def prepare_data(
        data: pd.DataFrame, column: str = "Close"
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """Prepare data for analysis"""
        data = data.copy()
        data = data.dropna()

        # MultiLevel column আবার check করো (safety এর জন্য)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data["MA_7"] = data[column].rolling(window=7).mean()
        data["MA_14"] = data[column].rolling(window=14).mean()
        data["MA_30"] = data[column].rolling(window=30).mean()
        data["EMA"] = data[column].ewm(span=12).mean()

        prices = data[column].copy()  # ← Series আলাদা করে নাও dropna() এর আগে

        return data.dropna(), prices