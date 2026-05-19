"""Signal analysis module for detecting buy/sell points"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict


class SignalGenerator:
    """Generate buy/sell signals based on technical indicators"""

    def __init__(self, data: pd.DataFrame, prices: np.ndarray):
        self.data = data
        # prices কে সবসময় data এর index এর সাথে align করো
        prices_array = np.array(prices).flatten()
        if len(prices_array) != len(data):
            # length mismatch হলে data থেকেই নাও
            self.prices_series = data["Close"].copy()
        else:
            self.prices_series = pd.Series(prices_array, index=data.index)
        
        self.prices = self.prices_series.values  # numpy array
        self.index = data.index
        self.signals = pd.DataFrame(index=self.index)

    def moving_average_crossover(self) -> Tuple[pd.Series, pd.Series]:
        buy_signals = pd.Series(0, index=self.index)
        sell_signals = pd.Series(0, index=self.index)

        if "MA_7" not in self.data.columns or "MA_30" not in self.data.columns:
            return buy_signals, sell_signals

        ma_short = self.data["MA_7"]
        ma_long = self.data["MA_30"]

        golden_cross = (ma_short > ma_long) & (ma_short.shift(1) <= ma_long.shift(1))
        buy_signals[golden_cross] = 1

        death_cross = (ma_short < ma_long) & (ma_short.shift(1) >= ma_long.shift(1))
        sell_signals[death_cross] = 1

        return buy_signals, sell_signals

    def rsi_signals(self, oversold: int = 30, overbought: int = 70) -> Tuple[pd.Series, pd.Series]:
        buy_signals = pd.Series(0, index=self.index)
        sell_signals = pd.Series(0, index=self.index)

        rsi_array = self._calculate_rsi(self.prices, period=14)
        # numpy array → Series with correct index
        rsi = pd.Series(rsi_array, index=self.index)

        buy_signals[rsi < oversold] = 1
        sell_signals[rsi > overbought] = 1

        return buy_signals, sell_signals

    def bollinger_bands_signals(self) -> Tuple[pd.Series, pd.Series]:
        buy_signals = pd.Series(0, index=self.index)
        sell_signals = pd.Series(0, index=self.index)

        # index সহ Series বানাও
        prices_series = pd.Series(self.prices, index=self.index)

        sma = prices_series.rolling(window=20).mean()
        std = prices_series.rolling(window=20).std()
        upper_band = sma + (std * 2)
        lower_band = sma - (std * 2)

        buy_signals[prices_series <= lower_band] = 1
        sell_signals[prices_series >= upper_band] = 1

        return buy_signals, sell_signals

    def macd_signals(self) -> Tuple[pd.Series, pd.Series]:
        buy_signals = pd.Series(0, index=self.index)
        sell_signals = pd.Series(0, index=self.index)

        # index সহ Series বানাও
        prices_series = pd.Series(self.prices, index=self.index)

        ema_12 = prices_series.ewm(span=12).mean()
        ema_26 = prices_series.ewm(span=26).mean()
        macd_line = ema_12 - ema_26
        signal_line = macd_line.ewm(span=9).mean()

        buy_condition = (macd_line > signal_line) & (macd_line.shift(1) <= signal_line.shift(1))
        buy_signals[buy_condition] = 1

        sell_condition = (macd_line < signal_line) & (macd_line.shift(1) >= signal_line.shift(1))
        sell_signals[sell_condition] = 1

        return buy_signals, sell_signals

    def support_resistance_signals(self, window: int = 14) -> Tuple[pd.Series, pd.Series]:
        buy_signals = pd.Series(0, index=self.index)
        sell_signals = pd.Series(0, index=self.index)

        # index সহ Series বানাও
        prices_series = pd.Series(self.prices, index=self.index)

        support = prices_series.rolling(window=window).min()
        resistance = prices_series.rolling(window=window).max()

        buy_signals[(prices_series <= support * 1.02) & (prices_series > prices_series.shift(1))] = 1
        sell_signals[(prices_series >= resistance * 0.98) & (prices_series < prices_series.shift(1))] = 1

        return buy_signals, sell_signals

    def trend_reversal_signals(self) -> Tuple[pd.Series, pd.Series]:
        buy_signals = pd.Series(0, index=self.index)
        sell_signals = pd.Series(0, index=self.index)

        # index সহ Series বানাও
        prices_series = pd.Series(self.prices, index=self.index)

        momentum = prices_series.diff(5)

        buy_reversals = (momentum > 0) & (momentum.shift(1) <= 0)
        buy_signals[buy_reversals] = 1

        sell_reversals = (momentum < 0) & (momentum.shift(1) >= 0)
        sell_signals[sell_reversals] = 1

        return buy_signals, sell_signals

    def get_all_signals(self) -> Dict[str, Tuple[pd.Series, pd.Series]]:
        signals = {
            "Moving Average": self.moving_average_crossover(),
            "RSI": self.rsi_signals(),
            "Bollinger Bands": self.bollinger_bands_signals(),
            "MACD": self.macd_signals(),
            "Support/Resistance": self.support_resistance_signals(),
            "Trend Reversal": self.trend_reversal_signals(),
        }
        return signals

    def consensus_signals(self, threshold: float = 0.5) -> Tuple[pd.Series, pd.Series]:
        all_signals = self.get_all_signals()

        buy_votes = pd.Series(0, index=self.index)
        sell_votes = pd.Series(0, index=self.index)

        for strategy_name, (buy_sig, sell_sig) in all_signals.items():
            buy_votes += buy_sig
            sell_votes += sell_sig

        total_strategies = len(all_signals)
        threshold_count = int(total_strategies * threshold)

        consensus_buy = pd.Series(0, index=self.index)
        consensus_sell = pd.Series(0, index=self.index)

        consensus_buy[buy_votes >= threshold_count] = 1
        consensus_sell[sell_votes >= threshold_count] = 1

        return consensus_buy, consensus_sell

    @staticmethod
    def _calculate_rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
        """Calculate RSI indicator"""
        deltas = np.diff(prices)
        seed = deltas[:period + 1]
        up = seed[seed >= 0].sum() / period
        down = -seed[seed < 0].sum() / period
        rs = up / down if down != 0 else 0
        rsi = np.zeros_like(prices)
        rsi[:period] = 100.0 - 100.0 / (1.0 + rs)

        for i in range(period, len(prices)):
            delta = deltas[i - 1]
            upval = delta if delta > 0 else 0.0
            downval = -delta if delta < 0 else 0.0

            up = (up * (period - 1) + upval) / period
            down = (down * (period - 1) + downval) / period
            rs = up / down if down != 0 else 0
            rsi[i] = 100.0 - 100.0 / (1.0 + rs)

        return rsi