"""Regression models for stock price prediction"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
from scipy.interpolate import interp1d, UnivariateSpline
from typing import Tuple, Dict


class RegressionModels:
    """Collection of regression models for stock price analysis"""

    def __init__(self, data: np.ndarray, dates: np.ndarray):
        """
        Initialize regression models
        
        Args:
            data: Price data array
            dates: Date array (converted to numeric for X)
        """
        self.data = data.reshape(-1, 1)
        self.dates = dates
        self.X = np.arange(len(data)).reshape(-1, 1)
        self.y = data

    def linear_regression(
        self, future_days: int = 30
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Linear regression model
        
        Returns:
            Tuple of (predictions, fitted_line, r2_score)
        """
        model = LinearRegression()
        model.fit(self.X, self.y)
        
        # Generate predictions
        future_X = np.arange(len(self.y), len(self.y) + future_days).reshape(-1, 1)
        predictions = model.predict(future_X)
        fitted_line = model.predict(self.X)
        
        r2 = r2_score(self.y, fitted_line)
        
        return predictions, fitted_line, r2

    def polynomial_regression(
        self, degree: int = 2, future_days: int = 30
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Polynomial regression model
        
        Args:
            degree: Polynomial degree
            future_days: Days to predict
            
        Returns:
            Tuple of (predictions, fitted_curve, r2_score)
        """
        poly_features = PolynomialFeatures(degree=degree)
        X_poly = poly_features.fit_transform(self.X)
        
        model = LinearRegression()
        model.fit(X_poly, self.y)
        
        # Generate predictions
        future_X = np.arange(len(self.y), len(self.y) + future_days).reshape(-1, 1)
        future_X_poly = poly_features.transform(future_X)
        predictions = model.predict(future_X_poly)
        fitted_curve = model.predict(X_poly)
        
        r2 = r2_score(self.y, fitted_curve)
        
        return predictions, fitted_curve, r2

    def interpolate_cubic(
        self, future_days: int = 30
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Cubic spline interpolation
        
        Returns:
            Tuple of (predictions, interpolated_curve, r2_score)
        """
        # Create interpolation function
        f = interp1d(self.X.flatten(), self.y, kind='cubic', fill_value='extrapolate')
        
        # Generate smooth interpolated values
        smooth_X = np.linspace(0, len(self.y) - 1, len(self.y) * 3)
        interpolated_curve = f(smooth_X)
        
        # Generate predictions
        future_X = np.linspace(len(self.y) - 1, len(self.y) + future_days - 1, future_days)
        predictions = f(future_X)
        
        # Calculate R2 on original points
        fitted_curve = f(self.X.flatten())
        r2 = r2_score(self.y, fitted_curve)
        
        return predictions, interpolated_curve, r2

    def spline_regression(
        self, smoothing: float = 0.5, future_days: int = 30
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Univariate spline regression
        
        Args:
            smoothing: Smoothing factor
            future_days: Days to predict
            
        Returns:
            Tuple of (predictions, spline_curve, r2_score)
        """
        try:
            spline = UnivariateSpline(self.X.flatten(), self.y, s=smoothing * len(self.y))
            
            # Generate smooth fitted curve
            smooth_X = np.linspace(0, len(self.y) - 1, len(self.y) * 2)
            spline_curve = spline(smooth_X)
            
            # Generate predictions
            future_X = np.linspace(len(self.y) - 1, len(self.y) + future_days - 1, future_days)
            predictions = spline(future_X)
            
            # Calculate R2
            fitted = spline(self.X.flatten())
            r2 = r2_score(self.y, fitted)
            
            return predictions, spline_curve, r2
        except Exception as e:
            # Fallback to linear if spline fails
            return self.linear_regression(future_days)

    def moving_average(self, window: int = 7) -> np.ndarray:
        """
        Simple moving average
        
        Args:
            window: Window size
            
        Returns:
            Moving average values
        """
        return pd.Series(self.y).rolling(window=window).mean().values

    def exponential_moving_average(self, span: int = 12) -> np.ndarray:
        """
        Exponential moving average
        
        Args:
            span: Span for EMA calculation
            
        Returns:
            EMA values
        """
        return pd.Series(self.y).ewm(span=span).mean().values

    def trend_line_approximation(self) -> Tuple[np.ndarray, float]:
        """
        Calculate trend line using linear regression
        
        Returns:
            Tuple of (trend_line, r2_score)
        """
        model = LinearRegression()
        model.fit(self.X, self.y)
        trend_line = model.predict(self.X)
        r2 = r2_score(self.y, trend_line)
        
        return trend_line, r2

    def calculate_all_models(
        self, future_days: int = 30
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
        """
        Calculate all regression models
        
        Returns:
            Dictionary with model results
        """
        results = {
            "linear": self.linear_regression(future_days),
            "poly_2": self.polynomial_regression(degree=2, future_days=future_days),
            "poly_3": self.polynomial_regression(degree=3, future_days=future_days),
            "spline": self.spline_regression(future_days=future_days),
            "ma_7": (np.array([]), self.moving_average(7), 0.0),
            "ma_14": (np.array([]), self.moving_average(14), 0.0),
            "ma_30": (np.array([]), self.moving_average(30), 0.0),
            "ema": (np.array([]), self.exponential_moving_average(), 0.0),
        }
        
        return results
