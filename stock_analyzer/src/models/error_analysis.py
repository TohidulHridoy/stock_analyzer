"""Error analysis and accuracy metrics module"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error


class ErrorAnalyzer:
    """Analyze prediction errors and model accuracy"""

    @staticmethod
    def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive error metrics
        
        Args:
            actual: Actual values
            predicted: Predicted values
            
        Returns:
            Dictionary of error metrics
        """
        # Ensure equal length
        min_len = min(len(actual), len(predicted))
        actual = actual[:min_len]
        predicted = predicted[:min_len]
        
        # Calculate metrics
        mse = mean_squared_error(actual, predicted)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actual, predicted)
        
        # MAPE with zero handling
        mape = mean_absolute_percentage_error(actual, predicted)
        
        # R² Score
        ss_res = np.sum((actual - predicted) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        # Directional Accuracy (% of correct direction predictions)
        actual_direction = np.diff(actual) > 0
        predicted_direction = np.diff(predicted) > 0
        direction_accuracy = np.mean(actual_direction == predicted_direction) * 100
        
        # Max Error
        max_error = np.max(np.abs(actual - predicted))
        min_error = np.min(np.abs(actual - predicted))
        
        # Median Absolute Error
        medae = np.median(np.abs(actual - predicted))
        
        return {
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "MAPE": mape,
            "R²": r2,
            "Direction Accuracy": direction_accuracy,
            "Max Error": max_error,
            "Min Error": min_error,
            "Median AE": medae,
        }

    @staticmethod
    def analyze_residuals(actual: np.ndarray, predicted: np.ndarray) -> Dict:
        """
        Analyze prediction residuals
        
        Args:
            actual: Actual values
            predicted: Predicted values
            
        Returns:
            Dictionary with residual statistics
        """
        residuals = actual - predicted
        
        return {
            "Mean Residual": np.mean(residuals),
            "Std Residual": np.std(residuals),
            "Min Residual": np.min(residuals),
            "Max Residual": np.max(residuals),
            "Median Residual": np.median(residuals),
            "Skewness": float(pd.Series(residuals).skew()),
            "Kurtosis": float(pd.Series(residuals).kurtosis()),
        }

    @staticmethod
    def estimate_confidence_interval(
        predicted: np.ndarray, residuals: np.ndarray, confidence: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate confidence intervals for predictions
        
        Args:
            predicted: Predicted values
            residuals: Prediction residuals
            confidence: Confidence level (0-1)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        # Calculate standard error
        se = np.std(residuals)
        
        # Z-score for confidence level
        z_score = {0.68: 1, 0.95: 1.96, 0.99: 2.576}.get(confidence, 1.96)
        
        # Calculate bounds
        margin_of_error = z_score * se
        lower_bound = predicted - margin_of_error
        upper_bound = predicted + margin_of_error
        
        return lower_bound, upper_bound

    @staticmethod
    def compare_models(
        actual: np.ndarray, model_predictions: Dict[str, np.ndarray]
    ) -> pd.DataFrame:
        """
        Compare multiple models
        
        Args:
            actual: Actual values
            model_predictions: Dictionary of model_name -> predictions
            
        Returns:
            DataFrame with comparison
        """
        comparison_data = {}
        
        for model_name, predictions in model_predictions.items():
            metrics = ErrorAnalyzer.calculate_metrics(actual, predictions)
            comparison_data[model_name] = metrics
        
        return pd.DataFrame(comparison_data).T

    @staticmethod
    def calculate_prediction_error_percentage(
        actual: np.ndarray, predicted: np.ndarray
    ) -> np.ndarray:
        """
        Calculate percentage error for each prediction
        
        Args:
            actual: Actual values
            predicted: Predicted values
            
        Returns:
            Array of percentage errors
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            percentage_error = np.abs((actual - predicted) / actual) * 100
            percentage_error[~np.isfinite(percentage_error)] = 0
        
        return percentage_error

    @staticmethod
    def get_best_model(model_predictions: Dict[str, np.ndarray], actual: np.ndarray) -> Tuple[str, float]:
        """
        Identify best performing model based on R² score
        
        Args:
            model_predictions: Dictionary of model_name -> predictions
            actual: Actual values
            
        Returns:
            Tuple of (best_model_name, best_r2_score)
        """
        best_model = None
        best_r2 = -float('inf')
        
        for model_name, predictions in model_predictions.items():
            metrics = ErrorAnalyzer.calculate_metrics(actual, predictions)
            r2 = metrics["R²"]
            
            if r2 > best_r2:
                best_r2 = r2
                best_model = model_name
        
        return best_model, best_r2

    @staticmethod
    def forecast_uncertainty(residuals: np.ndarray) -> float:
        """
        Calculate forecast uncertainty as coefficient of variation of residuals
        
        Args:
            residuals: Prediction residuals
            
        Returns:
            Uncertainty score (0-100)
        """
        mean_abs_residual = np.mean(np.abs(residuals))
        std_residual = np.std(residuals)
        
        if mean_abs_residual == 0:
            return 0.0
        
        cv = (std_residual / mean_abs_residual) * 100
        return min(100, cv)

    @staticmethod
    def calculate_prediction_reliability(
        actual: np.ndarray, predicted: np.ndarray, window: int = 10
    ) -> np.ndarray:
        """
        Calculate rolling prediction reliability score
        
        Args:
            actual: Actual values
            predicted: Predicted values
            window: Rolling window size
            
        Returns:
            Array of reliability scores (0-100)
        """
        min_len = min(len(actual), len(predicted))
        actual = actual[:min_len]
        predicted = predicted[:min_len]
        
        reliability = np.zeros(len(actual))
        
        for i in range(window, len(actual)):
            window_actual = actual[i - window : i]
            window_predicted = predicted[i - window : i]
            
            mae = np.mean(np.abs(window_actual - window_predicted))
            max_val = np.max(window_actual)
            
            if max_val > 0:
                error_pct = (mae / max_val) * 100
                reliability[i] = max(0, 100 - error_pct)
            else:
                reliability[i] = 100
        
        return reliability

    @staticmethod
    def detect_prediction_bias(actual: np.ndarray, predicted: np.ndarray) -> Dict:
        """
        Detect systematic bias in predictions
        
        Args:
            actual: Actual values
            predicted: Predicted values
            
        Returns:
            Dictionary with bias information
        """
        errors = actual - predicted
        
        positive_bias = np.mean(errors[errors > 0])
        negative_bias = np.mean(errors[errors < 0])
        total_positive = np.sum(errors > 0)
        total_negative = np.sum(errors < 0)
        
        return {
            "positive_bias_avg": positive_bias if not np.isnan(positive_bias) else 0,
            "negative_bias_avg": negative_bias if not np.isnan(negative_bias) else 0,
            "positive_errors_count": total_positive,
            "negative_errors_count": total_negative,
            "bias_direction": "Overestimate" if negative_bias < positive_bias else "Underestimate",
        }
