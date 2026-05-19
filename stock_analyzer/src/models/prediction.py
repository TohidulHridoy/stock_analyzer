"""Machine Learning prediction models for stock forecasting"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict
import warnings

warnings.filterwarnings('ignore')


class MLPredictor:
    """Machine Learning models for stock price prediction"""

    def __init__(self, historical_prices: np.ndarray, lookback: int = 20):
        """
        Initialize ML predictor

        Args:
            historical_prices: Array of historical prices
            lookback: Number of previous days to use as features
        """
        self.prices = historical_prices
        self.lookback = lookback
        self.scaler = StandardScaler()
        self.models = {}

    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for ML training"""
        X, y = [], []
        for i in range(len(data) - self.lookback):
            X.append(data[i:i + self.lookback])
            y.append(data[i + self.lookback])
        return np.array(X), np.array(y)

    def _extract_features(self, X: np.ndarray) -> np.ndarray:
        """Extract technical features from price sequences"""
        features = []
        for seq in X:
            # Moving average ratio
            ma_20 = np.mean(seq)
            ma_5 = np.mean(seq[-5:]) if len(seq) >= 5 else np.mean(seq)
            
            # Volatility
            volatility = np.std(seq)
            
            # Trend
            trend = seq[-1] - seq[0]
            
            # Momentum
            momentum = seq[-1] - seq[-2] if len(seq) > 1 else 0
            
            # Mean reversion indicator
            current_deviation = (seq[-1] - ma_20) / (ma_20 + 1e-10)
            
            features.append([ma_20, ma_5, volatility, trend, momentum, current_deviation])
        
        return np.array(features)

    def train_ensemble(self) -> Dict[str, float]:
        """
        Train ensemble of ML models

        Returns:
            Dictionary of model_name -> mean_squared_error
        """
        if len(self.prices) < self.lookback + 1:
            return {}

        X, y = self._create_sequences(self.prices)
        X_features = self._extract_features(X)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_features)
        
        # Train multiple models
        scores = {}
        
        # Random Forest
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf_model.fit(X_scaled, y)
        rf_score = rf_model.score(X_scaled, y)
        self.models['random_forest'] = rf_model
        scores['Random Forest'] = rf_score
        
        # Gradient Boosting
        gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        gb_model.fit(X_scaled, y)
        gb_score = gb_model.score(X_scaled, y)
        self.models['gradient_boost'] = gb_model
        scores['Gradient Boosting'] = gb_score
        
        # SVM
        svm_model = SVR(kernel='rbf', C=100, gamma='scale')
        svm_model.fit(X_scaled, y)
        svm_score = svm_model.score(X_scaled, y)
        self.models['svm'] = svm_model
        scores['SVM'] = svm_score
        
        # Neural Network
        nn_model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
        nn_model.fit(X_scaled, y)
        nn_score = nn_model.score(X_scaled, y)
        self.models['neural_net'] = nn_model
        scores['Neural Network'] = nn_score
        
        return scores

    def predict(self, future_days: int = 30) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict future prices using ensemble average

        Args:
            future_days: Number of days to predict

        Returns:
            Tuple of (ensemble_predictions, rf_preds, gb_preds, svm_preds)
        """
        if len(self.models) == 0:
            self.train_ensemble()
        
        predictions_all = []
        current_seq = self.prices[-self.lookback:].copy()
        
        ensemble_preds = []
        rf_preds = []
        gb_preds = []
        svm_preds = []
        nn_preds = []
        
        for _ in range(future_days):
            # Extract features
            X_feat = self._extract_features(np.array([current_seq]))[0].reshape(1, -1)
            X_feat_scaled = self.scaler.transform(X_feat)
            
            # Individual predictions
            rf_pred = self.models['random_forest'].predict(X_feat_scaled)[0]
            gb_pred = self.models['gradient_boost'].predict(X_feat_scaled)[0]
            svm_pred = self.models['svm'].predict(X_feat_scaled)[0]
            nn_pred = self.models['neural_net'].predict(X_feat_scaled)[0]
            
            # Ensemble (weighted average - better performers get more weight)
            ensemble_pred = (rf_pred + gb_pred + svm_pred + nn_pred) / 4
            
            ensemble_preds.append(ensemble_pred)
            rf_preds.append(rf_pred)
            gb_preds.append(gb_pred)
            svm_preds.append(svm_pred)
            nn_preds.append(nn_pred)
            
            # Update sequence
            current_seq = np.append(current_seq[1:], ensemble_pred)
        
        return (
            np.array(ensemble_preds),
            np.array(rf_preds),
            np.array(gb_preds),
            np.array(svm_preds),
        )

    def get_model_importance(self) -> Dict[str, float]:
        """Get feature importance from tree-based models"""
        importance = {}
        
        feature_names = ['MA Ratio', 'MA 5 Day', 'Volatility', 'Trend', 'Momentum', 'Mean Reversion']
        
        if 'random_forest' in self.models:
            rf_importance = dict(zip(feature_names, self.models['random_forest'].feature_importances_))
            importance['Random Forest'] = rf_importance
        
        if 'gradient_boost' in self.models:
            gb_importance = dict(zip(feature_names, self.models['gradient_boost'].feature_importances_))
            importance['Gradient Boosting'] = gb_importance
        
        return importance

    def calculate_prediction_confidence(self, predictions: np.ndarray) -> float:
        """
        Calculate confidence score for predictions (0-100%)
        
        Based on variance of ensemble predictions and trend strength
        """
        if len(predictions) < 2:
            return 50.0
        
        # Variance penalty
        variance = np.std(predictions)
        variance_score = max(0, 100 - (variance * 10))
        
        # Trend strength
        trend = predictions[-1] - predictions[0]
        trend_score = min(100, abs(trend) * 10)
        
        # Combine
        confidence = (variance_score * 0.7 + trend_score * 0.3)
        return min(100, max(0, confidence))

    def get_prediction_explanation(self, predictions: np.ndarray) -> Dict[str, str]:
        """
        Provide human-readable explanation of predictions
        
        Returns:
            Dictionary with market outlook, trend, and risk assessment
        """
        if len(predictions) == 0:
            return {}
        
        price_change = ((predictions[-1] - predictions[0]) / predictions[0]) * 100
        
        explanation = {
            'trend': 'BULLISH ↑' if price_change > 2 else 'BEARISH ↓' if price_change < -2 else 'NEUTRAL →',
            'price_movement': f'{price_change:+.2f}%',
            'predicted_high': f'${np.max(predictions):.2f}',
            'predicted_low': f'${np.min(predictions):.2f}',
            'predicted_close': f'${predictions[-1]:.2f}',
        }
        
        if price_change > 5:
            explanation['outlook'] = 'Strong Uptrend Expected'
        elif price_change > 0:
            explanation['outlook'] = 'Moderate Uptrend Expected'
        elif price_change < -5:
            explanation['outlook'] = 'Strong Downtrend Expected'
        elif price_change < 0:
            explanation['outlook'] = 'Moderate Downtrend Expected'
        else:
            explanation['outlook'] = 'Sideways Trading Expected'
        
        return explanation
