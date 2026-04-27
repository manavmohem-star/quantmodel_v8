"""
Feedback Loop for quantmodel v8
Logs decisions to DuckDB and triggers ML retraining on schedule.
"""

import asyncio
import logging
import json
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import duckdb
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

class FeedbackLoop:
    def __init__(self, config: Dict[str, Any], state_cache: Any):
        self.config = config
        self.state_cache = state_cache
        self.feedback_config = config.get('feedback_loop', {})
        
        # DuckDB setup
        self.db_path = self.feedback_config.get('db_path', 'quantmodel_v8.duckdb')
        self.conn = duckdb.connect(self.db_path)
        self._init_db()
        
        # ML retraining settings
        self.retrain_threshold = self.feedback_config.get('retrain_threshold', 500)  # trades
        self.ewma_alpha = self.feedback_config.get('ewma_alpha', 0.1)  # for smoothing
        self.model = None
        self.scaler = StandardScaler()
        self.coefficients = None  # [intercept, quant_score_weight, news_multiplier_weight]
        
        # Trade buffer for retraining
        self.trade_buffer = []
        
        # Last retrain time
        self.last_retrain = None
        
    def _init_db(self):
        """Initialize DuckDB tables for trade logging and ML features."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id UUID PRIMARY KEY,
                timestamp TIMESTAMP,
                symbol VARCHAR,
                side VARCHAR,  -- BUY/SELL
                quantity DOUBLE,
                price DOUBLE,
                order_type VARCHAR,
                status VARCHAR,  -- FILLED, CANCELLED, etc.
                quant_score DOUBLE,
                news_multiplier DOUBLE,
                regime_label VARCHAR,
                profit_loss DOUBLE,
                profit_loss_pct DOUBLE,
                slippage_bps DOUBLE,
                hold_duration_seconds INTEGER,
                metadata JSON
            )
        """)
        
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS ml_coefficients (
                timestamp TIMESTAMP,
                intercept DOUBLE,
                quant_score_weight DOUBLE,
                news_multiplier_weight DOUBLE,
                regime_trending_weight DOUBLE,
                regime_mean_reverting_weight DOUBLE,
                regime_uncertain_weight DOUBLE,
                ewma_intercept DOUBLE,
                ewma_quant_score_weight DOUBLE,
                ewma_news_multiplier_weight DOUBLE,
                ewma_regime_trending_weight DOUBLE,
                ewma_regime_mean_reverting_weight DOUBLE,
                ewma_regime_uncertain_weight DOUBLE
            )
        """)
        
        logger.info(f"DuckDB initialized at {self.db_path}")
    
    async def log_trade(self, trade_data: Dict[str, Any]):
        """Log a completed trade to DuckDB and add to buffer for ML retraining."""
        try:
            # Insert trade into DuckDB
            self.conn.execute("""
                INSERT INTO trades VALUES (
                    gen_random_uuid(), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
            """, [
                trade_data.get('timestamp', datetime.now()),
                trade_data.get('symbol'),
                trade_data.get('side'),
                trade_data.get('quantity'),
                trade_data.get('price'),
                trade_data.get('order_type'),
                trade_data.get('status'),
                trade_data.get('quant_score'),
                trade_data.get('news_multiplier'),
                trade_data.get('regime_label'),
                trade_data.get('profit_loss', 0.0),
                trade_data.get('profit_loss_pct', 0.0),
                trade_data.get('slippage_bps', 0.0),
                trade_data.get('hold_duration_seconds', 0),
                json.dumps(trade_data.get('metadata', {}))
            ])
            
            # Add to buffer for ML retraining
            self.trade_buffer.append({
                'quant_score': trade_data.get('quant_score', 0.0),
                'news_multiplier': trade_data.get('news_multiplier', 1.0),
                'regime_label': trade_data.get('regime_label', 'uncertain'),
                'profitable': 1 if trade_data.get('profit_loss', 0.0) > 0 else 0
            })
            
            logger.info(f"Logged trade for {trade_data.get('symbol')} - P&L: {trade_data.get('profit_loss', 0.0):.2f}")
            
            # Check if we should retrain
            if len(self.trade_buffer) >= self.retrain_threshold:
                await self._retrain_model()
                
        except Exception as e:
            logger.error(f"Failed to log trade: {e}")
    
    async def _retrain_model(self):
        """Retrain the logistic regression model on buffered trades."""
        if len(self.trade_buffer) < self.retrain_threshold:
            return
            
        logger.info(f"Retraining ML model on {len(self.trade_buffer)} trades")
        
        try:
            # Prepare features and labels
            df = pd.DataFrame(self.trade_buffer)
            
            # One-hot encode regime_label
            regime_dummies = pd.get_dummies(df['regime_label'], prefix='regime')
            X = pd.concat([
                df[['quant_score', 'news_multiplier']],
                regime_dummies
            ], axis=1)
            
            # Ensure all regime columns are present
            for regime in ['trending', 'mean_reverting', 'uncertain']:
                col_name = f'regime_{regime}'
                if col_name not in X.columns:
                    X[col_name] = 0
            
            y = df['profitable'].values
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Train logistic regression
            model = LogisticRegression(random_state=42)
            model.fit(X_scaled, y)
            
            # Extract coefficients
            intercept = model.intercept_[0]
            coefficients = model.coef_[0]
            
            # Map coefficients to feature names
            feature_names = ['quant_score', 'news_multiplier', 'regime_trending', 'regime_mean_reverting', 'regime_uncertain']
            coeff_dict = dict(zip(feature_names, coefficients))
            
            # Apply EWMA smoothing if we have previous coefficients
            if self.coefficients is not None:
                ewma_intercept = self.ewma_alpha * intercept + (1 - self.ewma_alpha) * self.coefficients.get('intercept', intercept)
                ewma_quant_score = self.ewma_alpha * coeff_dict['quant_score'] + (1 - self.ewma_alpha) * self.coefficients.get('quant_score', 0.0)
                ewma_news_multiplier = self.ewma_alpha * coeff_dict['news_multiplier'] + (1 - self.ewma_alpha) * self.coefficients.get('news_multiplier', 0.0)
                ewma_regime_trending = self.ewma_alpha * coeff_dict['regime_trending'] + (1 - self.ewma_alpha) * self.coefficients.get('regime_trending', 0.0)
                ewma_regime_mean_reverting = self.ewma_alpha * coeff_dict['regime_mean_reverting'] + (1 - self.ewma_alpha) * self.coefficients.get('regime_mean_reverting', 0.0)
                ewma_regime_uncertain = self.ewma_alpha * coeff_dict['regime_uncertain'] + (1 - self.ewma_alpha) * self.coefficients.get('regime_uncertain', 0.0)
            else:
                ewma_intercept = intercept
                ewma_quant_score = coeff_dict['quant_score']
                ewma_news_multiplier = coeff_dict['news_multiplier']
                ewma_regime_trending = coeff_dict['regime_trending']
                ewma_regime_mean_reverting = coeff_dict['regime_mean_reverting']
                ewma_regime_uncertain = coeff_dict['regime_uncertain']
            
            # Store coefficients
            self.coefficients = {
                'intercept': intercept,
                'quant_score': coeff_dict['quant_score'],
                'news_multiplier': coeff_dict['news_multiplier'],
                'regime_trending': coeff_dict['regime_trending'],
                'regime_mean_reverting': coeff_dict['regime_mean_reverting'],
                'regime_uncertain': coeff_dict['regime_uncertain']
            }
            
            # Save to DuckDB
            self.conn.execute("""
                INSERT INTO ml_coefficients VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
            """, [
                datetime.now(),
                intercept,
                coeff_dict['quant_score'],
                coeff_dict['news_multiplier'],
                coeff_dict['regime_trending'],
                coeff_dict['regime_mean_reverting'],
                coeff_dict['regime_uncertain'],
                ewma_intercept,
                ewma_quant_score,
                ewma_news_multiplier,
                ewma_regime_trending,
                ewma_regime_mean_reverting,
                ewma_regime_uncertain
            ])
            
            # Update state cache for fast path consumption
            await self.state_cache.set('ml_coefficients', {
                'intercept': ewma_intercept,
                'quant_score_weight': ewma_quant_score,
                'news_multiplier_weight': ewma_news_multiplier,
                'regime_trending_weight': ewma_regime_trending,
                'regime_mean_reverting_weight': ewma_regime_mean_reverting,
                'regime_uncertain_weight': ewma_regime_uncertain
            })
            
            logger.info(f"ML model retrained and saved. EWMA coefficients: {self.coefficients}")
            
            # Clear buffer after retraining
            self.trade_buffer = []
            self.last_retrain = datetime.now()
            
        except Exception as e:
            logger.error(f"ML retraining failed: {e}")
    
    async def get_ml_multiplier(self, quant_score: float, news_multiplier: float, regime_label: str) -> float:
        """Calculate the ML multiplier based on current coefficients."""
        if self.coefficients is None:
            return 1.0  # Neutral if no model yet
        
        try:
            # Prepare features
            regime_features = {
                'regime_trending': 1.0 if regime_label == 'trending' else 0.0,
                'regime_mean_reverting': 1.0 if regime_label == 'mean_reverting' else 0.0,
                'regime_uncertain': 1.0 if regime_label == 'uncertain' else 0.0
            }
            
            # Calculate raw score
            raw_score = (
                self.coefficients['intercept'] +
                self.coefficients['quant_score'] * quant_score +
                self.coefficients['news_multiplier'] * news_multiplier +
                self.coefficients['regime_trending'] * regime_features['regime_trending'] +
                self.coefficients['regime_mean_reverting'] * regime_features['regime_mean_reverting'] +
                self.coefficients['regime_uncertain'] * regime_features['regime_uncertain']
            )
            
            # Apply sigmoid to get probability
            probability = 1 / (1 + np.exp(-raw_score))
            
            # Convert to multiplier (e.g., center around 1.0)
            multiplier = 0.5 + probability  # ranges from 0.5 to 1.5
            
            return max(0.1, min(2.0, multiplier))  # clamp between 0.1 and 2.0
            
        except Exception as e:
            logger.error(f"Failed to calculate ML multiplier: {e}")
            return 1.0
    
    async def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()