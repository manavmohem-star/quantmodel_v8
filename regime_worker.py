"""
Regime Worker for quantmodel v8
Calculates Hurst exponent + vol to classify market regime every 5-15 mins.
Writes trending, mean_reverting, uncertain to cache.
"""

import asyncio
import logging
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import pandas as pd

logger = logging.getLogger(__name__)

class RegimeWorker:
    def __init__(self, config: Dict[str, Any], state_cache: Any, data_engine: Any = None):
        self.config = config
        self.state_cache = state_cache
        self.data_engine = data_engine  # Optional: for getting latest data
        self.regime_config = config.get('regime_worker', {})
        
        # Settings
        self.retrain_interval = self.regime_config.get('retrain_interval', 24)  # hours
        self.features = self.regime_config.get('features', ['volatility', 'volume', 'spread', 'funding_rate', 'price_change'])
        self.n_regimes = self.regime_config.get('n_regimes', 3)
        self.lookback_period = self.regime_config.get('lookback_period', 100)  # number of periods
        
        # Internal state
        self.last_analysis = None
        self.regime_history = []  # list of (timestamp, regime, probabilities)
        self.running = False
        
        # For Hurst exponent calculation
        self.hurst_window = self.regime_config.get('hurst_window', 100)
        
    async def start(self):
        """Start the regime worker background loop."""
        self.running = True
        logger.info("Regime Worker started")
        
        try:
            while self.running:
                await self._analysis_cycle()
                # Sleep for a period (e.g., 5-15 minutes, configurable)
                sleep_interval = self.regime_config.get('analysis_interval', 600)  # default 10 minutes
                await asyncio.sleep(sleep_interval)
        except asyncio.CancelledError:
            logger.info("Regime Worker cancelled")
        except Exception as e:
            logger.error(f"Regime Worker error: {e}")
    
    async def stop(self):
        """Stop the regime worker."""
        self.running = False
    
    async def _analysis_cycle(self):
        """Perform one cycle of regime analysis."""
        try:
            logger.info("Starting regime analysis cycle")
            
            # 1. Get recent market data (from data_engine or state_cache)
            market_data = await self._get_market_data()
            
            if market_data is None or len(market_data) < self.lookback_period:
                logger.warning(f"Insufficient data for regime analysis: {len(market_data) if market_data is not None else 0} points")
                # Set uncertain regime as fallback
                await self.state_cache.set('regime', {
                    'timestamp': datetime.now().isoformat(),
                    'regime': 'uncertain',
                    'probabilities': {'trending': 0.33, 'mean_reverting': 0.33, 'uncertain': 0.34},
                    'hurst_exponent': 0.5,
                    'volatility': 0.0
                })
                return
            
            # 2. Calculate features
            features_df = self._calculate_features(market_data)
            
            # 3. Calculate Hurst exponent
            hurst_exponent = self._calculate_hurst_exponent(market_data['close'].values if 'close' in market_data.columns else market_data.iloc[:, 0].values)
            
            # 4. Classify regime (simplified: using Hurst and volatility)
            regime, probabilities = self._classify_regime(features_df, hurst_exponent)
            
            # 5. Update state cache
            await self.state_cache.set('regime', {
                'timestamp': datetime.now().isoformat(),
                'regime': regime,
                'probabilities': probabilities,
                'hurst_exponent': hurst_exponent,
                'volatility': features_df['volatility'].iloc[-1] if 'volatility' in features_df.columns else 0.0
            })
            
            # 6. Update history
            self.regime_history.append((datetime.now(), regime, probabilities))
            # Keep only last 1000 entries
            if len(self.regime_history) > 1000:
                self.regime_history = self.regime_history[-1000:]
            
            logger.info(f"Regime analysis complete - regime: {regime}, Hurst: {hurst_exponent:.3f}")
            
        except Exception as e:
            logger.error(f"Regime analysis cycle failed: {e}")
            # Set error state
            await self.state_cache.set('regime', {
                'timestamp': datetime.now().isoformat(),
                'regime': 'uncertain',
                'error': str(e),
                'probabilities': {'trending': 0.33, 'mean_reverting': 0.33, 'uncertain': 0.34}
            })
    
    async def _get_market_data(self) -> Optional[pd.DataFrame]:
        """Get recent market data for analysis."""
        try:
            # Try to get from data_engine if available
            if self.data_engine and hasattr(self.data_engine, 'get_recent_data'):
                data = self.data_engine.get_recent_data(self.lookback_period)
                if data is not None:
                    return data
            
            # Otherwise, try to get from state_cache (if other components store data there)
            # For now, we'll simulate or use a placeholder. In a real system, this would come from the data engine.
            # Since we don't have a direct data source, we'll return None to trigger the fallback.
            # In practice, the regime worker would get data from the data_engine or a shared cache.
            logger.warning("No data source available for regime worker")
            return None
            
        except Exception as e:
            logger.error(f"Failed to get market data: {e}")
            return None
    
    def _calculate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate features for regime detection."""
        features = pd.DataFrame(index=df.index)
        
        # Ensure we have required columns
        if 'close' not in df.columns and len(df.columns) > 0:
            # Use first column as price
            df = df.rename(columns={df.columns[0]: 'close'})
        
        if 'close' in df.columns:
            # Returns
            features['returns'] = df['close'].pct_change()
            
            # Volatility (rolling std of returns)
            features['volatility'] = features['returns'].rolling(window=20).std()
            
            # Price change (over lookback period)
            features['price_change'] = df['close'].pct_change(periods=10)
            
            # Volume (if available)
            if 'volume' in df.columns:
                features['volume'] = df['volume']
                features['volume_change'] = df['volume'].pct_change()
            else:
                features['volume'] = 1.0  # placeholder
                features['volume_change'] = 0.0
            
            # Spread (if we have high/low)
            if 'high' in df.columns and 'low' in df.columns:
                features['spread'] = (df['high'] - df['low']) / df['close']
            else:
                features['spread'] = 0.0  # placeholder
            
            # Funding rate (if available, otherwise 0)
            if 'funding_rate' in df.columns:
                features['funding_rate'] = df['funding_rate']
            else:
                features['funding_rate'] = 0.0
        
        # Drop NaN values
        features = features.dropna()
        
        return features
    
    def _calculate_hurst_exponent(self, ts: np.ndarray) -> float:
        """Calculate the Hurst exponent of a time series."""
        try:
            # Ensure we have enough data
            if len(ts) < self.hurst_window:
                return 0.5  # random walk
            
            # Use the last hurst_window points
            ts = ts[-self.hurst_window:]
            
            # Method: Rescaled Range (R/S) analysis
            n = len(ts)
            if n < 2:
                return 0.5
            
            # Divide the time series into chunks of different sizes
            chunk_sizes = [2**i for i in range(1, int(np.log2(n)) + 1)]
            if len(chunk_sizes) < 2:
                return 0.5
            
            rs_values = []
            for size in chunk_sizes:
                # Number of chunks
                n_chunks = n // size
                if n_chunks < 2:
                    continue
                
                # Calculate R/S for each chunk
                rs_chunk = []
                for i in range(n_chunks):
                    chunk = ts[i*size:(i+1)*size]
                    mean_chunk = np.mean(chunk)
                    # Cumulative deviations
                    cum_deviations = np.cumsum(chunk - mean_chunk)
                    # Range
                    R = np.max(cum_deviations) - np.min(cum_deviations)
                    # Standard deviation
                    S = np.std(chunk)
                    if S > 0:
                        rs_chunk.append(R / S)
                
                if rs_chunk:
                    rs_values.append(np.mean(rs_chunk))
            
            if len(rs_values) < 2:
                return 0.5
            
            # Fit log(R/S) vs log(chunk_size)
            log_chunk_sizes = np.log([chunk_sizes[i] for i in range(len(rs_values))])
            log_rs = np.log(rs_values)
            
            # Linear regression
            hurst = np.polyfit(log_chunk_sizes, log_rs, 1)[0]
            
            # Clamp to reasonable range
            return max(0.0, min(1.0, hurst))
            
        except Exception as e:
            logger.warning(f"Hurst exponent calculation failed: {e}")
            return 0.5  # random walk
    
    def _classify_regime(self, features_df: pd.DataFrame, hurst_exponent: float) -> tuple[str, Dict[str, float]]:
        """Classify market regime based on Hurst exponent and other features."""
        try:
            # Get latest feature values
            latest = features_df.iloc[-1] if len(features_df) > 0 else pd.Series()
            
            # Volatility regime (high/low)
            vol = latest.get('volatility', 0.0)
            vol_threshold = np.percentile(features_df['volatility'].dropna(), 75) if 'volatility' in features_df.columns and len(features_df['volatility'].dropna()) > 0 else 0.01
            high_vol = vol > vol_threshold
            
            # Regime classification logic:
            # Hurst > 0.5 + trending tendency -> trending
            # Hurst < 0.5 + mean-reverting tendency -> mean_reverting
            # Otherwise uncertain
            
            # We'll use a simple probabilistic approach
            # Probability of trending increases with Hurst > 0.5
            # Probability of mean_reverting increases with Hurst < 0.5
            # Adjust for volatility (high volatility can indicate trending or mean-reverting depending on context)
            
            # Base probabilities from Hurst
            if hurst_exponent > 0.5:
                # Trending tendency
                prob_trending = 0.5 + (hurst_exponent - 0.5)  # 0.5 to 1.0
                prob_mean_reverting = 0.5 - (hurst_exponent - 0.5)  # 0.5 to 0.0
            else:
                # Mean-reverting tendency
                prob_mean_reverting = 0.5 + (0.5 - hurst_exponent)  # 0.5 to 1.0
                prob_trending = 0.5 - (0.5 - hurst_exponent)  # 0.5 to 0.0
            
            # Adjust for volatility: high volatility can increase both but we'll adjust slightly
            if high_vol:
                # In high volatility, we might be more uncertain or trending (depending on other factors)
                # For simplicity, we'll increase uncertain probability slightly
                prob_uncertain = 0.2
                # Renormalize the other two
                total_other = prob_trending + prob_mean_reverting
                if total_other > 0:
                    prob_trending = prob_trending / total_other * (1 - prob_uncertain)
                    prob_mean_reverting = prob_mean_reverting / total_other * (1 - prob_uncertain)
                else:
                    prob_trending = 0.4
                    prob_mean_reverting = 0.4
            else:
                prob_uncertain = 0.1  # base uncertain
                # Renormalize
                total_other = prob_trending + prob_mean_reverting
                if total_other > 0:
                    prob_trending = prob_trending / total_other * (1 - prob_uncertain)
                    prob_mean_reverting = prob_mean_reverting / total_other * (1 - prob_uncertain)
                else:
                    prob_trending = 0.45
                    prob_mean_reverting = 0.45
            
            # Ensure probabilities sum to 1
            total = prob_trending + prob_mean_reverting + prob_uncertain
            prob_trending /= total
            prob_mean_reverting /= total
            prob_uncertain /= total
            
            # Determine the most likely regime
            if prob_trending > prob_mean_reverting and prob_trending > prob_uncertain:
                regime = 'trending'
            elif prob_mean_reverting > prob_trending and prob_mean_reverting > prob_uncertain:
                regime = 'mean_reverting'
            else:
                regime = 'uncertain'
            
            probabilities = {
                'trending': float(prob_trending),
                'mean_reverting': float(prob_mean_reverting),
                'uncertain': float(prob_uncertain)
            }
            
            return regime, probabilities
            
        except Exception as e:
            logger.error(f"Regime classification failed: {e}")
            return 'uncertain', {'trending': 0.33, 'mean_reverting': 0.33, 'uncertain': 0.34}
