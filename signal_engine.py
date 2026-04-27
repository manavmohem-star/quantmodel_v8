"""
Signal Engine for quantmodel v8
Computes live Order Book Imbalance (OBI), merges with cached AI/Regime state
to output quant_score. Pure math, no I/O.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class SignalEngine:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.signal_config = config.get('signal_engine', {})
        self.ob_threshold = self.signal_config.get('order_book_imbalance_threshold', 0.2)
        self.funding_threshold = self.signal_config.get('funding_rate_mean_reversion_threshold', 0.0001)
        self.regime_threshold = self.signal_config.get('regime_change_threshold', 0.7)
        
    def calculate_obi(self, order_book: Dict[str, Any], top_n: int = 5) -> float:
        """
        Calculate Order Book Imbalance (OBI)
        OBI = (sum of top N bid volumes) / (sum of top N ask volumes)
        Returns ratio where >1 indicates bid pressure, <1 indicates ask pressure
        """
        try:
            bids = order_book.get('bids', [])
            asks = order_book.get('asks', [])
            
            if not bids or not asks:
                return 1.0  # Neutral
            
            # Get top N levels (or all if less than N)
            top_bids = bids[:min(top_n, len(bids))]
            top_asks = asks[:min(top_n, len(asks))]
            
            bid_volume = sum(level[1] for level in top_bids)  # level[1] is volume
            ask_volume = sum(level[1] for level in top_asks)
            
            if ask_volume == 0:
                return float('inf') if bid_volume > 0 else 1.0
            
            obi = bid_volume / ask_volume
            return obi
            
        except Exception as e:
            logger.error(f"Error calculating OBI: {e}")
            return 1.0
    
    def calculate_obi_signal(self, obi_ratio: float) -> float:
        """
        Convert OBI ratio to normalized signal [-1, 1]
        Where:
        - Positive signal = bid pressure (bullish)
        - Negative signal = ask pressure (bearish)
        - Zero = balanced
        """
        try:
            # Transform ratio to [-1, 1] range
            # OBI = 1 (balanced) -> signal = 0
            # OBI > 1 -> positive signal, OBI < 1 -> negative signal
            if obi_ratio == 1.0:
                return 0.0
            elif obi_ratio > 1.0:
                # Bid pressure: scale from 0 to 1 as OBI goes from 1 to threshold
                excess = min(obi_ratio - 1.0, self.ob_threshold)
                signal = excess / self.ob_threshold
            else:
                # Ask pressure: scale from 0 to -1 as OBI goes from 1 to 1/threshold
                deficit = min(1.0 - obi_ratio, 1.0 - 1.0/self.ob_threshold if self.ob_threshold > 1 else 0.5)
                signal = -deficit / self.ob_threshold
            
            return max(-1.0, min(1.0, signal))
            
        except Exception as e:
            logger.error(f"Error calculating OBI signal: {e}")
            return 0.0
    
    def calculate_funding_rate_signal(self, current_rate: float, 
                                    historical_rates: list) -> float:
        """
        Calculate Funding Rate Mean Reversion signal
        Z-score of current funding rate vs historical mean/std
        Signal: negative when Z > 2 (over-leveraged longs unwinding -> fade them)
        """
        try:
            if len(historical_rates) < 2:
                return 0.0
            
            mean_rate = np.mean(historical_rates)
            std_rate = np.std(historical_rates)
            
            if std_rate == 0:
                return 0.0
            
            z_score = (current_rate - mean_rate) / std_rate
            
            # Convert Z-score to signal: 
            # When Z > 2.0, over-leveraged longs -> expect price decrease (negative signal)
            # When Z < -2.0, over-leveraged shorts -> expect price increase (positive signal)
            if abs(z_score) < 2.0:
                # Within normal range, weak signal proportional to Z-score
                signal = -z_score * 0.5  # Negative because we fade extreme readings
            else:
                # Extreme reading, strong fade signal
                signal = -np.sign(z_score) * min(abs(z_score) / 2.0, 1.0)
            
            return max(-1.0, min(1.0, signal))
            
        except Exception as e:
            logger.error(f"Error calculating funding rate signal: {e}")
            return 0.0
    
    def calculate_quant_score(self, obi_signal: float, 
                            funding_signal: float,
                            regime_state: str,
                            ai_multiplier: float = 1.0,
                            ai_veto: bool = False) -> Dict[str, Any]:
        """
        Calculate final quant_score by combining all signals
        Returns dict with score and components
        """
        try:
            # Regime conditioning
            regime_multiplier = 1.0
            if regime_state == "trending":
                # In trending regime, OBI spike = continuation signal
                regime_multiplier = 1.0
            elif regime_state == "mean_reverting":
                # In mean-reverting regime, OBI spike = fade signal
                regime_multiplier = -1.0
            else:  # uncertain
                regime_multiplier = 0.5  # Reduced confidence
            
            # Apply regime conditioning to OBI signal
            conditioned_obi = obi_signal * regime_multiplier
            
            # Combine signals (weighted average)
            # Weights can be configured, using equal weights for now
            obi_weight = 0.4
            funding_weight = 0.4
            regime_weight = 0.2  # Actually applied through conditioning above
            
            raw_score = (obi_weight * conditioned_obi + 
                        funding_weight * funding_signal)
            
            # Apply AI modifier
            if ai_veto:
                final_score = 0.0  # Veto cancels the signal
                veto_reason = "AI veto applied"
            else:
                final_score = raw_score * ai_multiplier
                veto_reason = None
            
            # Ensure score is in [-1, 1] range
            final_score = max(-1.0, min(1.0, final_score))
            
            return {
                'quant_score': final_score,
                'components': {
                    'obi_signal': obi_signal,
                    'funding_signal': funding_signal,
                    'regime_state': regime_state,
                    'regime_multiplier': regime_multiplier,
                    'conditioned_obi': conditioned_obi,
                    'ai_multiplier': ai_multiplier,
                    'ai_veto': ai_veto,
                    'raw_score': raw_score if not ai_veto else 0.0
                },
                'veto_reason': veto_reason,
                'signal_strength': abs(final_score)
            }
            
        except Exception as e:
            logger.error(f"Error calculating quant score: {e}")
            return {
                'quant_score': 0.0,
                'components': {},
                'veto_reason': f"Error: {str(e)}",
                'signal_strength': 0.0
            }

# Example usage and testing
if __name__ == "__main__":
    import yaml
    
    # Test the signal engine
    def test_signal_engine():
        # Load config
        try:
            with open('config.yaml', 'r') as f:
                config = yaml.safe_load(f)
        except FileNotFoundError:
            # Default config for testing
            config = {
                'signal_engine': {
                    'order_book_imbalance_threshold': 0.2,
                    'funding_rate_mean_reversion_threshold': 0.0001,
                    'regime_change_threshold': 0.7
                }
            }
        
        engine = SignalEngine(config)
        
        # Test OBI calculation
        test_order_book = {
            'bids': [[100.0, 10], [99.5, 20], [99.0, 15]],
            'asks': [[100.5, 8], [101.0, 12], [101.5, 18]]
        }
        
        obi_ratio = engine.calculate_obi(test_order_book, top_n=2)
        obi_signal = engine.calculate_obi_signal(obi_ratio)
        
        print(f"OBI Ratio: {obi_ratio:.3f}")
        print(f"OBI Signal: {obi_signal:.3f}")
        
        # Test funding rate signal
        historical_rates = [0.0001, 0.0002, -0.0001, 0.0003, -0.0002]
        current_rate = 0.0008  # High funding rate
        
        funding_signal = engine.calculate_funding_rate_signal(current_rate, historical_rates)
        print(f"Funding Rate Signal: {funding_signal:.3f}")
        
        # Test quant score
        result = engine.calculate_quant_score(
            obi_signal=obi_signal,
            funding_signal=funding_signal,
            regime_state="trending",
            ai_multiplier=1.0,
            ai_veto=False
        )
        
        print(f"Quant Score: {result['quant_score']:.3f}")
        print(f"Components: {result['components']}")
    
    test_signal_engine()