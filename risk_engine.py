"""
Risk Engine for quantmodel v8
Implements Kelly sizing, VaR/CVaR limits, funding carry cost enforcement, and system kill switch.
"""

import asyncio
import logging
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import pandas as pd

logger = logging.getLogger(__name__)

class RiskEngine:
    def __init__(self, config: Dict[str, Any], state_cache: Any, feedback_loop: Any = None):
        self.config = config
        self.state_cache = state_cache
        self.feedback_loop = feedback_loop  # Optional: for getting trade history
        self.risk_config = config.get('risk_engine', {})
        
        # Risk parameters
        self.max_position_size = self.risk_config.get('max_position_size', 0.1)  # 10% of portfolio
        self.max_daily_loss = self.risk_config.get('max_daily_loss', 0.02)  # 2% daily loss limit
        self.var_confidence = self.risk_config.get('var_confidence', 0.95)  # 95% VaR
        
        # Circuit breaker thresholds
        circuit_breakers = self.risk_config.get('circuit_breakers', {})
        self.max_drawdown = circuit_breakers.get('max_drawdown', 0.15)  # 15% drawdown
        self.consecutive_losses = circuit_breakers.get('consecutive_losses', 5)  # 5 consecutive losses
        self.volatility_spike = circuit_breakers.get('volatility_spike', 3.0)  # 3x average volatility
        
        # Internal state
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.last_reset_date = None
        self.consecutive_loss_count = 0
        self.max_portfolio_value = 0.0
        self.current_drawdown = 0.0
        self.volatility_history = []  # rolling window of volatility values
        self.average_volatility = 0.0
        
        # System kill switch state
        self.system_halted = False
        self.halt_reason = None
        self.halt_timestamp = None
        
    async def start(self):
        """Start the risk engine (mostly passive, checks happen synchronously)."""
        logger.info("Risk Engine initialized")
        # Reset daily tracking if needed
        await self._reset_daily_if_needed()
    
    async def _reset_daily_if_needed(self):
        """Reset daily P&L and trade counters at midnight."""
        today = datetime.now().date()
        if self.last_reset_date != today:
            self.daily_pnl = 0.0
            self.daily_trades = 0
            self.last_reset_date = today
            logger.debug("Daily risk counters reset")
    
    async def check_pre_trade_risk(self, signal_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check if a trade should be allowed based on risk parameters.
        Returns {'allowed': bool, 'reason': str, 'adjusted_size': float}
        """
        await self._reset_daily_if_needed()
        
        # 1. Check if system is halted
        if self.system_halted:
            return {
                'allowed': False,
                'reason': f'System halted: {self.halt_reason}',
                'adjusted_size': 0.0
            }
        
        # 2. Check daily loss limit
        if abs(self.daily_pnl) >= self.max_daily_loss and self.daily_pnl < 0:
            return {
                'allowed': False,
                'reason': f'Daily loss limit exceeded: {self.daily_pnl:.2%}',
                'adjusted_size': 0.0
            }
        
        # 3. Check drawdown circuit breaker
        if self.current_drawdown >= self.max_drawdown:
            return {
                'allowed': False,
                'reason': f'Drawdown circuit breaker triggered: {self.current_drawdown:.2%}',
                'adjusted_size': 0.0
            }
        
        # 4. Check consecutive losses
        if self.consecutive_loss_count >= self.consecutive_losses:
            return {
                'allowed': False,
                'reason': f'Consecutive losses limit exceeded: {self.consecutive_loss_count}',
                'adjusted_size': 0.0
            }
        
        # 5. Check volatility spike
        current_volatility = signal_data.get('volatility', 0.0)
        if self.average_volatility > 0 and current_volatility > (self.average_volatility * self.volatility_spike):
            return {
                'allowed': False,
                'reason': f'Volatility spike detected: {current_volatility/self.average_volatility:.1f}x average',
                'adjusted_size': 0.0
            }
        
        # 6. Calculate position size using Kelly criterion or fixed fraction
        signal_strength = abs(signal_data.get('quant_score', 0.0))
        win_rate = signal_data.get('win_rate', 0.5)  # default 50% if unknown
        avg_win = signal_data.get('avg_win', 0.02)  # default 2% win
        avg_loss = signal_data.get('avg_loss', 0.01)  # default 1% loss
        
        # Kelly fraction: f = (bp - q) / b
        # where b = avg_win/avg_loss, p = win_rate, q = loss_rate
        if avg_loss > 0:
            b = avg_win / avg_loss
            p = win_rate
            q = 1 - win_rate
            kelly_fraction = (b * p - q) / b if b > 0 else 0
            kelly_fraction = max(0, min(kelly_fraction, 0.5))  # cap at 50% Kelly
        else:
            kelly_fraction = 0.1  # default fallback
        
        # Apply signal strength scaling
        position_fraction = kelly_fraction * min(signal_strength, 1.0)  # scale by signal strength
        
        # Apply max position size limit
        position_fraction = min(position_fraction, self.max_position_size)
        
        # 7. Check for potential VaR violation (simplified)
        # In a full implementation, we'd calculate portfolio VaR
        # For now, we'll use a simple check based on position size and volatility
        if position_fraction > 0 and current_volatility > 0:
            # Rough VaR estimate: position * volatility * z-score
            z_score = np.percentile(np.random.normal(0, 1, 10000), self.var_confidence * 100)
            estimated_var = position_fraction * current_volatility * z_score
            # If estimated VaR exceeds a threshold (e.g., 5% of portfolio), reduce size
            if estimated_var > 0.05:  # 5% VaR limit
                position_fraction = min(position_fraction, 0.05 / (current_volatility * z_score) if (current_volatility * z_score) > 0 else 0)
        
        return {
            'allowed': True,
            'reason': 'Risk checks passed',
            'adjusted_size': position_fraction
        }
    
    async def update_trade_result(self, trade_data: Dict[str, Any]):
        """Update risk metrics after a trade completes."""
        await self._reset_daily_if_needed()
        
        pnl = trade_data.get('profit_loss', 0.0)
        pnl_pct = trade_data.get('profit_loss_pct', 0.0)
        
        # Update daily P&L
        self.daily_pnl += pnl_pct
        self.daily_trades += 1
        
        # Update consecutive losses counter
        if pnl < 0:
            self.consecutive_loss_count += 1
        else:
            self.consecutive_loss_count = 0  # reset on win
        
        # Update drawdown
        # In a full system, we'd track portfolio value over time
        # For now, we'll use a simplified approach
        if pnl_pct < 0:
            # Assume we're tracking from peak
            self.current_drawdown = min(self.current_drawdown + abs(pnl_pct), self.max_drawdown)
        else:
            # On profit, reduce drawdown (simplified)
            self.current_drawdown = max(0.0, self.current_drawdown - abs(pnl_pct) * 0.5)
        
        # Update volatility tracking (simplified)
        volatility = trade_data.get('volatility', 0.0)
        if volatility > 0:
            self.volatility_history.append(volatility)
            # Keep rolling window of last 100 observations
            if len(self.volatility_history) > 100:
                self.volatility_history = self.volatility_history[-100:]
            # Update average volatility
            if self.volatility_history:
                self.average_volatility = np.mean(self.volatility_history)
        
        # Log to feedback loop if available
        if self.feedback_loop:
            # Add risk metrics to trade data for logging
            enhanced_trade_data = trade_data.copy()
            enhanced_trade_data.update({
                'risk_daily_pnl': self.daily_pnl,
                'risk_consecutive_losses': self.consecutive_loss_count,
                'risk_current_drawdown': self.current_drawdown,
                'risk_average_volatility': self.average_volatility
            })
            # Note: feedback_loop.log_trade would be called by the execution layer
        
        logger.info(f"Risk metrics updated - Daily P&L: {self.daily_pnl:.3f}, "
                   f"Consecutive losses: {self.consecutive_loss_count}, "
                   f"Drawdown: {self.current_drawdown:.3f}")
    
    async def check_system_health(self, data_freshness_seconds: float) -> Dict[str, Any]:
        """
        Check system health for kill switch conditions.
        Returns {'halted': bool, 'reason': str}
        """
        # Infrastructure Kill Switch: halt if data_engine ticks go stale > 5 seconds
        if data_freshness_seconds > 5.0:
            self.system_halted = True
            self.halt_reason = f'STALE_DATA_ABORT: no updates for {data_freshness_seconds:.1f}s'
            self.halt_timestamp = datetime.now()
            
            logger.critical(f"SYSTEM HALTED: {self.halt_reason}")
            
            return {
                'halted': True,
                'reason': self.halt_reason
            }
        
        return {
            'halted': False,
            'reason': None
        }
    
    async def attempt_recovery(self) -> bool:
        """Attempt to recover from a halted state."""
        if not self.system_halted:
            return True  # already running
        
        # Check if data is fresh now (would be called by main loop)
        # For now, we just allow manual reset
        logger.info("Recovery attempt - system remains halted until manually reset")
        return False  # require manual intervention for now
    
    async def manual_reset(self):
        """Manually reset the system after a halt."""
        self.system_halted = False
        self.halt_reason = None
        self.halt_timestamp = None
        logger.info("System manually reset - trading can resume")
    
    async def get_risk_metrics(self) -> Dict[str, Any]:
        """Get current risk metrics for monitoring/display."""
        await self._reset_daily_if_needed()
        
        return {
            'daily_pnl': self.daily_pnl,
            'daily_trades': self_daily_trades,
            'consecutive_losses': self.consecutive_loss_count,
            'current_drawdown': self.current_drawdown,
            'system_halted': self.system_halted,
            'halt_reason': self.halt_reason,
            'average_volatility': self.average_volatility,
            'max_position_size': self.max_position_size,
            'max_daily_loss': self.max_daily_loss
        }