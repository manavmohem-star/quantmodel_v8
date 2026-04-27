"""
Execution Engine for quantmodel v8
Implements marketable-limit IOC logic, slippage tracking, fill simulation.
Feeds actual slippage back to limit price offsets.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import numpy as np

logger = logging.getLogger(__name__)

class ExecutionEngine:
    def __init__(self, config: Dict[str, Any], state_cache: Any, risk_engine: Any = None):
        self.config = config
        self.state_cache = state_cache
        self.risk_engine = risk_engine  # Optional: for risk checks
        self.execution_config = config.get('execution', {})
        
        # Execution parameters
        self.default_order_type = self.execution_config.get('default_order_type', 'limit')
        self.slippage_tolerance = self.execution_config.get('slippage_tolerance', 5)  # basis points
        self.max_order_size_adv = self.execution_config.get('max_order_size_adv', 0.1)  # 10% of ADV
        self.rebalance_interval = self.execution_config.get('rebalance_interval', 60)  # seconds
        
        # Internal state
        self.pending_orders = {}  # order_id -> order_details
        self.filled_orders = []   # list of filled orders
        self.slippage_history = []  # track slippage for feedback
        self.average_slippage_bps = 0.0  # average slippage in basis points
        self.last_rebalance = None
        
        # Simulation mode (for testing without real broker)
        self.simulation_mode = self.execution_config.get('simulation_mode', True)
        self.simulated_latency_ms = self.execution_config.get('simulated_latency_ms', 10)
        
    async def start(self):
        """Start the execution engine."""
        logger.info("Execution Engine started")
        self.last_rebalance = datetime.now()
    
    async def stop(self):
        """Stop the execution engine and cancel pending orders."""
        logger.info("Stopping Execution Engine")
        # Cancel all pending orders
        for order_id in list(self.pending_orders.keys()):
            await self.cancel_order(order_id)
    
    async def execute_signal(self, signal_data: Dict[str, Any], 
                           market_data: Dict[str, Any],
                           portfolio_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a trading signal based on current market and portfolio state.
        Returns execution result with order details.
        """
        try:
            logger.info(f"Executing signal: {signal_data}")
            
            # 1. Risk check (if risk engine available)
            if self.risk_engine:
                risk_check = await self.risk_engine.check_pre_trade_risk(signal_data)
                if not risk_check['allowed']:
                    logger.warning(f"Trade blocked by risk engine: {risk_check['reason']}")
                    return {
                        'status': 'REJECTED',
                        'reason': risk_check['reason'],
                        'order_id': None
                    }
                # Adjust signal size based on risk check
                signal_data = signal_data.copy()
                signal_data['intended_fraction'] = risk_check['adjusted_size']
            
            # 2. Determine order parameters
            symbol = signal_data.get('symbol', 'UNKNOWN')
            side = signal_data.get('side', 'BUY')  # BUY or SELL
            signal_strength = abs(signal_data.get('quant_score', 0.0))
            intended_fraction = signal_data.get('intended_fraction', 0.01)  # default 1%
            
            # 3. Get market data for pricing
            mid_price = market_data.get('mid_price', 0.0)
            bid_price = market_data.get('bid_price', 0.0)
            ask_price = market_data.get('ask_price', 0.0)
            volatility = market_data.get('volatility', 0.0)
            
            if mid_price <= 0:
                # Fallback to bid/ask midpoint
                if bid_price > 0 and ask_price > 0:
                    mid_price = (bid_price + ask_price) / 2
                else:
                    logger.error("Invalid market data for pricing")
                    return {
                        'status': 'REJECTED',
                        'reason': 'Invalid market data',
                        'order_id': None
                    }
            
            # 4. Calculate slippage-adjusted limit price
            # Marketable-limit IOC: post at or inside the spread with immediate-or-cancel
            slippage_bps = await self._get_adaptive_slippage(signal_strength, volatility)
            
            if side.upper() == 'BUY':
                # For buy orders: limit price = ask_price - slippage (to increase fill probability)
                # But ensure we don't cross the spread (marketable limit)
                limit_price = ask_price - (ask_price * slippage_bps / 10000)
                # Ensure limit_price >= bid_price (marketable condition)
                limit_price = max(limit_price, bid_price)
            else:  # SELL
                # For sell orders: limit price = bid_price + slippage (to increase fill probability)
                limit_price = bid_price + (bid_price * slippage_bps / 10000)
                # Ensure limit_price <= ask_price (marketable condition)
                limit_price = min(limit_price, ask_price)
            
            # 5. Calculate order size
            # In a real system, this would be based on portfolio value and position limits
            # For now, we'll use a simplified approach
            portfolio_value = portfolio_state.get('total_value', 100000.0)  # default $100k
            order_value = portfolio_value * intended_fraction
            quantity = order_value / mid_price if mid_price > 0 else 0
            
            # Apply max order size based on average daily volume (simplified)
            # In practice, we'd get ADV from market data
            adv_estimate = portfolio_value * 0.5  # placeholder: assume 50% daily turnover
            max_quantity_by_adv = (adv_estimate * self.max_order_size_adv) / mid_price if mid_price > 0 else 0
            quantity = min(quantity, max_quantity_by_adv)
            
            if quantity <= 0:
                return {
                    'status': 'REJECTED',
                    'reason': 'Calculated quantity is zero or negative',
                    'order_id': None
                }
            
            # 6. Create and submit order
            order_id = await self._submit_order(
                symbol=symbol,
                side=side,
                quantity=quantity,
                order_type='limit',  # marketable-limit
                price=limit_price,
                time_in_force='IOC',  # Immediate-Or-Cancel
                client_order_id=f"quantmodel_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            )
            
            if not order_id:
                return {
                    'status': 'FAILED',
                    'reason': 'Order submission failed',
                    'order_id': None
                }
            
            # 7. Monitor order for fill (in real system, this would be event-driven)
            # For simulation, we'll immediate fill or simulate latency
            if self.simulation_mode:
                await asyncio.sleep(self.simulated_latency_ms / 1000.0)  # simulate latency
                fill_result = await self._simulate_fill(order_id, market_data)
            else:
                # In real system, we'd wait for exchange callbacks/order status updates
                fill_result = await self._wait_for_order_fill(order_id, timeout_seconds=5)
            
            # 8. Process fill result
            if fill_result['status'] == 'FILLED':
                # Calculate actual slippage
                actual_slippage_bps = self._calculate_slippage(
                    intended_price=limit_price,
                    filled_price=fill_result['average_price'],
                    side=side
                )
                
                # Update slippage history for feedback
                self.slippage_history.append(actual_slippage_bps)
                if len(self.slippage_history) > 100:
                    self.slippage_history = self.slippage_history[-100:]
                
                # Update average slippage (exponential moving average)
                if self.average_slippage_bps == 0:
                    self.average_slippage_bps = actual_slippage_bps
                else:
                    # 10% weight on new observation
                    self.average_slippage_bps = 0.9 * self.average_slippage_bps + 0.1 * actual_slippage_bps
                
                # Create fill record
                fill_record = {
                    'order_id': order_id,
                    'symbol': symbol,
                    'side': side,
                    'quantity': fill_result['filled_quantity'],
                    'filled_price': fill_result['average_price'],
                    'intended_price': limit_price,
                    'slippage_bps': actual_slippage_bps,
                    'timestamp': datetime.now(),
                    'order_type': 'limit',
                    'time_in_force': 'IOC',
                    'status': 'FILLED'
                }
                
                self.filled_orders.append(fill_record)
                # Keep only recent fills
                if len(self.filled_orders) > 1000:
                    self.filled_orders = self.filled_orders[-1000:]
                
                logger.info(f"Order filled: {symbol} {side} {fill_result['filled_quantity']:.6f} @ {fill_result['average_price']:.2f} "
                           f"(slippage: {actual_slippage_bps:.1f} bps)")
                
                return {
                    'status': 'FILLED',
                    'order_id': order_id,
                    'filled_quantity': fill_result['filled_quantity'],
                    'filled_price': fill_result['average_price'],
                    'intended_price': limit_price,
                    'slippage_bps': actual_slippage_bps,
                    'average_slippage_bps': self.average_slippage_bps,
                    'order_details': fill_record
                }
            else:
                # Order not filled (cancelled, rejected, etc.)
                logger.info(f"Order not filled: {fill_result['status']} - {fill_result.get('reason', '')}")
                
                # Remove from pending orders
                if order_id in self.pending_orders:
                    del self.pending_orders[order_id]
                
                return {
                    'status': fill_result['status'],
                    'order_id': order_id,
                    'reason': fill_result.get('reason', 'Order not filled'),
                    'slippage_bps': None
                }
                
        except Exception as e:
            logger.error(f"Execution error: {e}")
            return {
                'status': 'ERROR',
                'reason': str(e),
                'order_id': None
            }
    
    async def _submit_order(self, symbol: str, side: str, quantity: float,
                          order_type: str, price: float, time_in_force: str,
                          client_order_id: str) -> Optional[str]:
        """Submit an order to the broker/exchange (or simulate)."""
        try:
            order_id = f"order_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            
            order_details = {
                'order_id': order_id,
                'client_order_id': client_order_id,
                'symbol': symbol,
                'side': side,
                'quantity': quantity,
                'order_type': order_type,
                'price': price,
                'time_in_force': time_in_force,
                'status': 'PENDING',
                'timestamp': datetime.now(),
                'filled_quantity': 0.0,
                'average_price': 0.0
            }
            
            self.pending_orders[order_id] = order_details
            
            if self.simulation_mode:
                # In simulation mode, we consider the order submitted immediately
                logger.debug(f"Simulated order submitted: {order_id}")
            else:
                # In real mode, we'd actually send the order to the exchange
                # This would involve API calls to Alpaca, Binance, etc.
                logger.info(f"Order submitted to exchange: {order_id}")
                # Placeholder for real exchange integration
                pass
            
            return order_id
            
        except Exception as e:
            logger.error(f"Order submission failed: {e}")
            return None
    
    async def _simulate_fill(self, order_id: str, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate order fill for testing purposes."""
        if order_id not in self.pending_orders:
            return {'status': 'UNKNOWN_ORDER', 'reason': 'Order not found'}
        
        order = self.pending_orders[order_id]
        
        # Simple fill simulation: based on how aggressive the limit price is
        bid_price = market_data.get('bid_price', 0.0)
        ask_price = market_data.get('ask_price', 0.0)
        limit_price = order['price']
        side = order['side']
        
        # Determine fill probability
        fill_probability = 0.0
        if side.upper() == 'BUY':
            # Buy order fills if limit_price >= ask_price (marketable or better)
            if limit_price >= ask_price and ask_price > 0:
                fill_probability = 1.0  # marketable or better
            elif limit_price >= bid_price and bid_price > 0:
                # Between bid and ask - partial fill probability
                fill_probability = (limit_price - bid_price) / (ask_price - bid_price) if ask_price > bid_price else 0.5
            else:
                fill_probability = 0.0  # below bid - unlikely to fill
        else:  # SELL
            # Sell order fills if limit_price <= bid_price (marketable or better)
            if limit_price <= bid_price and bid_price > 0:
                fill_probability = 1.0  # marketable or better
            elif limit_price <= ask_price and ask_price > 0:
                # Between ask and bid - partial fill probability
                fill_probability = (ask_price - limit_price) / (ask_price - bid_price) if ask_price > bid_price else 0.5
            else:
                fill_probability = 0.0  # above ask - unlikely to fill
        
        # Add some randomness to simulation
        import random
        fill_probability = max(0.0, min(1.0, fill_probability + random.uniform(-0.1, 0.1)))
        
        if random.random() < fill_probability:
            # Order fills
            filled_quantity = order['quantity']
            # For simulation, assume we get the limit price (or slightly better/worse)
            price_slippage = random.uniform(-0.0005, 0.0005)  # ±5 bps random slippage
            average_price = limit_price * (1 + price_slippage)
            
            # Update order details
            order['status'] = 'FILLED'
            order['filled_quantity'] = filled_quantity
            order['average_price'] = average_price
            
            return {
                'status': 'FILLED',
                'filled_quantity': filled_quantity,
                'average_price': average_price,
                'filled_timestamp': datetime.now()
            }
        else:
            # Order does not fill (expires immediately due to IOC)
            order['status'] = 'EXPIRED'
            return {
                'status': 'EXPIRED',
                'reason': 'Order expired (IOC no liquidity)',
                'filled_quantity': 0.0,
                'average_price': 0.0
            }
    
    async def _wait_for_order_fill(self, order_id: str, timeout_seconds: int = 5) -> Dict[str, Any]:
        """Wait for order fill from exchange (placeholder for real implementation)."""
        # In a real implementation, this would:
        # 1. Subscribe to order status updates from exchange WebSocket
        # 2. Wait for the specific order_id to reach FILLED/CANCELLED/REJECTED state
        # 3. Return the fill details
        
        # For now, we'll simulate a delay and then use simulation logic
        logger.warning("Using simulated fill - real exchange integration not implemented")
        await asyncio.sleep(min(timeout_seconds, 2.0))  # sim delay
        return await self._simulate_fill(order_id, {'bid_price': 0, 'ask_price': 0})  # dummy market data
    
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order."""
        if order_id not in self.pending_orders:
            logger.warning(f"Cannot cancel unknown order: {order_id}")
            return False
        
        try:
            if self.simulation_mode:
                # In simulation, just mark as cancelled
                self.pending_orders[order_id]['status'] = 'CANCELLED'
                logger.debug(f"Simulated order cancelled: {order_id}")
            else:
                # In real mode, send cancel request to exchange
                logger.info(f"Cancelling order on exchange: {order_id}")
                # Placeholder for real exchange integration
                pass
            
            # Remove from pending orders after brief delay to allow for processing
            # In real system, we'd wait for exchange confirmation
            await asyncio.sleep(0.1)
            if order_id in self.pending_orders:
                del self.pending_orders[order_id]
            
            return True
            
        except Exception as e:
            logger.error(f"Order cancellation failed: {e}")
            return False
    
    async def cancel_all_orders(self) -> int:
        """Cancel all pending orders."""
        cancelled = 0
        for order_id in list(self.pending_orders.keys()):
            if await self.cancel_order(order_id):
                cancelled += 1
        logger.info(f"Cancelled {cancelled} orders")
        return cancelled
    
    def _calculate_slippage(self, intended_price: float, filled_price: float, side: str) -> float:
        """Calculate slippage in basis points."""
        if intended_price <= 0 or filled_price <= 0:
            return 0.0
        
        # Slippage = (filled_price - intended_price) / intended_price * 10000
        # For BUY: positive slippage means we paid more (bad)
        # For SELL: positive slippage means we received less (bad)
        raw_slippage = (filled_price - intended_price) / intended_price * 10000
        
        # Adjust sign so positive slippage is always bad (cost)
        if side.upper() == 'BUY':
            slippage_bps = raw_slippage  # positive = paid more = bad
        else:  # SELL
            slippage_bps = -raw_slippage  # flip sign so positive = received less = bad
        
        return slippage_bps
    
    async def _get_adaptive_slippage(self, signal_strength: float, volatility: float) -> float:
        """Get adaptive slippage based on signal strength and volatility."""
        base_slippage = self.slippage_tolerance  # from config
        
        # Increase slippage tolerance for weaker signals (more patient)
        # Decrease slippage tolerance for stronger signals (more aggressive)
        signal_factor = 1.0 + (1.0 - signal_strength)  # 1.0 to 2.0 as signal goes from 1.0 to 0.0
        
        # Increase slippage tolerance in high volatility (need to be more aggressive to fill)
        vol_factor = 1.0 + min(volatility * 100, 1.0)  # up to 2x in high vol
        
        # Combine factors
        adaptive_slippage = base_slippage * signal_factor * vol_factor
        
        # Apply reasonable bounds
        return max(1.0, min(20.0, adaptive_slippage))  # 1 to 20 bps
    
    async def get_execution_metrics(self) -> Dict[str, Any]:
        """Get execution metrics for monitoring/display."""
        return {
            'pending_orders': len(self.pending_orders),
            'filled_orders_today': len([o for o in self.filled_orders 
                                      if o['timestamp'].date() == datetime.now().date()]),
            'average_slippage_bps': self.average_slippage_bps,
            'slippage_history_100': self.slippage_history[-10:] if len(self.slippage_history) >= 10 else self.slippage_history,
            'simulation_mode': self.simulation_mode,
            'last_rebalance': self.last_rebalance.isoformat() if self.last_rebalance else None
        }
    
    async def manual_rebalance_signal(self):
        """Signal that a manual rebalance has occurred."""
        self.last_rebalance = datetime.now()
        logger.info("Manual rebalance signal received")