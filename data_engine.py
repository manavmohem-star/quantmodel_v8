"""
Data Engine for quantmodel v8
Handles market data fetching, order book processing, and funding rate data
"""

import asyncio
import aiohttp
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Any
import json
import time
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

class DataEngine:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.alpaca_config = config.get('alpaca', {})
        self.data_sources_config = config.get('data_sources', {})
        self.data_engine_config = config.get('data_engine', {})
        
        # Internal state
        self.order_books = {}  # symbol -> order book data
        self.funding_rates = {}  # symbol -> funding rate data
        self.price_history = {}  # symbol -> price history DataFrame
        self.last_update = {}  # symbol -> last update timestamp
        
        # HTTP session for async requests
        self.session = None
        
        # Thread pool for yfinance (since it's not async)
        self.executor = ThreadPoolExecutor(max_workers=5)
        
        # Symbols to track
        # US equities list for routing
        self.us_equities = config.get('symbols', {}).get('us_equities', [])
        # Crypto pairs list for routing
        self.crypto_pairs = config.get('symbols', {}).get('crypto', [])
        # Crypto futures list for routing
        self.crypto_futures = config.get('symbols', {}).get('crypto_futures', [])
        self.symbols = self._get_all_symbols(config)
        
    def _get_all_symbols(self, config: Dict[str, Any]) -> List[str]:
        """Extract all symbols from config"""
        symbols = []
        symbols_config = config.get('symbols', {})
        for asset_class, sym_list in symbols_config.items():
            symbols.extend(sym_list)
        return symbols
    
    async def start(self):
        """Initialize the data engine"""
        logger.info("Starting Data Engine...")
        self.session = aiohttp.ClientSession()
        
        # Initialize data structures
        for symbol in self.symbols:
            self.order_books[symbol] = {'bids': [], 'asks': []}
            self.funding_rates[symbol] = {'rate': 0.0, 'timestamp': None}
            self.price_history[symbol] = pd.DataFrame()
            self.last_update[symbol] = None
            
        # Start background data fetching tasks
        asyncio.create_task(self._fetch_market_data_loop())
        asyncio.create_task(self._fetch_funding_rates_loop())
        asyncio.create_task(self._update_price_history_loop())
        
        logger.info(f"Data Engine started for {len(self.symbols)} symbols")
    
    async def stop(self):
        """Stop the data engine"""
        logger.info("Stopping Data Engine...")
        if self.session:
            await self.session.close()
    
    async def _fetch_market_data_loop(self):
        """Continuously fetch market data (order book, prices)"""
        while True:
            try:
                start_time = time.time()
                await self._fetch_all_market_data()
                elapsed = time.time() - start_time
                
                # Sleep for remaining time to maintain fetch interval
                fetch_interval = self.data_engine_config.get('fetch_interval', 5)
                sleep_time = max(0, fetch_interval - elapsed)
                await asyncio.sleep(sleep_time)
                
            except Exception as e:
                logger.error(f"Error in market data loop: {e}")
                await asyncio.sleep(5)  # Wait before retrying
    
    async def _fetch_all_market_data(self):
        """Fetch market data for all symbols"""
        tasks = []
        for symbol in self.symbols:
            # Route to appropriate data fetcher
            if symbol in self.us_equities:
                task = self._fetch_equity_data(symbol)
            elif symbol in self.crypto_pairs:
                # For crypto pairs, we can use yfinance as well (e.g., BTC-USD)
                # Convert symbol format if needed (BTC/USD -> BTC-USD)
                yf_symbol = symbol.replace('/', '-')
                task = self._fetch_equity_data(yf_symbol)  # Reuse equity fetcher for now
            elif symbol in self.crypto_futures:
                # For perpetual futures, we don't have yfinance data, so simulate or skip
                # For now, we'll simulate (or we could leave as simulated in _fetch_crypto_data)
                task = self._fetch_crypto_data(symbol)
            else:
                # Fallback to original logic
                if '/' in symbol:
                    task = self._fetch_crypto_data(symbol)
                else:
                    task = self._fetch_equity_data(symbol)
            tasks.append(task)
        
        # Execute all fetches concurrently
        await asyncio.gather(*tasks, return_exceptions=True)
    
    async def _fetch_equity_data(self, symbol: str):
        """Fetch equity data from Yahoo Finance"""
        try:
            # Run yfinance in thread pool since it's synchronous
            loop = asyncio.get_event_loop()
            data = await loop.run_in_executor(
                self.executor,
                lambda: yf.download(symbol, period='1d', interval='5m', progress=False, auto_adjust=False)
            )
            
            if data.empty:
                logger.warning(f"No data returned for equity symbol {symbol}")
                return
            
            # Get the last candle
            last = data.iloc[-1]
            # Handle multi-index columns from yfinance
            if isinstance(last['Close'], pd.Series):
                close_price = float(last['Close'].iloc[0])
            else:
                close_price = float(last['Close'])
            
            # Use close price as mid price
            mid_price = close_price
            # Spread factor for equities
            spread_factor = 0.001  # 0.1%
            spread = mid_price * spread_factor
            
            # Generate synthetic order book
            bids = [
                [mid_price - spread*i, 1000/(i+1)] 
                for i in range(1, self.data_engine_config.get('order_book_depth', 20)+1)
            ]
            asks = [
                [mid_price + spread*i, 1000/(i+1)] 
                for i in range(1, self.data_engine_config.get('order_book_depth', 20)+1)
            ]
            
            self.order_books[symbol] = {
                'bids': bids,
                'asks': asks,
                'timestamp': datetime.now()
            }
            self.last_update[symbol] = datetime.now()
            
            # Update price history with close price
            await self._update_price_history(symbol, close_price)
            
        except Exception as e:
            logger.error(f"Error fetching equity data for {symbol}: {e}")
    
    async def _fetch_crypto_data(self, symbol: str):
        """Fetch crypto data (simulated for now)"""
        try:
            # For crypto, we'd typically use Binance or similar
            # Simulated data
            base_price = 20000 + hash(symbol) % 50000  # Deterministic fake price
            spread = base_price * 0.0005  # 0.05% spread for crypto
            
            bids = [
                [base_price - spread*i, 5000/(i+1)] 
                for i in range(1, self.data_engine_config.get('order_book_depth', 20)+1)
            ]
            asks = [
                [base_price + spread*i, 5000/(i+1)] 
                for i in range(1, self.data_engine_config.get('order_book_depth', 20)+1)
            ]
            
            self.order_books[symbol] = {
                'bids': bids,
                'asks': asks,
                'timestamp': datetime.now()
            }
            self.last_update[symbol] = datetime.now()
            
            # Update price history
            await self._update_price_history(symbol, base_price)
            
        except Exception as e:
            logger.error(f"Error fetching crypto data for {symbol}: {e}")
    
    async def _fetch_funding_rates_loop(self):
        """Continuously fetch funding rates for crypto futures"""
        while True:
            try:
                start_time = time.time()
                await self._fetch_all_funding_rates()
                elapsed = time.time() - start_time
                
                # Funding rates typically update every hour
                funding_interval = self.data_engine_config.get('funding_rate_interval', 1) * 3600
                sleep_time = max(0, funding_interval - elapsed)
                await asyncio.sleep(sleep_time)
                
            except Exception as e:
                logger.error(f"Error in funding rates loop: {e}")
                await asyncio.sleep(60)  # Wait before retrying
    
    async def _fetch_all_funding_rates(self):
        """Fetch funding rates for all crypto symbols"""
        tasks = []
        for symbol in self.symbols:
            if 'PERP' in symbol or '/' in symbol:  # Crypto futures or pairs
                task = self._fetch_funding_rate(symbol)
                tasks.append(task)
        
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    
    async def _fetch_funding_rate(self, symbol: str):
        """Fetch funding rate for a symbol (simulated)"""
        try:
            # Simulate funding rate (typically -0.01% to +0.01% per 8 hours)
            import random
            funding_rate = (random.random() - 0.5) * 0.0002  # -0.01% to +0.01%
            
            self.funding_rates[symbol] = {
                'rate': funding_rate,
                'timestamp': datetime.now(),
                'predicted_rate': funding_rate * 0.8  # Simple prediction
            }
            
        except Exception as e:
            logger.error(f"Error fetching funding rate for {symbol}: {e}")
    
    async def _update_price_history_loop(self):
        """Update price history at regular intervals"""
        while True:
            try:
                await asyncio.sleep(1)  # Update every second for high-frequency data
                for symbol in self.symbols:
                    if symbol in self.order_books and self.order_books[symbol]:
                        # Calculate mid price from order book
                        order_book = self.order_books[symbol]
                        if order_book['bids'] and order_book['asks']:
                            best_bid = order_book['bids'][0][0]
                            best_ask = order_book['asks'][0][0]
                            mid_price = (best_bid + best_ask) / 2
                            await self._update_price_history(symbol, mid_price)
            except Exception as e:
                logger.error(f"Error in price history loop: {e}")
                await asyncio.sleep(5)
    
    async def _update_price_history(self, symbol: str, price: float):
        """Update price history DataFrame for a symbol"""
        try:
            if symbol not in self.price_history:
                self.price_history[symbol] = pd.DataFrame(columns=['timestamp', 'price', 'volume'])
            
            new_row = pd.DataFrame({
                'timestamp': [datetime.now()],
                'price': [price],
                'volume': [1000]  # Simulated volume
            })
            
            # Use concat only if the existing DataFrame is not empty, otherwise just assign
            if len(self.price_history[symbol]) == 0:
                self.price_history[symbol] = new_row
            else:
                self.price_history[symbol] = pd.concat([self.price_history[symbol], new_row], ignore_index=True)
            
            # Keep only last 1000 rows to prevent memory growth
            if len(self.price_history[symbol]) > 1000:
                self.price_history[symbol] = self.price_history[symbol].tail(1000)
                
        except Exception as e:
            logger.error(f"Error updating price history for {symbol}: {e}")
    
    def get_order_book_imbalance(self, symbol: str) -> float:
        """
        Calculate order book imbalance
        Returns value between -1 and 1:
        - Positive: more buying pressure (bids larger)
        - Negative: more selling pressure (asks larger)
        """
        try:
            if symbol not in self.order_books:
                return 0.0
            
            order_book = self.order_books[symbol]
            bids = order_book.get('bids', [])
            asks = order_book.get('asks', [])
            
            if not bids or not asks:
                return 0.0
            
            # Calculate volume-weighted imbalance
            bid_volume = sum([vol for price, vol in bids[:10]])  # Top 10 levels
            ask_volume = sum([vol for price, vol in asks[:10]])  # Top 10 levels
            
            total_volume = bid_volume + ask_volume
            if total_volume == 0:
                return 0.0
            
            imbalance = (bid_volume - ask_volume) / total_volume
            return max(-1.0, min(1.0, imbalance))  # Clamp to [-1, 1]
            
        except Exception as e:
            logger.error(f"Error calculating order book imbalance for {symbol}: {e}")
            return 0.0
    
    def get_funding_rate(self, symbol: str) -> Dict[str, Any]:
        """Get current funding rate and prediction"""
        return self.funding_rates.get(symbol, {'rate': 0.0, 'timestamp': None, 'predicted_rate': 0.0})
    
    def get_recent_prices(self, symbol: str, periods: int = 20) -> List[float]:
        """Get recent price history"""
        try:
            if symbol not in self.price_history or len(self.price_history[symbol]) == 0:
                return []
            
            df = self.price_history[symbol].tail(periods)
            return df['price'].tolist()
        except Exception as e:
            logger.error(f"Error getting recent prices for {symbol}: {e}")
            return []
    
    def get_market_state(self, symbol: str) -> Dict[str, Any]:
        """Get comprehensive market state for a symbol"""
        return {
            'symbol': symbol,
            'order_book': self.order_books.get(symbol, {}),
            'funding_rate': self.get_funding_rate(symbol),
            'order_book_imbalance': self.get_order_book_imbalance(symbol),
            'recent_prices': self.get_recent_prices(symbol, 20),
            'last_update': self.last_update.get(symbol),
            'price_history_length': len(self.price_history.get(symbol, []))
        }

# Factory function for easy instantiation
def create_data_engine(config: Dict[str, Any]) -> DataEngine:
    return DataEngine(config)

if __name__ == "__main__":
    # Test the data engine
    import yaml
    import asyncio
    
    async def test():
        # Load config
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        # Create and start data engine
        engine = create_data_engine(config)
        await engine.start()
        
        # Let it run for a few seconds
        await asyncio.sleep(10)
        
        # Check some data
        if engine.symbols:
            symbol = engine.symbols[0]
            state = engine.get_market_state(symbol)
            print(f"Market state for {symbol}:")
            print(f"  Order book imbalance: {state['order_book_imbalance']:.3f}")
            print(f"  Funding rate: {state['funding_rate']['rate']:.6f}")
            print(f"  Recent prices: {state['recent_prices'][-5:] if state['recent_prices'] else []}")
        
        await engine.stop()
    
    asyncio.run(test())