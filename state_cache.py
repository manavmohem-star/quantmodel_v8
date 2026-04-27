"""
State Cache for quantmodel v8
Handles caching of market state, signals, and system state for fast access
"""

import asyncio
import logging
import time
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
import json

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("Redis not available, using in-memory cache")

logger = logging.getLogger(__name__)

class StateCache:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.state_cache_config = config.get('state_cache', {})
        
        # Cache backend selection
        backend = self.state_cache_config.get('backend', 'memory')
        if backend == 'redis' and REDIS_AVAILABLE:
            self.backend = 'redis'
            self._init_redis()
        else:
            self.backend = 'memory'
            self._init_memory()
        
        # Default TTL for cached items (seconds)
        self.default_ttl = self.state_cache_config.get('state_cache_ttl', 30)
        
        # Key prefixes for different data types
        self.prefixes = {
            'market_state': 'market_state:',
            'signal': 'signal:',
            'ai_analysis': 'ai_analysis:',
            'regime': 'regime:',
            'risk_metrics': 'risk_metrics:',
            'system': 'system:'
        }
        
        logger.info(f"State Cache initialized with {self.backend} backend")
    
    def _init_redis(self):
        """Initialize Redis connection"""
        redis_config = self.state_cache_config.get('redis', {})
        self.redis_client = redis.Redis(
            host=redis_config.get('host', 'localhost'),
            port=redis_config.get('port', 6379),
            db=redis_config.get('db', 0),
            decode_responses=True
        )
        # Test connection
        try:
            self.redis_client.ping()
            logger.info("Connected to Redis")
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {e}")
            logger.info("Falling back to memory cache")
            self.backend = 'memory'
            self._init_memory()
    
    def _init_memory(self):
        """Initialize in-memory cache"""
        self._memory_store = {}
        self._timestamps = {}  # Track expiration times
        logger.info("Initialized in-memory cache")
    
    async def start(self):
        """Start the cache (placeholder for async init)"""
        logger.info("State Cache started")
    
    async def stop(self):
        """Stop the cache and cleanup"""
        if self.backend == 'redis':
            try:
                self.redis_client.close()
            except:
                pass
        logger.info("State Cache stopped")
    
    def _get_key(self, prefix: str, identifier: str) -> str:
        """Generate a cache key"""
        return f"{self.prefixes.get(prefix, prefix)}{identifier}"
    
    def _is_expired(self, timestamp: float, ttl: int) -> bool:
        """Check if a cached item has expired"""
        return time.time() - timestamp > ttl
    
    async def get(self, prefix: str, identifier: str, ttl: Optional[int] = None) -> Optional[Any]:
        """Get a value from cache"""
        if ttl is None:
            ttl = self.default_ttl
            
        key = self._get_key(prefix, identifier)
        
        try:
            if self.backend == 'redis':
                value = self.redis_client.get(key)
                if value is None:
                    return None
                return json.loads(value)
            else:
                # Memory backend
                if key not in self._memory_store:
                    return None
                
                value, timestamp = self._memory_store[key]
                if self._is_expired(timestamp, ttl):
                    # Remove expired item
                    del self._memory_store[key]
                    del self._timestamps[key]
                    return None
                return value
                
        except Exception as e:
            logger.error(f"Error getting cache key {key}: {e}")
            return None
    
    async def set(self, prefix: str, identifier: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set a value in cache"""
        if ttl is None:
            ttl = self.default_ttl
            
        key = self._get_key(prefix, identifier)
        
        try:
            if self.backend == 'redis':
                serialized = json.dumps(value, default=str)
                result = self.redis_client.setex(key, ttl, serialized)
                return bool(result)
            else:
                # Memory backend
                self._memory_store[key] = (value, time.time())
                self._timestamps[key] = time.time() + ttl
                return True
                
        except Exception as e:
            logger.error(f"Error setting cache key {key}: {e}")
            return False
    
    async def delete(self, prefix: str, identifier: str) -> bool:
        """Delete a value from cache"""
        key = self._get_key(prefix, identifier)
        
        try:
            if self.backend == 'redis':
                result = self.redis_client.delete(key)
                return bool(result)
            else:
                # Memory backend
                if key in self._memory_store:
                    del self._memory_store[key]
                    del self._timestamps[key]
                return True
                
        except Exception as e:
            logger.error(f"Error deleting cache key {key}: {e}")
            return False
    
    async def exists(self, prefix: str, identifier: str) -> bool:
        """Check if a key exists in cache"""
        key = self._get_key(prefix, identifier)
        
        try:
            if self.backend == 'redis':
                return bool(self.redis_client.exists(key))
            else:
                return key in self._memory_store and not self._is_expired(
                    self._memory_store[key][1], self.default_ttl
                )
        except Exception as e:
            logger.error(f"Error checking cache key {key}: {e}")
            return False
    
    async def get_market_state(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get cached market state for a symbol"""
        return await self.get('market_state', symbol)
    
    async def set_market_state(self, symbol: str, state: Dict[str, Any], ttl: Optional[int] = None) -> bool:
        """Cache market state for a symbol"""
        return await self.set('market_state', symbol, state, ttl)
    
    async def get_signal(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get cached signal for a symbol"""
        return await self.get('signal', symbol)
    
    async def set_signal(self, symbol: str, signal: Dict[str, Any], ttl: Optional[int] = None) -> bool:
        """Cache signal for a symbol"""
        return await self.set('signal', symbol, signal, ttl)
    
    async def get_ai_analysis(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get cached AI analysis for a symbol"""
        return await self.get('ai_analysis', symbol)
    
    async def set_ai_analysis(self, symbol: str, analysis: Dict[str, Any], ttl: Optional[int] = None) -> bool:
        """Cache AI analysis for a symbol"""
        return await self.set('ai_analysis', symbol, analysis, ttl)
    
    async def get_regime(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get cached regime for a symbol"""
        return await self.get('regime', symbol)
    
    async def set_regime(self, symbol: str, regime: Dict[str, Any], ttl: Optional[int] = None) -> bool:
        """Cache regime for a symbol"""
        return await self.set('regime', symbol, regime, ttl)
    
    async def get_risk_metrics(self) -> Optional[Dict[str, Any]]:
        """Get cached risk metrics"""
        return await self.get('risk_metrics', 'portfolio')
    
    async def set_risk_metrics(self, metrics: Dict[str, Any], ttl: Optional[int] = None) -> bool:
        """Cache risk metrics"""
        return await self.set('risk_metrics', 'portfolio', metrics, ttl)
    
    async def get_system_state(self) -> Optional[Dict[str, Any]]:
        """Get cached system state"""
        return await self.get('system', 'state')
    
    async def set_system_state(self, state: Dict[str, Any], ttl: Optional[int] = None) -> bool:
        """Cache system state"""
        return await self.set('system', 'state', state, ttl)
    
    async def clear_expired(self):
        """Clear expired entries (mainly for memory backend)"""
        if self.backend == 'memory':
            current_time = time.time()
            expired_keys = []
            
            for key, (_, timestamp) in self._memory_store.items():
                if current_time - timestamp > self.default_ttl:
                    expired_keys.append(key)
            
            for key in expired_keys:
                del self._memory_store[key]
                if key in self._timestamps:
                    del self._timestamps[key]
            
            if expired_keys:
                logger.debug(f"Cleared {len(expired_keys)} expired cache entries")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        if self.backend == 'redis':
            try:
                info = self.redis_client.info()
                return {
                    'backend': 'redis',
                    'connected_clients': info.get('connected_clients', 0),
                    'used_memory': info.get('used_memory', 0),
                    'keyspace_hits': info.get('keyspace_hits', 0),
                    'keyspace_misses': info.get('keyspace_misses', 0),
                    'total_commands_processed': info.get('total_commands_processed', 0)
                }
            except Exception as e:
                logger.error(f"Error getting Redis stats: {e}")
                return {'backend': 'redis', 'error': str(e)}
        else:
            return {
                'backend': 'memory',
                'total_keys': len(self._memory_store),
                'memory_usage_estimate': sum(
                    len(str(k)) + len(str(v)) 
                    for k, (v, _) in self._memory_store.items()
                )
            }

# Factory function for easy instantiation
def create_state_cache(config: Dict[str, Any]) -> StateCache:
    return StateCache(config)

if __name__ == "__main__":
    # Test the state cache
    import yaml
    import asyncio
    
    async def test():
        # Load config
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        # Create and start cache
        cache = create_state_cache(config)
        await cache.start()
        
        # Test basic operations
        test_data = {'price': 100.50, 'volume': 1000, 'timestamp': datetime.now().isoformat()}
        
        # Set and get
        await cache.set_market_state('AAPL', test_data)
        retrieved = await cache.get_market_state('AAPL')
        print(f"Retrieved data: {retrieved}")
        
        # Test expiration (short TTL)
        await cache.set('test', 'short_ttl', {'temp': 'data'}, ttl=1)
        await asyncio.sleep(1.5)
        expired = await cache.get('test', 'short_ttl')
        print(f"Expired data: {expired}")
        
        # Get stats
        stats = cache.get_stats()
        print(f"Cache stats: {stats}")
        
        await cache.stop()
    
    asyncio.run(test())