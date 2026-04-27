"""
AI Worker for quantmodel v8
Runs continuously in background. Scans RSS, queries Qwen3-235B via OpenRouter.
Updates state_cache.py with {"multiplier": 0.8, "veto": false} asynchronously.
"""

import asyncio
import aiohttp
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import json
import feedparser
import hashlib

logger = logging.getLogger(__name__)

class AIWorker:
    def __init__(self, config: Dict[str, Any], state_cache: Any):
        self.config = config
        self.state_cache = state_cache
        self.ai_config = config.get('ai_worker', {})
        self.openrouter_config = config.get('openrouter', {})
        
        # Settings
        self.slow_analysis_interval = self.ai_config.get('slow_analysis_interval', 300)  # 5 minutes
        self.regime_analysis_window = self.ai_config.get('regime_analysis_window', 100)
        self.timeout = self.ai_config.get('timeout', 30)
        
        # RSS feeds for news/scanning
        self.rss_feeds = [
            'http://feeds.bloomberg.com/markets/news.rss',
            'http://feeds.reuters.com/reuters/businessNews',
            'http://feeds.finance.yahoo.com/rss/2.0/headline',
            'https://www.coindesk.com/arc/outboundfeeds/rss/',
            'https://cointelegraph.com/rss'
        ]
        
        # OpenRouter settings
        self.api_key = self.openrouter_config.get('api_key')
        self.model = self.openrouter_config.get('model', 'openai/gpt-oss-120b:free')
        self.base_url = self.openrouter_config.get('base_url', 'https://openrouter.ai/api/v1')
        
        # Internal state
        self.session = None
        self.last_analysis = None
        self.news_cache = {}  # hash -> {timestamp, summary, relevance}
        self.running = False
        
    async def start(self):
        """Start the AI worker background loop."""
        self.running = True
        logger.info("AI Worker started")
        
        # Create HTTP session
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.timeout),
            headers={
                'Authorization': f'Bearer {self.api_key}' if self.api_key else '',
                'Content-Type': 'application/json'
            }
        )
        
        try:
            while self.running:
                await self._analysis_cycle()
                await asyncio.sleep(self.slow_analysis_interval)
        except asyncio.CancelledError:
            logger.info("AI Worker cancelled")
        except Exception as e:
            logger.error(f"AI Worker error: {e}")
        finally:
            if self.session:
                await self.session.close()
    
    async def stop(self):
        """Stop the AI worker."""
        self.running = False
        if self.session:
            await self.session.close()
    
    async def _analysis_cycle(self):
        """Perform one cycle of analysis: RSS scan + LLM query."""
        try:
            logger.info("Starting AI analysis cycle")
            
            # 1. Scan RSS feeds for relevant news
            news_items = await self._scan_rss_feeds()
            
            # 2. If we have significant news, query LLM for analysis
            if news_items:
                analysis_result = await self._query_llm_for_analysis(news_items)
                
                # 3. Update state cache with results
                await self.state_cache.set('ai_analysis', {
                    'timestamp': datetime.now().isoformat(),
                    'news_items': news_items,
                    'multiplier': analysis_result.get('multiplier', 1.0),
                    'veto': analysis_result.get('veto', False),
                    'summary': analysis_result.get('summary', ''),
                    'confidence': analysis_result.get('confidence', 0.0)
                })
                
                logger.info(f"AI analysis complete - multiplier: {analysis_result.get('multiplier', 1.0)}, veto: {analysis_result.get('veto', False)}")
            else:
                # No significant news, set neutral values
                await self.state_cache.set('ai_analysis', {
                    'timestamp': datetime.now().isoformat(),
                    'news_items': [],
                    'multiplier': 1.0,
                    'veto': False,
                    'summary': 'No significant news detected',
                    'confidence': 0.0
                })
                
        except Exception as e:
            logger.error(f"AI analysis cycle failed: {e}")
            # Set error state
            await self.state_cache.set('ai_analysis', {
                'timestamp': datetime.now().isoformat(),
                'error': str(e),
                'multiplier': 1.0,
                'veto': False
            })
    
    async def _scan_rss_feeds(self) -> List[Dict[str, Any]]:
        """Scan RSS feeds for market-relevant news."""
        news_items = []
        
        try:
            for feed_url in self.rss_feeds:
                try:
                    # Parse feed (feedparser is synchronous, so run in thread)
                    loop = asyncio.get_event_loop()
                    feed = await loop.run_in_executor(None, feedparser.parse, feed_url)
                    
                    if feed.bozo:
                        logger.warning(f"Feed parsing issue for {feed_url}: {feed.bozo_exception}")
                        continue
                    
                    # Process recent entries (last 24 hours)
                    cutoff_time = datetime.now() - timedelta(hours=24)
                    
                    for entry in feed.entries[:10]:  # Limit to recent entries
                        # Parse publication date
                        pub_date = None
                        if hasattr(entry, 'published_parsed') and entry.published_parsed:
                            pub_date = datetime(*entry.published_parsed[:6])
                        elif hasattr(entry, 'updated_parsed') and entry.updated_parsed:
                            pub_date = datetime(*entry.updated_parsed[:6])
                        
                        if pub_date and pub_date < cutoff_time:
                            continue
                        
                        # Create news item
                        news_item = {
                            'title': getattr(entry, 'title', ''),
                            'summary': getattr(entry, 'summary', ''),
                            'link': getattr(entry, 'link', ''),
                            'published': pub_date.isoformat() if pub_date else None,
                            'source': feed.feed.get('title', feed_url) if hasattr(feed, 'feed') else feed_url,
                            'hash': hashlib.md5((getattr(entry, 'title', '') + getattr(entry, 'link', '')).encode()).hexdigest()
                        }
                        
                        # Avoid duplicates
                        if news_item['hash'] not in self.news_cache:
                            news_items.append(news_item)
                            self.news_cache[news_item['hash']] = {
                                'timestamp': datetime.now(),
                                'summary': news_item['summary'],
                                'relevance': 0.0  # Will be scored by LLM if needed
                            }
                            
                except Exception as e:
                    logger.warning(f"Failed to parse RSS feed {feed_url}: {e}")
                    continue
            
            # Limit news cache size
            if len(self.news_cache) > 100:
                # Remove oldest entries
                sorted_items = sorted(self.news_cache.items(), key=lambda x: x[1]['timestamp'])
                self.news_cache = dict(sorted_items[-50:])
            
            logger.info(f"Scanned {len(news_items)} new news items from RSS feeds")
            return news_items
            
        except Exception as e:
            logger.error(f"RSS scanning failed: {e}")
            return []
    
    async def _query_llm_for_analysis(self, news_items: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Query OpenRouter LLM for news analysis and trading impact."""
        if not self.session or not self.api_key:
            logger.warning("OpenRouter not configured, returning neutral analysis")
            return {
                'multiplier': 1.0,
                'veto': False,
                'summary': 'LLM not configured',
                'confidence': 0.0
            }
        
        try:
            # Prepare news summary for LLM
            news_text = "\n\n".join([
                f"Title: {item['title']}\nSummary: {item['summary']}\nSource: {item['source']}"
                for item in news_items[:5]  # Top 5 most recent
            ])
            
            prompt = f"""Analyze the following financial news items for their potential impact on trading strategies. 
Consider:
1. Market direction implications (bullish/bearish/neutral)
2. Volatility expectations
3. Sector-specific impacts
4. Overall market sentiment

Provide your analysis in JSON format with:
- multiplier: a float from 0.5 to 2.0 representing how much to scale signal strength (1.0 = neutral)
- veto: boolean indicating if trading should be paused due to extreme uncertainty/news
- summary: brief plain-English summary of your analysis
- confidence: float from 0.0 to 1.0 indicating confidence in this analysis

News items:
{news_text}

Respond ONLY with valid JSON."""

            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": 0.3,
                "max_tokens": 1000
            }
            
            async with self.session.post(
                f"{self.base_url}/chat/completions",
                json=payload
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    logger.error(f"OpenRouter API error {resp.status}: {error_text}")
                    return {
                        'multiplier': 1.0,
                        'veto': False,
                        'summary': f'API error: {resp.status}',
                        'confidence': 0.0
                    }
                
                result = await resp.json()
                
                # Extract content
                content = result.get('choices', [{}])[0].get('message', {}).get('content', '{}')
                
                # Try to parse JSON from response
                try:
                    # Find JSON in response (might be wrapped in markdown or text)
                    import re
                    json_match = re.search(r'\{.*\}', content, re.DOTALL)
                    if json_match:
                        json_str = json_match.group()
                        analysis = json.loads(json_str)
                    else:
                        analysis = json.loads(content)
                    
                    # Validate and clamp values
                    multiplier = max(0.5, min(2.0, float(analysis.get('multiplier', 1.0))))
                    veto = bool(analysis.get('veto', False))
                    summary = str(analysis.get('summary', ''))[:500]  # Limit length
                    confidence = max(0.0, min(1.0, float(analysis.get('confidence', 0.0))))
                    
                    return {
                        'multiplier': multiplier,
                        'veto': veto,
                        'summary': summary,
                        'confidence': confidence
                    }
                    
                except (json.JSONDecodeError, ValueError, KeyError) as e:
                    logger.warning(f"Failed to parse LLM response as JSON: {e}. Response: {content[:200]}")
                    # Fallback: try to extract multiplier from text
                    return self._fallback_analysis(content)
                    
        except Exception as e:
            logger.error(f"LLM query failed: {e}")
            return {
                'multiplier': 1.0,
                'veto': False,
                'summary': f'LLM query error: {str(e)[:100]}',
                'confidence': 0.0
            }
    
    def _fallback_analysis(self, text: str) -> Dict[str, Any]:
        """Fallback analysis when LLM response isn't valid JSON."""
        text_lower = text.lower()
        
        # Simple keyword-based analysis
        bullish_words = ['bullish', 'up', 'gain', 'rise', 'positive', 'growth', 'upgrade', 'buy']
        bearish_words = ['bearish', 'down', 'fall', 'drop', 'negative', 'decline', 'downgrade', 'sell']
        volatile_words = ['volatile', 'uncertainty', 'risk', 'fear', 'panic', 'crash', 'surge']
        
        bullish_count = sum(1 for word in bullish_words if word in text_lower)
        bearish_count = sum(1 for word in bearish_words if word in text_lower)
        volatile_count = sum(1 for word in volatile_words if word in text_lower)
        
        # Calculate multiplier
        if bullish_count > bearish_count:
            multiplier = 1.0 + (bullish_count - bearish_count) * 0.1
        elif bearish_count > bullish_count:
            multiplier = 1.0 - (bearish_count - bullish_count) * 0.1
        else:
            multiplier = 1.0
        
        # Veto if high volatility/uncertainty
        veto = volatile_count > 3
        
        # Clamp multiplier
        multiplier = max(0.5, min(2.0, multiplier))
        
        return {
            'multiplier': multiplier,
            'veto': veto,
            'summary': text[:200] + ('...' if len(text) > 200 else ''),
            'confidence': 0.3  # Low confidence for fallback
        }
