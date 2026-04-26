import yfinance as yf
import pandas as pd
import numpy as np

def get_obi_from_yf(symbol, period='5m', interval='1m'):
    """
    Compute a proxy for order book imbalance from yfinance data.
    We use the last candle: if close > open, bullish pressure -> positive OBI.
    We'll compute a normalized value: (close - open) / (high - low) * volume normalized?
    Actually, we want something like: bid_volume - ask_volume / total_volume.
    We don't have bid/ask, so we approximate:
        If the candle is bullish (close > open), we assume more buying pressure.
        We can set OBI = (close - open) / (high - low)  [range -1 to 1] but this can be infinite if high==low.
    Alternatively, we can use the volume weighted average price (VWAP) but we don't have that.
    Let's do:
        price_change = close - open
        normalized_price_change = price_change / (high - low + 1e-9)
        Then we can clamp to [-1, 1] and use as OBI signal.
    """
    try:
        data = yf.download(symbol, period=period, interval=interval, progress=False)
        if data.empty or len(data) < 1:
            return 0.0
        last = data.iloc[-1]
        open_price = last['Open']
        high_price = last['High']
        low_price = last['Low']
        close_price = last['Close']
        volume = last['Volume']
        
        if high_price == low_price:
            # Avoid division by zero
            price_change_norm = 0.0
        else:
            price_change_norm = (close_price - open_price) / (high_price - low_price)
        
        # Clamp to [-1, 1]
        obi = max(-1.0, min(1.0, price_change_norm))
        return obi
    except Exception as e:
        print(f"Error for {symbol}: {e}")
        return 0.0

# Test
symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'NVDA', 'BTC-USD', 'ETH-USD', 'SOL-USD']
for s in symbols:
    obi = get_obi_from_yf(s)
    print(f"{s}: OBI = {obi:.3f}")
