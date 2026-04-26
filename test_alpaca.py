import os
import sys
sys.path.insert(0, '/Users/rytty/.openclaw/workspace')

# Test Alpaca connection
alpaca_key = os.getenv('ALPACA_API_KEY')
alpaca_secret = os.getenv('ALPACA_SECRET_KEY')

print("Alpaca API Key:", alpaca_key[:10] + "..." if alpaca_key else "Not set")
print("Alpaca Secret Key:", alpaca_secret[:10] + "..." if alpaca_secret else "Not set")

if alpaca_key and alpaca_secret:
    try:
        from alpaca.trading.client import TradingClient
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockLatestQuoteRequest
        
        # Test trading client
        trading_client = TradingClient(alpaca_key, alpaca_secret, paper=True)
        account = trading_client.get_account()
        print(f"Account Status: {account.status}")
        print(f"Account Equity: {account.equity}")
        
        # Test data client
        data_client = StockHistoricalDataClient(alpaca_key, alpaca_secret)
        request_params = StockLatestQuoteRequest(symbol_or_symbols="AAPL")
        latest_quote = data_client.get_stock_latest_quote(request_params)
        print(f"AAPL Latest Quote: {latest_quote}")
        
    except Exception as e:
        print(f"Error connecting to Alpaca: {e}")
else:
    print("Missing Alpaca credentials")
