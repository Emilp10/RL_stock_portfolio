import yfinance as yf
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class StockDataFetcher:
    """Fetches and processes stock data for RL training"""
    
    def __init__(self, data_dir="./data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        # Popular US stocks for trading
        self.default_stocks = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA',
            'META', 'NVDA', 'NFLX', 'SPY', 'QQQ'
        ]
    
    def fetch_stock_data(self, symbol, period="2y", interval="1d"):
        """Fetch stock data from Yahoo Finance"""
        try:
            stock = yf.Ticker(symbol)
            data = stock.history(period=period, interval=interval)
            
            if data.empty:
                print(f"No data found for {symbol}")
                return None
                
            # Reset index to make Date a column
            data.reset_index(inplace=True)
            
            # Rename columns to match original format
            data.columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']
            
            # Keep only required columns
            data = data[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
            
            # Convert Date to string format
            data['Date'] = data['Date'].dt.strftime('%Y-%m-%d')
            
            return data
            
        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return None
    
    def save_stock_data(self, symbol, data):
        """Save stock data to CSV file"""
        if data is not None:
            filename = os.path.join(self.data_dir, f"{symbol}.csv")
            data.to_csv(filename, index=False)
            print(f"Saved {symbol} data to {filename}")
            return filename
        return None
    
    def fetch_and_save_all(self, symbols=None, period="2y"):
        """Fetch and save data for all symbols"""
        if symbols is None:
            symbols = self.default_stocks
            
        saved_files = []
        
        print(f"Fetching data for {len(symbols)} stocks...")
        for symbol in symbols:
            print(f"Fetching {symbol}...")
            data = self.fetch_stock_data(symbol, period=period)
            if data is not None:
                filename = self.save_stock_data(symbol, data)
                if filename:
                    saved_files.append((symbol, filename))
        
        print(f"Successfully saved data for {len(saved_files)} stocks")
        return saved_files
    
    def create_stock_list_file(self, symbols=None):
        """Create a stock list file similar to kospi_10.csv"""
        if symbols is None:
            symbols = self.default_stocks
            
        stock_names = {
            'AAPL': 'Apple Inc.',
            'MSFT': 'Microsoft Corporation',
            'GOOGL': 'Alphabet Inc.',
            'AMZN': 'Amazon.com Inc.',
            'TSLA': 'Tesla Inc.',
            'META': 'Meta Platforms Inc.',
            'NVDA': 'NVIDIA Corporation',
            'NFLX': 'Netflix Inc.',
            'SPY': 'SPDR S&P 500 ETF',
            'QQQ': 'Invesco QQQ Trust'
        }
        
        filename = os.path.join(self.data_dir, "us_stocks_10.csv")
        with open(filename, 'w') as f:
            for symbol in symbols:
                name = stock_names.get(symbol, symbol)
                f.write(f"{symbol}\t{name}\n")
        
        print(f"Created stock list file: {filename}")
        return filename

if __name__ == "__main__":
    # Example usage
    fetcher = StockDataFetcher("./data")
    
    # Fetch data for default stocks
    saved_files = fetcher.fetch_and_save_all()
    
    # Create stock list file
    list_file = fetcher.create_stock_list_file()
    
    print("\nData fetching completed!")
    print(f"Stock list file: {list_file}")
    print("Saved files:")
    for symbol, filename in saved_files:
        print(f"  {symbol}: {filename}")
