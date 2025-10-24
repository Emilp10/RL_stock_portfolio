import numpy as np
import pandas as pd
import gym
from gym import spaces
import random
import os

class ModernTradingEnv(gym.Env):
    """
    Modern Stock Trading Environment for Reinforcement Learning
    Compatible with OpenAI Gym and Stable Baselines3
    """
    
    def __init__(self, data_dir="./data", symbols=None, initial_balance=10000, 
                 transaction_cost=0.001, lookback_window=60):
        super(ModernTradingEnv, self).__init__()
        
        self.data_dir = data_dir
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.lookback_window = lookback_window
        
        # Default symbols if none provided
        if symbols is None:
            symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
        
        self.symbols = symbols
        self.data = self._load_data()
        
        # Action space: 0=SELL, 1=HOLD, 2=BUY
        self.action_space = spaces.Discrete(3)
        
        # Observation space: [balance, shares, current_price, price_history, technical_indicators]
        obs_size = 3 + self.lookback_window + 5  # basic info + price history + technical indicators
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )
        
        self.reset()
    
    def _load_data(self):
        """Load stock data from CSV files"""
        data = {}
        
        for symbol in self.symbols:
            csv_path = os.path.join(self.data_dir, f"{symbol}.csv")
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.sort_values('Date').reset_index(drop=True)
                
                # Calculate technical indicators
                df = self._add_technical_indicators(df)
                
                data[symbol] = df
                print(f"Loaded {len(df)} records for {symbol}")
            else:
                print(f"Warning: {csv_path} not found")
        
        if not data:
            raise ValueError("No data files found! Please run data_fetcher.py first.")
        
        return data
    
    def _add_technical_indicators(self, df):
        """Add technical indicators to the dataframe"""
        # Simple Moving Average
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        
        # Relative Strength Index (RSI)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12).mean()
        exp2 = df['Close'].ewm(span=26).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_signal'] = df['MACD'].ewm(span=9).mean()
        
        # Bollinger Bands
        df['BB_middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_upper'] = df['BB_middle'] + (bb_std * 2)
        df['BB_lower'] = df['BB_middle'] - (bb_std * 2)
        
        # Fill NaN values
        df = df.fillna(method='forward').fillna(0)
        
        return df
    
    def reset(self):
        """Reset the environment to initial state"""
        # Choose random stock and starting point
        self.current_symbol = random.choice(list(self.data.keys()))
        self.stock_data = self.data[self.current_symbol].copy()
        
        # Start from a random point with enough history
        max_start = len(self.stock_data) - self.lookback_window - 100
        self.current_step = random.randint(self.lookback_window, max_start)
        
        # Initialize portfolio
        self.balance = self.initial_balance
        self.shares = 0
        self.total_trades = 0
        self.total_profit = 0
        
        # Track performance
        self.portfolio_values = []
        self.actions_taken = []
        
        return self._get_observation()
    
    def _get_observation(self):
        """Get current observation state"""
        current_row = self.stock_data.iloc[self.current_step]
        current_price = current_row['Close']
        
        # Portfolio state
        portfolio_value = self.balance + (self.shares * current_price)
        normalized_balance = self.balance / self.initial_balance
        normalized_shares = self.shares / 100  # Normalize shares
        normalized_price = current_price / 100  # Simple price normalization
        
        # Price history (last lookback_window prices)
        price_history = []
        for i in range(self.lookback_window):
            hist_idx = self.current_step - self.lookback_window + i + 1
            if hist_idx >= 0:
                hist_price = self.stock_data.iloc[hist_idx]['Close']
                # Calculate price change percentage
                if i == 0:
                    price_change = 0
                else:
                    prev_price = self.stock_data.iloc[hist_idx - 1]['Close']
                    price_change = (hist_price - prev_price) / prev_price if prev_price > 0 else 0
                price_history.append(price_change)
            else:
                price_history.append(0)
        
        # Technical indicators
        sma_ratio = current_row['Close'] / current_row['SMA_20'] if current_row['SMA_20'] > 0 else 1
        rsi_normalized = current_row['RSI'] / 100
        macd_normalized = np.tanh(current_row['MACD'] / 10)  # Normalize MACD
        bb_position = ((current_row['Close'] - current_row['BB_lower']) / 
                      (current_row['BB_upper'] - current_row['BB_lower'])) if (current_row['BB_upper'] - current_row['BB_lower']) > 0 else 0.5
        volume_ratio = current_row['Volume'] / current_row['Volume'] if current_row['Volume'] > 0 else 1  # Simple volume normalization
        
        # Combine all features
        observation = np.array([
            normalized_balance,
            normalized_shares,
            normalized_price
        ] + price_history + [
            sma_ratio,
            rsi_normalized,
            macd_normalized,
            bb_position,
            volume_ratio
        ], dtype=np.float32)
        
        return observation
    
    def step(self, action):
        """Execute one trading step"""
        current_price = self.stock_data.iloc[self.current_step]['Close']
        reward = 0
        done = False
        info = {}
        
        # Execute action
        if action == 0:  # SELL
            if self.shares > 0:
                sell_amount = self.shares * current_price
                transaction_fee = sell_amount * self.transaction_cost
                self.balance += sell_amount - transaction_fee
                self.shares = 0
                self.total_trades += 1
                info['action'] = 'SELL'
                reward = 0.1  # Small reward for taking action
        
        elif action == 2:  # BUY
            if self.balance > current_price:
                max_shares = int(self.balance / current_price)
                if max_shares > 0:
                    buy_cost = max_shares * current_price
                    transaction_fee = buy_cost * self.transaction_cost
                    
                    if self.balance >= buy_cost + transaction_fee:
                        self.balance -= buy_cost + transaction_fee
                        self.shares += max_shares
                        self.total_trades += 1
                        info['action'] = 'BUY'
                        reward = 0.1  # Small reward for taking action
        
        else:  # HOLD
            info['action'] = 'HOLD'
        
        # Calculate portfolio value
        portfolio_value = self.balance + (self.shares * current_price)
        
        # Calculate reward based on portfolio performance
        if len(self.portfolio_values) > 0:
            prev_value = self.portfolio_values[-1]
            value_change = (portfolio_value - prev_value) / prev_value
            reward += value_change * 100  # Scale the reward
        
        self.portfolio_values.append(portfolio_value)
        self.actions_taken.append(action)
        
        # Move to next step
        self.current_step += 1
        
        # Check if episode is done
        if self.current_step >= len(self.stock_data) - 1:
            done = True
            # Final reward based on total profit
            total_return = (portfolio_value - self.initial_balance) / self.initial_balance
            reward += total_return * 10  # Bonus reward for overall performance
        
        # Add performance metrics to info
        info.update({
            'portfolio_value': portfolio_value,
            'balance': self.balance,
            'shares': self.shares,
            'current_price': current_price,
            'total_trades': self.total_trades,
            'symbol': self.current_symbol
        })
        
        observation = self._get_observation()
        
        return observation, reward, done, info
    
    def render(self, mode='human'):
        """Render the environment (optional)"""
        if len(self.portfolio_values) > 0:
            current_value = self.portfolio_values[-1]
            current_return = (current_value - self.initial_balance) / self.initial_balance * 100
            print(f"Step: {self.current_step}, Portfolio Value: ${current_value:.2f}, "
                  f"Return: {current_return:.2f}%, Trades: {self.total_trades}")
    
    def get_performance_metrics(self):
        """Get performance metrics for analysis"""
        if len(self.portfolio_values) < 2:
            return {}
        
        values = np.array(self.portfolio_values)
        returns = np.diff(values) / values[:-1]
        
        total_return = (values[-1] - self.initial_balance) / self.initial_balance
        
        # Calculate Sharpe ratio (simplified)
        if len(returns) > 1 and np.std(returns) > 0:
            sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252)  # Annualized
        else:
            sharpe_ratio = 0
        
        # Maximum drawdown
        peak = np.maximum.accumulate(values)
        drawdown = (values - peak) / peak
        max_drawdown = np.min(drawdown)
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': self.total_trades,
            'final_portfolio_value': values[-1]
        }
