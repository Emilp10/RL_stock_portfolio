"""
Simple training script that works without complex dependencies
Uses basic Q-learning implementation for demonstration
"""

import numpy as np
import pandas as pd
import os
import pickle
import matplotlib.pyplot as plt
from datetime import datetime

class SimpleQLearningAgent:
    """Simple Q-Learning agent for stock trading"""
    
    def __init__(self, state_size, action_size, learning_rate=0.1, discount_factor=0.95, epsilon=1.0):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        
        # Initialize Q-table
        self.q_table = np.zeros((state_size, action_size))
        
        # Track performance
        self.episode_rewards = []
        self.portfolio_values = []
    
    def discretize_state(self, observation):
        """Convert continuous observation to discrete state"""
        # Simple discretization - in practice you'd want more sophisticated methods
        state_bins = 10
        
        # Normalize and discretize key features
        balance_norm = min(int(observation[0] * state_bins), state_bins - 1)
        shares_norm = min(int(observation[1] * state_bins), state_bins - 1)
        price_trend = min(int((observation[2] + 1) * state_bins / 2), state_bins - 1)
        
        # Combine into single state index
        state = balance_norm * (state_bins ** 2) + shares_norm * state_bins + price_trend
        return min(state, self.state_size - 1)
    
    def choose_action(self, state):
        """Choose action using epsilon-greedy policy"""
        if np.random.random() <= self.epsilon:
            return np.random.choice(self.action_size)
        else:
            return np.argmax(self.q_table[state])
    
    def learn(self, state, action, reward, next_state, done):
        """Update Q-table using Q-learning algorithm"""
        current_q = self.q_table[state, action]
        
        if done:
            target_q = reward
        else:
            target_q = reward + self.discount_factor * np.max(self.q_table[next_state])
        
        # Q-learning update
        self.q_table[state, action] = current_q + self.learning_rate * (target_q - current_q)
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def save_model(self, filepath):
        """Save the Q-table"""
        model_data = {
            'q_table': self.q_table,
            'episode_rewards': self.episode_rewards,
            'portfolio_values': self.portfolio_values,
            'params': {
                'state_size': self.state_size,
                'action_size': self.action_size,
                'learning_rate': self.learning_rate,
                'discount_factor': self.discount_factor,
                'epsilon': self.epsilon
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load the Q-table"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.q_table = model_data['q_table']
        self.episode_rewards = model_data.get('episode_rewards', [])
        self.portfolio_values = model_data.get('portfolio_values', [])
        print(f"Model loaded from {filepath}")

class SimpleTradingEnv:
    """Simplified trading environment"""
    
    def __init__(self, data_path, initial_balance=10000):
        self.data = pd.read_csv(data_path)
        self.data['Date'] = pd.to_datetime(self.data['Date'])
        self.data = self.data.sort_values('Date').reset_index(drop=True)
        
        self.initial_balance = initial_balance
        self.transaction_cost = 0.001
        
        # Calculate returns for features
        self.data['price_change'] = self.data['Close'].pct_change().fillna(0)
        self.data['sma_5'] = self.data['Close'].rolling(5).mean().fillna(self.data['Close'])
        self.data['sma_20'] = self.data['Close'].rolling(20).mean().fillna(self.data['Close'])
        
        self.reset()
    
    def reset(self):
        """Reset environment to start of data"""
        self.current_step = 20  # Start after SMA calculation
        self.balance = self.initial_balance
        self.shares = 0
        self.total_trades = 0
        
        self.portfolio_history = []
        self.action_history = []
        
        return self._get_observation()
    
    def _get_observation(self):
        """Get current observation"""
        current_price = self.data.iloc[self.current_step]['Close']
        
        # Normalize features
        balance_norm = self.balance / self.initial_balance
        shares_norm = (self.shares * current_price) / self.initial_balance
        
        # Price trend features
        price_change = self.data.iloc[self.current_step]['price_change']
        sma_ratio = current_price / self.data.iloc[self.current_step]['sma_20']
        
        # Portfolio value
        portfolio_value = self.balance + (self.shares * current_price)
        self.portfolio_history.append(portfolio_value)
        
        return np.array([balance_norm, shares_norm, price_change, sma_ratio])
    
    def step(self, action):
        """Execute trading action"""
        current_price = self.data.iloc[self.current_step]['Close']
        reward = 0
        
        # Actions: 0=SELL, 1=HOLD, 2=BUY
        if action == 0 and self.shares > 0:  # SELL
            sell_value = self.shares * current_price
            self.balance += sell_value * (1 - self.transaction_cost)
            self.shares = 0
            self.total_trades += 1
            reward = 0.1  # Small reward for taking action
            
        elif action == 2 and self.balance > current_price:  # BUY
            max_shares = int(self.balance / current_price)
            if max_shares > 0:
                cost = max_shares * current_price * (1 + self.transaction_cost)
                if cost <= self.balance:
                    self.balance -= cost
                    self.shares += max_shares
                    self.total_trades += 1
                    reward = 0.1  # Small reward for taking action
        
        # Calculate portfolio performance reward
        portfolio_value = self.balance + (self.shares * current_price)
        if len(self.portfolio_history) > 1:
            prev_value = self.portfolio_history[-1]
            return_pct = (portfolio_value - prev_value) / prev_value
            reward += return_pct * 100  # Scale the reward
        
        self.action_history.append(action)
        
        # Move to next step
        self.current_step += 1
        done = self.current_step >= len(self.data) - 1
        
        # Final reward bonus
        if done:
            total_return = (portfolio_value - self.initial_balance) / self.initial_balance
            reward += total_return * 50  # Bonus for final performance
        
        observation = self._get_observation()
        
        info = {
            'portfolio_value': portfolio_value,
            'balance': self.balance,
            'shares': self.shares,
            'current_price': current_price,
            'total_trades': self.total_trades,
            'step': self.current_step
        }
        
        return observation, reward, done, info

def train_simple_agent(data_path, episodes=1000, save_path='simple_model.pkl'):
    """Train the simple Q-learning agent"""
    print(f"Training on data: {data_path}")
    
    # Create environment
    env = SimpleTradingEnv(data_path)
    
    # Create agent
    state_size = 1000  # Discretized state space
    action_size = 3    # SELL, HOLD, BUY
    agent = SimpleQLearningAgent(state_size, action_size)
    
    # Training loop
    scores = []
    portfolio_values = []
    
    for episode in range(episodes):
        observation = env.reset()
        state = agent.discretize_state(observation)
        total_reward = 0
        
        while True:
            action = agent.choose_action(state)
            next_observation, reward, done, info = env.step(action)
            next_state = agent.discretize_state(next_observation)
            
            agent.learn(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        scores.append(total_reward)
        portfolio_values.append(info['portfolio_value'])
        agent.episode_rewards.append(total_reward)
        agent.portfolio_values.append(info['portfolio_value'])
        
        # Print progress
        if episode % 100 == 0:
            avg_score = np.mean(scores[-100:])
            avg_portfolio = np.mean(portfolio_values[-100:])
            return_pct = (avg_portfolio - 10000) / 10000 * 100
            print(f"Episode {episode}, Avg Score: {avg_score:.2f}, "
                  f"Avg Portfolio: ${avg_portfolio:.2f}, "
                  f"Avg Return: {return_pct:.2f}%, "
                  f"Epsilon: {agent.epsilon:.3f}")
    
    # Save model
    agent.save_model(save_path)
    
    return agent, scores, portfolio_values

def test_agent(data_path, model_path, episodes=10):
    """Test the trained agent"""
    print(f"Testing agent on: {data_path}")
    
    # Load environment and agent
    env = SimpleTradingEnv(data_path)
    agent = SimpleQLearningAgent(1000, 3)
    agent.load_model(model_path)
    agent.epsilon = 0  # No exploration during testing
    
    test_results = []
    
    for episode in range(episodes):
        observation = env.reset()
        state = agent.discretize_state(observation)
        total_reward = 0
        
        while True:
            action = agent.choose_action(state)
            next_observation, reward, done, info = env.step(action)
            next_state = agent.discretize_state(next_observation)
            
            state = next_state
            total_reward += reward
            
            if done:
                final_value = info['portfolio_value']
                total_return = (final_value - 10000) / 10000 * 100
                
                result = {
                    'episode': episode + 1,
                    'total_reward': total_reward,
                    'final_portfolio_value': final_value,
                    'total_return_pct': total_return,
                    'total_trades': info['total_trades']
                }
                
                test_results.append(result)
                
                print(f"Episode {episode + 1}: Portfolio=${final_value:.2f}, "
                      f"Return={total_return:.2f}%, Trades={info['total_trades']}")
                break
    
    return test_results

def plot_training_results(scores, portfolio_values, save_path='training_results.png'):
    """Plot training results"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot scores
    ax1.plot(scores)
    ax1.set_title('Training Scores Over Episodes')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Score')
    ax1.grid(True)
    
    # Plot portfolio values
    returns = [(pv - 10000) / 10000 * 100 for pv in portfolio_values]
    ax2.plot(returns)
    ax2.set_title('Portfolio Returns Over Episodes')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Return (%)')
    ax2.axhline(y=0, color='r', linestyle='--', alpha=0.7)
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    
    print(f"Training results saved to {save_path}")

if __name__ == "__main__":
    # Example usage
    data_dir = "./data"
    models_dir = "./models"
    
    # Ensure directories exist
    os.makedirs(models_dir, exist_ok=True)
    
    # Check for available data files
    if os.path.exists(data_dir):
        csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv') and not f.startswith('us_stocks')]
        
        if csv_files:
            # Use first available CSV file
            data_file = os.path.join(data_dir, csv_files[0])
            print(f"Using data file: {data_file}")
            
            # Train agent
            model_path = os.path.join(models_dir, 'simple_trading_agent.pkl')
            agent, scores, portfolio_values = train_simple_agent(
                data_file, 
                episodes=500, 
                save_path=model_path
            )
            
            # Plot results
            plot_training_results(scores, portfolio_values)
            
            # Test agent
            test_results = test_agent(data_file, model_path, episodes=5)
            
            # Print summary
            avg_return = np.mean([r['total_return_pct'] for r in test_results])
            print(f"\nAverage test return: {avg_return:.2f}%")
            
        else:
            print("No CSV files found in data directory. Please run the data fetcher first.")
    else:
        print("Data directory not found. Please create it and add stock data.")
