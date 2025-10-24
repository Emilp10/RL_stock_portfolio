import numpy as np
import pandas as pd
from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import os
import pickle
from datetime import datetime

class TradingCallback(BaseCallback):
    """Callback for monitoring training progress"""
    
    def __init__(self, verbose=0):
        super(TradingCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        
    def _on_step(self) -> bool:
        return True
    
    def _on_rollout_end(self) -> None:
        if len(self.locals.get('infos', [])) > 0:
            for info in self.locals['infos']:
                if 'episode' in info:
                    self.episode_rewards.append(info['episode']['r'])
                    self.episode_lengths.append(info['episode']['l'])

class ModernTradingAgent:
    """Modern RL Trading Agent using Stable Baselines3"""
    
    def __init__(self, env, algorithm='PPO', model_dir='./models'):
        self.env = env
        self.algorithm = algorithm
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        
        # Create vectorized environment
        self.vec_env = DummyVecEnv([lambda: env])
        
        # Initialize model
        self.model = self._create_model()
        self.training_history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'portfolio_values': [],
            'timestamps': []
        }
    
    def _create_model(self):
        """Create the RL model"""
        common_kwargs = {
            'env': self.vec_env,
            'verbose': 1,
            'tensorboard_log': f"{self.model_dir}/tensorboard/"
        }
        
        if self.algorithm == 'PPO':
            return PPO(
                'MlpPolicy',
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                **common_kwargs
            )
        elif self.algorithm == 'DQN':
            return DQN(
                'MlpPolicy',
                learning_rate=1e-4,
                batch_size=32,
                buffer_size=10000,
                learning_starts=1000,
                target_update_interval=500,
                train_freq=4,
                gamma=0.99,
                exploration_fraction=0.1,
                exploration_initial_eps=1.0,
                exploration_final_eps=0.05,
                **common_kwargs
            )
        elif self.algorithm == 'A2C':
            return A2C(
                'MlpPolicy',
                learning_rate=7e-4,
                n_steps=5,
                gamma=0.99,
                gae_lambda=1.0,
                ent_coef=0.01,
                vf_coef=0.25,
                **common_kwargs
            )
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
    
    def train(self, total_timesteps=50000, save_freq=10000):
        """Train the agent"""
        print(f"Starting training with {self.algorithm} for {total_timesteps} timesteps...")
        
        # Create callback for monitoring
        callback = TradingCallback()
        
        # Train the model
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=True
        )
        
        # Save the model
        model_path = os.path.join(self.model_dir, f'{self.algorithm}_trading_model')
        self.model.save(model_path)
        print(f"Model saved to {model_path}")
        
        # Save training history
        self.training_history['episode_rewards'] = callback.episode_rewards
        self.training_history['episode_lengths'] = callback.episode_lengths
        self.training_history['timestamps'] = [datetime.now()] * len(callback.episode_rewards)
        
        history_path = os.path.join(self.model_dir, f'{self.algorithm}_training_history.pkl')
        with open(history_path, 'wb') as f:
            pickle.dump(self.training_history, f)
        
        return self.training_history
    
    def load_model(self, model_path=None):
        """Load a trained model"""
        if model_path is None:
            model_path = os.path.join(self.model_dir, f'{self.algorithm}_trading_model')
        
        if self.algorithm == 'PPO':
            self.model = PPO.load(model_path, env=self.vec_env)
        elif self.algorithm == 'DQN':
            self.model = DQN.load(model_path, env=self.vec_env)
        elif self.algorithm == 'A2C':
            self.model = A2C.load(model_path, env=self.vec_env)
        
        print(f"Model loaded from {model_path}")
    
    def test(self, num_episodes=10):
        """Test the trained agent"""
        print(f"Testing agent for {num_episodes} episodes...")
        
        episode_results = []
        
        for episode in range(num_episodes):
            obs = self.env.reset()
            done = False
            episode_reward = 0
            episode_trades = 0
            actions_taken = []
            
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, info = self.env.step(action)
                episode_reward += reward
                actions_taken.append(action)
                
                if 'action' in info and info['action'] in ['BUY', 'SELL']:
                    episode_trades += 1
            
            # Get final performance metrics
            metrics = self.env.get_performance_metrics()
            
            episode_result = {
                'episode': episode + 1,
                'total_reward': episode_reward,
                'total_trades': episode_trades,
                'actions': actions_taken,
                **metrics
            }
            
            episode_results.append(episode_result)
            
            print(f"Episode {episode + 1}: Reward={episode_reward:.2f}, "
                  f"Return={metrics.get('total_return', 0)*100:.2f}%, "
                  f"Trades={episode_trades}, "
                  f"Final Value=${metrics.get('final_portfolio_value', 0):.2f}")
        
        return episode_results
    
    def predict_action(self, observation):
        """Predict action for a given observation"""
        action, _ = self.model.predict(observation, deterministic=True)
        return action
    
    def get_action_probabilities(self, observation):
        """Get action probabilities (if supported by the algorithm)"""
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(observation)
        else:
            # For deterministic policies, return one-hot encoding
            action = self.predict_action(observation)
            probs = np.zeros(self.env.action_space.n)
            probs[action] = 1.0
            return probs

def train_multiple_algorithms(env, algorithms=['PPO', 'DQN', 'A2C'], timesteps=30000):
    """Train multiple algorithms and compare performance"""
    results = {}
    
    for algo in algorithms:
        print(f"\n{'='*50}")
        print(f"Training {algo}")
        print(f"{'='*50}")
        
        agent = ModernTradingAgent(env, algorithm=algo)
        training_history = agent.train(total_timesteps=timesteps)
        test_results = agent.test(num_episodes=5)
        
        results[algo] = {
            'agent': agent,
            'training_history': training_history,
            'test_results': test_results
        }
    
    return results

if __name__ == "__main__":
    # Example usage
    from trading_env import ModernTradingEnv
    
    # Create environment
    env = ModernTradingEnv(data_dir="../data")
    
    # Train a single agent
    agent = ModernTradingAgent(env, algorithm='PPO')
    training_history = agent.train(total_timesteps=20000)
    test_results = agent.test(num_episodes=3)
    
    print("\nTraining completed!")
    print(f"Test Results Summary:")
    avg_return = np.mean([r['total_return'] for r in test_results]) * 100
    print(f"Average Return: {avg_return:.2f}%")
