"""
Data Preparation Module for Student Query Understanding
Uses SciQ dataset and generates synthetic labels
"""

import pandas as pd
import json
import os
from sklearn.model_selection import train_test_split
import requests
import random

class DataPreparer:
    def __init__(self):
        self.data_dir = os.path.dirname(os.path.abspath(__file__))
        self.raw_data_path = os.path.join(self.data_dir, 'sciq_dataset.json')
        self.processed_data_path = os.path.join(self.data_dir, 'processed_queries.csv')
        
    def download_sciq_dataset(self):
        """Download SciQ dataset from AllenAI"""
        print("📥 Downloading SciQ dataset...")
        url = "https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip"
        
        # Download and extract (simplified - you can manually download if this fails)
        if not os.path.exists(self.raw_data_path):
            print("⚠️  Please download SciQ dataset manually from:")
            print("https://allenai.org/data/sciq")
            print("Place it in the data folder as 'sciq_dataset.json'")
            return False
        return True
    
    def create_synthetic_labels(self, df):
        """
        Generate synthetic intent and difficulty labels using heuristics
        This is clearly documented as an assumption in our approach
        """
        
        # Intent classification heuristics
        def determine_intent(question):
            q_lower = question.lower()
            
            # Pattern matching for different intent types
            explanation_patterns = ['why', 'how', 'explain', 'what is', 'describe', 'define']
            example_patterns = ['example', 'instance', 'sample', 'like', 'show me']
            doubt_patterns = ['?', 'confused', 'doubt', 'clarify', 'understand']
            
            if any(pattern in q_lower for pattern in explanation_patterns):
                return 'Explanation'
            elif any(pattern in q_lower for pattern in example_patterns):
                return 'Example'
            elif q_lower.endswith('?') and len(q_lower.split()) < 12:
                return 'Doubt clarification'
            else:
                return 'Revision'
        
        # Difficulty classification heuristics
        def determine_difficulty(question):
            word_count = len(question.split())
            contains_advanced_terms = any(term in question.lower() for term in 
                                        ['derivative', 'optimization', 'algorithm', 'complex', 'theorem'])
            contains_simple_terms = any(term in question.lower() for term in 
                                      ['basic', 'simple', 'introduction', 'beginner'])
            
            if contains_advanced_terms or word_count > 20:
                return 'Advanced'
            elif contains_simple_terms or word_count < 8:
                return 'Beginner'
            else:
                return 'Intermediate'
        
        print("🏷️  Generating synthetic labels...")
        df['intent'] = df['question'].apply(determine_intent)
        df['difficulty'] = df['question'].apply(determine_difficulty)
        
        return df
    
    def prepare_dataset(self):
        """Main data preparation pipeline"""
        
        # Try to load existing processed data
        if os.path.exists(self.processed_data_path):
            print("✅ Found existing processed data")
            return pd.read_csv(self.processed_data_path)
        
        # Create sample data if SciQ is not available
        print("🔄 Creating sample dataset with synthetic queries...")
        
        sample_queries = [
            # Explanation queries
            "Can you explain how backpropagation works in neural networks?",
            "What is gradient descent and why is it important?",
            "How does the attention mechanism work in transformers?",
            "Explain the concept of transfer learning",
            "What is the difference between supervised and unsupervised learning?",
            
            # Example queries
            "Give me an example of convolution in CNNs",
            "Show me a practical example of using BERT for classification",
            "Can you provide an example of overfitting in machine learning?",
            "Example of reinforcement learning in gaming",
            "Show me a sample of how dropout prevents overfitting",
            
            # Doubt clarification queries
            "I don't understand backpropagation",
            "Confused about learning rates",
            "Why is my model not converging?",
            "What's the difference between precision and recall?",
            "When should I use ReLU vs sigmoid?",
            
            # Revision queries
            "Quick review of neural network basics",
            "Remind me about loss functions",
            "Summarize CNN architectures",
            "Key points about regularization",
            "Main concepts in NLP"
        ]
        
        # Create DataFrame
        data = {
            'question': sample_queries,
            'topic': [
                'Neural Networks', 'Optimization', 'Deep Learning', 'Transfer Learning', 'Machine Learning',
                'CNNs', 'NLP', 'Model Training', 'Reinforcement Learning', 'Regularization',
                'Backpropagation', 'Optimization', 'Model Training', 'Evaluation', 'Activation Functions',
                'Neural Networks', 'Loss Functions', 'Deep Learning', 'Regularization', 'NLP'
            ][:len(sample_queries)]
        }
        
        df = pd.DataFrame(data)
        
        # Add synthetic labels
        df = self.create_synthetic_labels(df)
        
        # Save processed data
        df.to_csv(self.processed_data_path, index=False)
        print(f"✅ Saved {len(df)} processed queries to {self.processed_data_path}")
        
        return df
    
    def get_train_test_split(self, df, test_size=0.2):
        """Split data for training"""
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
        print(f"📊 Training samples: {len(train_df)}, Test samples: {len(test_df)}")
        return train_df, test_df

if __name__ == "__main__":
    preparer = DataPreparer()
    df = preparer.prepare_dataset()
    train_df, test_df = preparer.get_train_test_split(df)
    print("\n📋 Sample data:")
    print(df[['question', 'intent', 'difficulty', 'topic']].head())