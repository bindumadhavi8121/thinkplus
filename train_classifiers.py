"""
Training Module for Intent, Topic, and Difficulty Classifiers
Uses embeddings as features with scikit-learn classifiers
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.prepare_data import DataPreparer
from models.embedding_generator import EmbeddingGenerator

class QueryClassifier:
    def __init__(self):
        self.embedding_generator = EmbeddingGenerator()
        self.data_preparer = DataPreparer()
        
        # Initialize classifiers
        self.intent_classifier = None
        self.topic_classifier = None
        self.difficulty_classifier = None
        
        # Model paths
        self.models_dir = os.path.dirname(os.path.abspath(__file__))
        
    def prepare_features(self, df):
        """Generate embeddings for all questions"""
        questions = df['question'].tolist()
        embeddings = self.embedding_generator.generate_embeddings(questions)
        return embeddings
    
    def train_intent_classifier(self, X_train, y_train):
        """Train classifier for intent prediction"""
        print("\n🎯 Training Intent Classifier...")
        
        # Use Logistic Regression with OvR (One-vs-Rest) for multi-class
        classifier = LogisticRegression(
            multi_class='ovr',
            max_iter=1000,
            random_state=42,
            class_weight='balanced'  # Handle imbalanced classes
        )
        
        # Train with cross-validation
        scores = cross_val_score(classifier, X_train, y_train, cv=5)
        print(f"📊 Cross-validation scores: {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")
        
        classifier.fit(X_train, y_train)
        return classifier
    
    def train_topic_classifier(self, X_train, y_train):
        """Train classifier for topic prediction"""
        print("\n📚 Training Topic Classifier...")
        
        classifier = LogisticRegression(
            multi_class='ovr',
            max_iter=1000,
            random_state=42
        )
        
        scores = cross_val_score(classifier, X_train, y_train, cv=5)
        print(f"📊 Cross-validation scores: {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")
        
        classifier.fit(X_train, y_train)
        return classifier
    
    def train_difficulty_classifier(self, X_train, y_train):
        """Train classifier for difficulty level prediction"""
        print("\n📈 Training Difficulty Classifier...")
        
        classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        
        scores = cross_val_score(classifier, X_train, y_train, cv=5)
        print(f"📊 Cross-validation scores: {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")
        
        classifier.fit(X_train, y_train)
        return classifier
    
    def evaluate_classifier(self, classifier, X_test, y_test, name):
        """Evaluate classifier performance"""
        y_pred = classifier.predict(X_test)
        
        # Get prediction probabilities
        if hasattr(classifier, 'predict_proba'):
            y_proba = classifier.predict_proba(X_test)
            confidence = y_proba.max(axis=1).mean()
            print(f"📊 Average confidence: {confidence:.3f}")
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n✅ {name} Accuracy: {accuracy:.3f}")
        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred))
        
        return accuracy
    
    def train_all(self, df=None):
        """Train all three classifiers"""
        
        # Load data if not provided
        if df is None:
            df = self.data_preparer.prepare_dataset()
        
        # Generate embeddings
        print("🔄 Generating embeddings for all questions...")
        X = self.prepare_features(df)
        
        # Get labels
        y_intent = df['intent']
        y_topic = df['topic']
        y_difficulty = df['difficulty']
        
        # Split data (80-20)
        X_train, X_test, y_intent_train, y_intent_test = train_test_split(
            X, y_intent, test_size=0.2, random_state=42, stratify=y_intent
        )
        _, _, y_topic_train, y_topic_test = train_test_split(
            X, y_topic, test_size=0.2, random_state=42, stratify=y_topic
        )
        _, _, y_diff_train, y_diff_test = train_test_split(
            X, y_difficulty, test_size=0.2, random_state=42, stratify=y_difficulty
        )
        
        print(f"\n📊 Training set size: {len(X_train)}")
        print(f"📊 Test set size: {len(X_test)}")
        
        # Train classifiers
        self.intent_classifier = self.train_intent_classifier(X_train, y_intent_train)
        self.topic_classifier = self.train_topic_classifier(X_train, y_topic_train)
        self.difficulty_classifier = self.train_difficulty_classifier(X_train, y_diff_train)
        
        # Evaluate
        print("\n" + "="*50)
        print("📈 MODEL EVALUATION")
        print("="*50)
        
        intent_acc = self.evaluate_classifier(self.intent_classifier, X_test, y_intent_test, "Intent Classifier")
        topic_acc = self.evaluate_classifier(self.topic_classifier, X_test, y_topic_test, "Topic Classifier")
        diff_acc = self.evaluate_classifier(self.difficulty_classifier, X_test, y_diff_test, "Difficulty Classifier")
        
        # Save models
        self.save_models()
        
        return {
            'intent_accuracy': intent_acc,
            'topic_accuracy': topic_acc,
            'difficulty_accuracy': diff_acc
        }
    
    def save_models(self):
        """Save trained models to disk"""
        joblib.dump(self.intent_classifier, os.path.join(self.models_dir, 'intent_classifier.pkl'))
        joblib.dump(self.topic_classifier, os.path.join(self.models_dir, 'topic_classifier.pkl'))
        joblib.dump(self.difficulty_classifier, os.path.join(self.models_dir, 'difficulty_classifier.pkl'))
        
        # Save label encoders
        label_info = {
            'intent_classes': self.intent_classifier.classes_.tolist(),
            'topic_classes': self.topic_classifier.classes_.tolist(),
            'difficulty_classes': self.difficulty_classifier.classes_.tolist()
        }
        joblib.dump(label_info, os.path.join(self.models_dir, 'label_info.pkl'))
        
        print("\n💾 Models saved successfully!")
    
    def load_models(self):
        """Load trained models from disk"""
        try:
            self.intent_classifier = joblib.load(os.path.join(self.models_dir, 'intent_classifier.pkl'))
            self.topic_classifier = joblib.load(os.path.join(self.models_dir, 'topic_classifier.pkl'))
            self.difficulty_classifier = joblib.load(os.path.join(self.models_dir, 'difficulty_classifier.pkl'))
            self.label_info = joblib.load(os.path.join(self.models_dir, 'label_info.pkl'))
            print("✅ Models loaded successfully!")
            return True
        except:
            print("⚠️  No trained models found. Please train first.")
            return False

if __name__ == "__main__":
    # Train all classifiers
    trainer = QueryClassifier()
    results = trainer.train_all()
    
    print("\n" + "="*50)
    print("🎉 TRAINING COMPLETE!")
    print("="*50)
    print(f"Intent Classifier Accuracy: {results['intent_accuracy']:.3f}")
    print(f"Topic Classifier Accuracy: {results['topic_accuracy']:.3f}")
    print(f"Difficulty Classifier Accuracy: {results['difficulty_accuracy']:.3f}")