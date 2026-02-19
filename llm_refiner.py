"""
LLM Refinement Module
Uses a small language model to refine intent predictions when confidence is low
"""

from transformers import pipeline
import torch
import os

class IntentRefiner:
    def __init__(self, use_gpu=False):
        """
        Initialize with a small LLM for intent refinement
        Using a small model to keep it lightweight (< 1GB)
        """
        self.device = 0 if use_gpu and torch.cuda.is_available() else -1
        
        # Use a small, efficient model for classification
        print("🔄 Loading LLM for intent refinement...")
        try:
            self.classifier = pipeline(
                "text-classification",
                model="facebook/bart-large-mnli",  # Zero-shot classifier
                device=self.device
            )
            self.use_llm = True
            print("✅ LLM loaded successfully!")
        except Exception as e:
            print(f"⚠️  Could not load LLM: {e}")
            print("Using fallback rule-based refinement")
            self.use_llm = False
    
    def refine_intent(self, query, initial_intent, confidence):
        """
        Refine intent prediction using LLM if confidence is low
        
        Args:
            query: Original student query
            initial_intent: Intent from classifier
            confidence: Confidence score from classifier
            
        Returns:
            Refined intent or original if confidence is high
        """
        
        # If confidence is high enough, return initial intent
        if confidence > 0.8:
            return initial_intent, confidence
        
        print(f"🔄 Refining intent for query (confidence: {confidence:.2f})")
        
        if self.use_llm:
            # Use zero-shot classification for refinement
            candidate_labels = ['Explanation', 'Example', 'Doubt clarification', 'Revision']
            
            try:
                result = self.classifier(
                    query,
                    candidate_labels=candidate_labels,
                    multi_label=False
                )
                
                refined_intent = result['labels'][0]
                refined_confidence = result['scores'][0]
                
                print(f"✅ Refined intent: {refined_intent} (confidence: {refined_confidence:.2f})")
                return refined_intent, refined_confidence
                
            except Exception as e:
                print(f"⚠️ LLM refinement failed: {e}")
                return initial_intent, confidence
        else:
            # Fallback: rule-based refinement
            return self.rule_based_refinement(query, initial_intent)
    
    def rule_based_refinement(self, query, initial_intent):
        """Simple rule-based refinement as fallback"""
        q_lower = query.lower()
        
        # Check for specific patterns
        if 'example' in q_lower or 'instance' in q_lower:
            return 'Example', 0.7
        elif 'why' in q_lower or 'how' in q_lower or 'explain' in q_lower:
            return 'Explanation', 0.7
        elif '?' in q_lower and len(q_lower.split()) < 15:
            return 'Doubt clarification', 0.65
        else:
            return initial_intent, 0.6

# Simple wrapper for easy import
def get_refiner():
    """Factory function to get refiner instance"""
    return IntentRefiner()