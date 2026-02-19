"""
FastAPI Application for Student Query Understanding
Provides endpoint for query classification
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import sys
import os
import numpy as np

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.embedding_generator import EmbeddingGenerator
from models.train_classifiers import QueryClassifier
from models.llm_refiner import get_refiner

# Initialize FastAPI app
app = FastAPI(
    title="Student Query Understanding API",
    description="Classifies student queries into intent, topic, and difficulty level",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class Query(BaseModel):
    text: str

class Prediction(BaseModel):
    intent: str
    topic: str
    difficulty_level: str
    confidence: float
    refined: bool = False

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

# Global variables for models
embedding_generator = None
classifier = None
refiner = None

@app.on_event("startup")
async def load_models():
    """Load models on startup"""
    global embedding_generator, classifier, refiner
    
    print("🚀 Starting API server...")
    
    # Load embedding generator
    print("📦 Loading embedding generator...")
    embedding_generator = EmbeddingGenerator()
    
    # Load classifiers
    print("📦 Loading classifiers...")
    classifier = QueryClassifier()
    if not classifier.load_models():
        print("⚠️  No trained models found. Please train models first.")
    
    # Load refiner
    print("📦 Loading intent refiner...")
    refiner = get_refiner()
    
    print("✅ All models loaded successfully!")

@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=classifier.intent_classifier is not None
    )

@app.post("/predict", response_model=Prediction)
async def predict(query: Query):
    """
    Predict intent, topic, and difficulty for a student query
    
    Args:
        query: Query object with text field
        
    Returns:
        Prediction with intent, topic, difficulty, and confidence
    """
    try:
        # Check if models are loaded
        if not classifier.intent_classifier:
            raise HTTPException(status_code=503, detail="Models not loaded. Please train first.")
        
        # Generate embedding for the query
        embedding = embedding_generator.generate_embeddings([query.text])
        
        # Get predictions and confidence for intent
        intent_proba = classifier.intent_classifier.predict_proba(embedding)
        intent_idx = intent_proba.argmax()
        intent = classifier.intent_classifier.classes_[intent_idx]
        confidence = float(intent_proba[0][intent_idx])
        
        # Refine intent if confidence is low
        refined = False
        if confidence < 0.7 and refiner:
            refined_intent, refined_confidence = refiner.refine_intent(
                query.text, intent, confidence
            )
            if refined_intent != intent:
                refined = True
                intent = refined_intent
                confidence = refined_confidence
        
        # Get topic prediction
        topic_proba = classifier.topic_classifier.predict_proba(embedding)
        topic_idx = topic_proba.argmax()
        topic = classifier.topic_classifier.classes_[topic_idx]
        
        # Get difficulty prediction
        difficulty_proba = classifier.difficulty_classifier.predict_proba(embedding)
        difficulty_idx = difficulty_proba.argmax()
        difficulty = classifier.difficulty_classifier.classes_[difficulty_idx]
        
        return Prediction(
            intent=intent,
            topic=topic,
            difficulty_level=difficulty,
            confidence=confidence,
            refined=refined
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/info")
async def get_info():
    """Get model information"""
    if not classifier.intent_classifier:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    return {
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_dimension": 384,
        "intent_classes": classifier.label_info.get('intent_classes', []),
        "topic_classes": classifier.label_info.get('topic_classes', []),
        "difficulty_classes": classifier.label_info.get('difficulty_classes', []),
        "llm_refinement": refiner.use_llm if refiner else False
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)