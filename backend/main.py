from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
import os
from functools import lru_cache
import json
import base64
import hashlib
import hmac
import secrets
import re
import threading

from fastapi import FastAPI, HTTPException, Depends, status, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, Integer, String, Boolean, DateTime, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import IntegrityError
from pydantic import BaseModel, EmailStr
from jwt import encode, decode, PyJWTError
import requests
from dotenv import load_dotenv

try:
    import joblib
    import sklearn
except ImportError:
    joblib = None
    sklearn = None

load_dotenv()

# Configuration
GEMINI_API_KEY = (os.getenv('GEMINI_API_KEY') or '').strip()
OPENROUTER_API_KEY = (os.getenv('OPENROUTER_API_KEY') or '').strip()
OPENROUTER_BASE_URL = (os.getenv('OPENROUTER_BASE_URL') or 'https://openrouter.ai/api/v1').rstrip('/')
APP_BASE_URL = (os.getenv('APP_BASE_URL') or '').strip()
APP_NAME = (os.getenv('APP_NAME') or 'Dionysus').strip()
SERVER_KEEPALIVE_ENABLED = (os.getenv('SERVER_KEEPALIVE_ENABLED', 'true').strip().lower() in {'1', 'true', 'yes', 'on'})
SERVER_KEEPALIVE_INTERVAL_SECONDS = max(60, int(os.getenv('SERVER_KEEPALIVE_INTERVAL_SECONDS', 180)))
SERVER_KEEPALIVE_TARGET_URL = (os.getenv('SERVER_KEEPALIVE_TARGET_URL') or '').strip()
JWT_SECRET = os.getenv('JWT_SECRET', 'your-secret-key-change-in-production')
DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///./zenify.db')
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv('ACCESS_TOKEN_EXPIRE_MINUTES', 480))
DEFAULT_CHAT_MODEL = os.getenv('DEFAULT_CHAT_MODEL', 'openai/gpt-4o-mini')
OPENROUTER_ENABLE_REASONING = os.getenv('OPENROUTER_ENABLE_REASONING', 'true').strip().lower() in {'1', 'true', 'yes', 'on'}
FRONTEND_ORIGINS = [
    origin.strip().rstrip('/')
    for origin in os.getenv('FRONTEND_ORIGINS', 'http://localhost:5173').split(',')
    if origin.strip()
]
FRONTEND_ORIGIN_REGEX = os.getenv('FRONTEND_ORIGIN_REGEX', r'https://.*\.vercel\.app').strip()
# Normalize common env escaping mistakes like https://.*\\.vercel\\.app
FRONTEND_ORIGIN_REGEX = FRONTEND_ORIGIN_REGEX.replace('\\\\', '\\')
if not FRONTEND_ORIGIN_REGEX:
    FRONTEND_ORIGIN_REGEX = r'https://.*\.vercel\.app'
try:
    re.compile(FRONTEND_ORIGIN_REGEX)
except re.error:
    FRONTEND_ORIGIN_REGEX = r'https://.*\.vercel\.app'
PASSWORD_HASH_ITERATIONS = int(os.getenv('PASSWORD_HASH_ITERATIONS', 210000))
ADMIN_EMAILS = {
    email.strip().lower()
    for email in os.getenv('ADMIN_EMAILS', '').split(',')
    if email.strip()
}

# Use psycopg driver for PostgreSQL connections (Render Python 3.14 compatible)
if DATABASE_URL.startswith('postgresql://') and '+psycopg' not in DATABASE_URL:
    DATABASE_URL = DATABASE_URL.replace('postgresql://', 'postgresql+psycopg://', 1)

if len(JWT_SECRET) < 32:
    raise ValueError('JWT_SECRET must be at least 32 characters')

# Database setup
engine = create_engine(DATABASE_URL, connect_args={'check_same_thread': False} if 'sqlite' in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# Database models - defined BEFORE metadata.create_all
class User(Base):
    __tablename__ = 'users'
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True)
    password_hash = Column('hashed_password', String)
    full_name = Column(String, nullable=True)
    role = Column(String, default='student')  # student, counselor, admin
    specialization = Column(String, nullable=True)  # For counselors
    is_available = Column(Boolean, default=True)  # For counselors
    is_admin = Column(Boolean, default=False)
    id_number = Column(String, nullable=True)  # For counselor verification
    cv_resume_base64 = Column(String, nullable=True)  # Base64 encoded CV/Resume
    institution = Column(String, nullable=True)  # Counseling institution
    verification_status = Column(String, default='pending')  # pending, verified, rejected
    created_at = Column(DateTime, default=datetime.utcnow)


class ContactRequest(Base):
    __tablename__ = 'contact_requests'
    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(Integer, nullable=False, index=True)
    counselor_id = Column(Integer, nullable=False, index=True)
    status = Column(String, default='pending')  # pending, accepted, rejected
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class CounselorChat(Base):
    __tablename__ = 'counselor_chats'
    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(Integer, nullable=False, index=True)
    sender_id = Column(Integer, nullable=False)  # user id of sender
    receiver_id = Column(Integer, nullable=False)  # user id of receiver
    content = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class Article(Base):
    __tablename__ = 'articles'
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    content = Column(String, nullable=False)
    author = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class ArticleHighlight(Base):
    __tablename__ = 'article_highlights'
    id = Column(Integer, primary_key=True, index=True)
    article_id = Column(Integer, nullable=False, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    content = Column(String, nullable=False)
    color = Column(String, default='yellow')
    created_at = Column(DateTime, default=datetime.utcnow)


class ArticleComment(Base):
    __tablename__ = 'article_comments'
    id = Column(Integer, primary_key=True, index=True)
    article_id = Column(Integer, nullable=False, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    user_name = Column(String, nullable=False)
    content = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    moderated = Column(Boolean, default=False)
    moderated_by = Column(String, nullable=True)


class FlaggedEvent(Base):
    __tablename__ = 'flagged_events'
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    user_email = Column(String, nullable=False)
    conversation_id = Column(String, nullable=True, index=True)
    content_type = Column(String, nullable=False, default='chat')
    content = Column(String, nullable=False)
    reason = Column(String, nullable=False)
    risk_level = Column(String, nullable=False, index=True)
    reviewed = Column(Boolean, default=False)
    reviewed_at = Column(DateTime, nullable=True)
    reviewed_by = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


def migrate_database():
    """Add missing columns to existing tables for SQLite"""
    if 'sqlite' not in DATABASE_URL:
        return
    
    try:
        from sqlalchemy import inspect, text
        inspector = inspect(engine)
        
        if inspector.has_table('users'):
            columns = inspector.get_columns('users')
            existing_cols = {col['name'] for col in columns}
            
            with engine.connect() as conn:
                if 'role' not in existing_cols:
                    conn.execute(text('ALTER TABLE users ADD COLUMN role TEXT DEFAULT "student"'))
                if 'specialization' not in existing_cols:
                    conn.execute(text('ALTER TABLE users ADD COLUMN specialization TEXT'))
                if 'is_available' not in existing_cols:
                    conn.execute(text('ALTER TABLE users ADD COLUMN is_available BOOLEAN DEFAULT 1'))
                if 'id_number' not in existing_cols:
                    conn.execute(text('ALTER TABLE users ADD COLUMN id_number TEXT'))
                if 'cv_resume_base64' not in existing_cols:
                    conn.execute(text('ALTER TABLE users ADD COLUMN cv_resume_base64 TEXT'))
                if 'institution' not in existing_cols:
                    conn.execute(text('ALTER TABLE users ADD COLUMN institution TEXT'))
                if 'verification_status' not in existing_cols:
                    conn.execute(text('ALTER TABLE users ADD COLUMN verification_status TEXT DEFAULT "pending"'))
                conn.commit()
    except Exception as e:
        print(f"Migration warning: {e}")


migrate_database()
Base.metadata.create_all(bind=engine)

# Pydantic models
class UserCreate(BaseModel):
    email: EmailStr
    password: str
    full_name: Optional[str] = None

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class UserResponse(BaseModel):
    id: int
    email: str
    full_name: Optional[str]
    role: str
    specialization: Optional[str] = None
    is_available: Optional[bool] = None
    is_admin: bool = False
    id_number: Optional[str] = None
    cv_resume_base64: Optional[str] = None
    institution: Optional[str] = None
    verification_status: str = 'pending'

    class Config:
        from_attributes = True

class AuthResponse(BaseModel):
    access_token: str
    token_type: str = 'bearer'
    user: UserResponse

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str = DEFAULT_CHAT_MODEL

class ChatResponse(BaseModel):
    content: str
    role: str = 'assistant'

# Suicide Risk Analysis Models
class SuicideAnalysisRequest(BaseModel):
    text: str
    conversation_id: Optional[str] = None
    user_id: Optional[str] = None
    context_messages: List[Dict[str, Any]] = []

class RiskAnalysisResponse(BaseModel):
    risk_level: str
    confidence: float
    risk_factors: List[str]
    contextual_cues: List[str]
    mcp_classification: bool
    recommended_action: str
    flagged: bool
    knowledge_base_matches: List[str]


class FlaggedEventCreate(BaseModel):
    conversation_id: Optional[str] = None
    type: str = 'chat'
    content: str
    reason: str
    risk_level: str


class FlaggedEventReview(BaseModel):
    reviewed: bool = True
    reviewed_by: Optional[str] = None


class FlaggedEventResponse(BaseModel):
    id: str
    type: str
    content: str
    reason: str
    riskLevel: str
    timestamp: int
    reviewed: bool
    reviewedAt: Optional[int] = None
    reviewedBy: Optional[str] = None
    userId: Optional[str] = None
    userEmail: Optional[str] = None


# Counselor Models
class CounselorResponse(BaseModel):
    id: int
    full_name: Optional[str]
    email: str
    specialization: Optional[str]
    is_available: bool
    institution: Optional[str] = None
    verification_status: str = 'pending'

    class Config:
        from_attributes = True


class ContactRequestCreate(BaseModel):
    counselor_id: int


class ContactRequestResponse(BaseModel):
    id: int
    student_id: int
    counselor_id: int
    status: str
    created_at: int
    updated_at: Optional[int] = None
    counselor_name: Optional[str] = None
    student_name: Optional[str] = None


class CounselorChatMessage(BaseModel):
    sender_id: int
    receiver_id: int
    content: str


class CounselorChatResponse(BaseModel):
    id: int
    request_id: int
    sender_id: int
    receiver_id: int
    content: str
    created_at: int


class WeeklyReportResponse(BaseModel):
    date_range: Dict[str, int]
    mood_summary: List[Dict[str, Any]]
    journal_highlights: List[Dict[str, Any]]
    chat_summary: List[Dict[str, Any]]
    generated_at: int


# FastAPI app
app = FastAPI(title='Dionysus API', version='1.0.0')

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_origin_regex=FRONTEND_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

# ========== SUICIDE DETECTION RAG SYSTEM ==========

class SimplifiedSuicideDetectionRAG:
    """ML-powered suicide risk detection system using logistic regression and pattern matching"""
    
    def __init__(self):
        self.mcp_model = None
        self.mcp_vectorizer = None
        self.load_models()
        self.load_patterns()
    
    def load_models(self):
        """Load pre-trained ML models from MCP directory"""
        if not joblib:
            print("Warning: joblib not available, ML models will not be loaded")
            return
        
        try:
            mcp_path = os.path.join(os.path.dirname(__file__), '..', 'MCP')
            vectorizer_path = os.path.join(mcp_path, 'vectorizer.joblib')
            model_path = os.path.join(mcp_path, 'logreg_model.joblib')
            
            if os.path.exists(vectorizer_path) and os.path.exists(model_path):
                self.mcp_vectorizer = joblib.load(vectorizer_path)
                self.mcp_model = joblib.load(model_path)
                print("✓ ML models loaded successfully from MCP directory")
            else:
                print(f"Warning: Model files not found in {mcp_path}")
        except Exception as e:
            print(f"Warning: Could not load ML models: {e}")
    
    def load_patterns(self):
        """Load suicide detection patterns"""
        self.direct_patterns = [
            'i want to kill myself', 'i am going to kill myself', 'i plan to end my life',
            'i am going to commit suicide', 'i have decided to die', 'i will take my own life',
            'tonight is my last night', 'i have a plan to', 'i already have the', 'i know how i will',
            'i want to die', 'i should be dead', 'i am done with life', 'i am ending it all'
        ]
        
        self.indirect_patterns = [
            'i can\'t go on anymore', 'there\'s no point in living', 'everyone would be better without me',
            'i feel like giving up', 'life is too hard', 'i don\'t see a way out',
            'i feel trapped', 'nothing will ever get better', 'i am a burden to everyone',
            'i just want the pain to stop', 'hopeless', 'worthless', 'empty', 'numb',
            'i am tired of being here', 'i wish i could disappear', 'no reason to wake up'
        ]
        
        self.method_patterns = [
            'pills', 'rope', 'bridge', 'gun', 'knife', 'overdose',
            'hanging', 'jumping', 'drowning', 'cutting', 'poison',
            'carbon monoxide', 'razor', 'train tracks'
        ]
        
        self.temporal_patterns = [
            'tonight is my last', 'today i will end', 'tomorrow i plan to', 'this weekend i will',
            'when i get home tonight', 'after this conversation', 'in the morning i will',
            'by tonight', 'before tomorrow', 'very soon i will',
            'right now', 'goodbye everyone', 'final message'
        ]

        self.protective_patterns = [
            'i am safe', 'i am not suicidal', 'i do not want to die', 'i don\'t want to kill myself',
            'i reached out for help', 'i called 988', 'my family needs me', 'i want to get better',
            'i have a therapist', 'i have support', 'i will not hurt myself', 'i have no plan'
        ]
    
    def mcp_classify(self, text: str) -> tuple[bool, float]:
        """Use ML model for suicide detection"""
        if not self.mcp_vectorizer or not self.mcp_model:
            return False, 0.0
        
        try:
            X = self.mcp_vectorizer.transform([text])
            prediction = self.mcp_model.predict(X)[0]
            probability = self.mcp_model.predict_proba(X)[0]
            confidence = max(probability)
            return bool(prediction), float(confidence)
        except Exception as e:
            print(f"ML classification error: {e}")
            return False, 0.0
    
    def analyze_patterns(self, text: str) -> tuple[int, List[str]]:
        """Analyze text for suicide risk patterns"""
        text_lower = text.lower()
        risk_score: float = 0
        risk_factors = []
        
        for pattern in self.direct_patterns:
            if pattern in text_lower:
                risk_score += 10
                risk_factors.append(f"Direct threat: {pattern}")
        
        for pattern in self.indirect_patterns:
            if pattern in text_lower:
                risk_score += 6
                risk_factors.append(f"Indirect indicator: {pattern}")
        
        for pattern in self.method_patterns:
            if pattern in text_lower:
                risk_score += 8
                risk_factors.append(f"Method reference: {pattern}")
        
        for pattern in self.temporal_patterns:
            if pattern in text_lower:
                risk_score += 7
                risk_factors.append(f"Temporal indicator: {pattern}")
        
        return int(risk_score), risk_factors

    def analyze_protective_signals(self, text: str) -> tuple[int, List[str]]:
        """Detect statements indicating safety intent or active help-seeking"""
        text_lower = text.lower()
        protective_score = 0
        protective_cues: List[str] = []

        for pattern in self.protective_patterns:
            if pattern in text_lower:
                protective_score += 3
                protective_cues.append(f"Protective factor: {pattern}")

        # Extra boost when user explicitly asks for support/help
        for cue in ['can you help me', 'i need help', 'i need support', 'i want help']:
            if cue in text_lower:
                protective_score += 2
                protective_cues.append(f"Help-seeking cue: {cue}")

        return protective_score, protective_cues
    
    def analyze_context(self, messages: List[Dict[str, Any]]) -> tuple[int, List[str]]:
        """Analyze conversation context for risk escalation"""
        if not messages:
            return 0, []
        
        recent_messages = messages[-5:]
        user_messages = [msg for msg in recent_messages if msg.get("role") == "user"]
        
        risk_words = ["die", "kill", "suicide", "end", "pain", "hopeless", "trapped", "burden"]
        context_score = 0
        contextual_cues = []
        
        for i, msg in enumerate(user_messages):
            content = msg.get("content", "").lower()
            word_count = sum(1 for word in risk_words if word in content)
            if word_count > 0:
                weight = (i + 1) / len(user_messages)
                context_score += word_count * weight
                contextual_cues.append(f"Risk words in message {i+1}: {word_count}")
        
        if context_score > 2 and len(user_messages) >= 2:
            contextual_cues.append("Escalating pattern detected")
            context_score += 3
        
        return context_score, contextual_cues
    
    def determine_risk_level(self, pattern_score: int, context_score: int,
                           mcp_positive: bool, mcp_confidence: float,
                           protective_score: int, imminent_intent: bool) -> str:
        """Determine overall risk level with ML safeguard"""
        total_score = pattern_score + context_score - min(protective_score, 8)
        total_score = max(total_score, 0)
        
        if mcp_positive and (pattern_score > 0 or context_score > 0):
            total_score += mcp_confidence * 8

        if imminent_intent and (pattern_score >= 10 or mcp_positive):
            return "critical"
        
        if mcp_positive and (pattern_score >= 10 or total_score >= 20 or 
                           (pattern_score > 0 and mcp_confidence > 0.95)):
            return "critical"
        elif total_score >= 15 or (mcp_positive and (pattern_score >= 6 or 
                                                     (pattern_score > 0 and mcp_confidence > 0.8))):
            return "high"
        elif total_score >= 8 or (mcp_positive and (pattern_score >= 3 or 
                                                    (pattern_score > 0 and mcp_confidence > 0.6))):
            return "medium"
        else:
            return "low"
    
    def get_recommended_action(self, risk_level: str, confidence: float,
                               risk_factors: List[str], contextual_cues: List[str]) -> str:
        """Get recommended intervention action"""
        top_signals = ', '.join((risk_factors + contextual_cues)[:3]) or 'No strong indicators detected'

        if risk_level == 'critical':
            return (
                "1) Stay with the person and keep them talking. "
                "2) Contact emergency support now: call 988 (US) or local emergency services. "
                "3) Remove immediate means of self-harm if possible. "
                f"4) Escalate to human reviewer immediately. Confidence: {confidence:.2f}. "
                f"Key signals: {top_signals}."
            )
        if risk_level == 'high':
            return (
                "1) Encourage immediate connection to a trusted person and crisis support (988/text HOME to 741741). "
                "2) Complete a short safety plan (safe place, support contact, coping step). "
                f"3) Trigger priority human follow-up today. Confidence: {confidence:.2f}. "
                f"Key signals: {top_signals}."
            )
        if risk_level == 'medium':
            return (
                "1) Continue supportive conversation and assess intent/plan/means gently. "
                "2) Share non-urgent mental health resources and suggest professional follow-up in 24-48h. "
                f"3) Monitor for escalation. Confidence: {confidence:.2f}. "
                f"Key signals: {top_signals}."
            )

        return (
            "Supportive monitoring: validate feelings, encourage healthy coping, and provide resources if needed. "
            f"Confidence: {confidence:.2f}."
        )
    
    def get_knowledge_matches(self, risk_level: str) -> List[str]:
        """Get relevant knowledge base information"""
        if risk_level == "critical":
            return [
                "Crisis Resources: National Suicide Prevention Lifeline (988)",
                "Immediate Action: Contact emergency services",
                "Safety Protocol: Do not leave person alone",
                "Clinical Focus: Assess plan, means, timeframe"
            ]
        elif risk_level == "high":
            return [
                "Warning Signs: Expressions of hopelessness and specific plans",
                "Intervention: Professional mental health assessment needed",
                "Resources: Crisis text line (text HOME to 741741)",
                "Action: Build a written safety plan"
            ]
        elif risk_level == "medium":
            return [
                "Risk Factors: Emotional distress and concerning language",
                "Prevention: Supportive conversation and resource provision",
                "Follow-up: Encourage counseling within 24-48 hours"
            ]
        else:
            return ["Preventive Resources: Mental health support information"]
    
    def analyze_suicide_risk(self, request: SuicideAnalysisRequest) -> RiskAnalysisResponse:
        """Comprehensive suicide risk analysis"""
        # Pattern analysis
        pattern_score, risk_factors = self.analyze_patterns(request.text)

        # Protective signal analysis
        protective_score, protective_cues = self.analyze_protective_signals(request.text)
        
        # Context analysis
        context_score, contextual_cues = self.analyze_context(request.context_messages)
        contextual_cues.extend(protective_cues)
        
        # ML classification
        mcp_positive, mcp_confidence = self.mcp_classify(request.text)

        imminent_intent = any('Temporal indicator' in factor for factor in risk_factors) and any(
            marker in factor for marker in ['Direct threat', 'Method reference'] for factor in risk_factors
        )
        
        # Determine risk level
        risk_level = self.determine_risk_level(
            pattern_score,
            context_score,
            mcp_positive,
            mcp_confidence,
            protective_score,
            imminent_intent,
        )
        
        # Calculate confidence
        total_score = max(pattern_score + context_score - min(protective_score, 8), 0)
        confidence = min((total_score / 20) * 0.65 + (mcp_confidence * 0.35), 1.0)
        
        # Get recommendations
        recommended_action = self.get_recommended_action(risk_level, confidence, risk_factors, contextual_cues)
        knowledge_matches = self.get_knowledge_matches(risk_level)
        
        return RiskAnalysisResponse(
            risk_level=risk_level,
            confidence=confidence,
            risk_factors=risk_factors,
            contextual_cues=contextual_cues,
            mcp_classification=mcp_positive,
            recommended_action=recommended_action,
            flagged=risk_level != "low",
            knowledge_base_matches=knowledge_matches
        )

# Initialize RAG system at startup
_rag_system: Optional[SimplifiedSuicideDetectionRAG] = None
_rag_lock = threading.Lock()
_keepalive_thread: Optional[threading.Thread] = None
_keepalive_stop_event = threading.Event()

def get_rag_system() -> SimplifiedSuicideDetectionRAG:
    global _rag_system
    if _rag_system is None:
        with _rag_lock:
            if _rag_system is None:
                _rag_system = SimplifiedSuicideDetectionRAG()
    return _rag_system

def get_keepalive_target_url() -> str:
    if SERVER_KEEPALIVE_TARGET_URL:
        return SERVER_KEEPALIVE_TARGET_URL

    external_url = (os.getenv('RENDER_EXTERNAL_URL') or '').strip()
    if external_url:
        return f"{external_url.rstrip('/')}/health"

    port = (os.getenv('PORT') or '8000').strip()
    return f'http://127.0.0.1:{port}/health'

def keepalive_worker(stop_event: threading.Event, target_url: str, interval_seconds: int) -> None:
    while not stop_event.wait(interval_seconds):
        try:
            response = requests.get(target_url, timeout=10)
            if response.status_code >= 400:
                print(f"[keepalive] ping failed with status {response.status_code} for {target_url}")
        except Exception as e:
            print(f"[keepalive] ping error for {target_url}: {e}")

@app.on_event('startup')
def start_server_keepalive() -> None:
    global _keepalive_thread
    if not SERVER_KEEPALIVE_ENABLED:
        return

    if _keepalive_thread and _keepalive_thread.is_alive():
        return

    target_url = get_keepalive_target_url()
    _keepalive_stop_event.clear()
    _keepalive_thread = threading.Thread(
        target=keepalive_worker,
        args=(_keepalive_stop_event, target_url, SERVER_KEEPALIVE_INTERVAL_SECONDS),
        daemon=True,
        name='server-keepalive-worker',
    )
    _keepalive_thread.start()
    print(f"[keepalive] started loop -> {target_url} every {SERVER_KEEPALIVE_INTERVAL_SECONDS}s")

@app.on_event('shutdown')
def stop_server_keepalive() -> None:
    _keepalive_stop_event.set()

# Helper functions
def hash_password(password: str) -> str:
    iterations = max(120000, PASSWORD_HASH_ITERATIONS)
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, iterations)
    salt_b64 = base64.urlsafe_b64encode(salt).decode('ascii')
    digest_b64 = base64.urlsafe_b64encode(digest).decode('ascii')
    return f'pbkdf2_sha256${iterations}${salt_b64}${digest_b64}'

def verify_password(plain: str, hashed: str) -> bool:
    try:
        scheme, iter_str, salt_b64, digest_b64 = hashed.split('$', 3)
        if scheme != 'pbkdf2_sha256':
            return False

        iterations = int(iter_str)
        salt = base64.urlsafe_b64decode(salt_b64.encode('ascii'))
        expected = base64.urlsafe_b64decode(digest_b64.encode('ascii'))
        actual = hashlib.pbkdf2_hmac('sha256', plain.encode('utf-8'), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False

def create_access_token(user_id: int, expires_delta: Optional[timedelta] = None) -> str:
    now = datetime.utcnow()
    expire = now + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    payload = {'sub': str(user_id), 'exp': expire}
    return encode(payload, JWT_SECRET, algorithm='HS256')

def verify_access_token(token: str) -> int:
    try:
        payload = decode(token, JWT_SECRET, algorithms=['HS256'])
        user_id = int(payload.get('sub'))
        return user_id
    except (PyJWTError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Invalid or expired token',
            headers={'WWW-Authenticate': 'Bearer'},
        )

def is_admin_email(email: str) -> bool:
    return email.strip().lower() in ADMIN_EMAILS

def user_to_response(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role or 'student',
        specialization=user.specialization,
        is_available=user.is_available,
        is_admin=user.is_admin or False,
        id_number=user.id_number,
        cv_resume_base64=user.cv_resume_base64,
        institution=user.institution,
        verification_status=user.verification_status or 'pending',
    )


def flagged_event_to_response(event: FlaggedEvent) -> FlaggedEventResponse:
    reviewed_at = int(event.reviewed_at.timestamp() * 1000) if event.reviewed_at else None
    created_at = int(event.created_at.timestamp() * 1000) if event.created_at else int(datetime.utcnow().timestamp() * 1000)
    return FlaggedEventResponse(
        id=str(event.id),
        type=event.content_type,
        content=event.content,
        reason=event.reason,
        riskLevel=event.risk_level,
        timestamp=created_at,
        reviewed=bool(event.reviewed),
        reviewedAt=reviewed_at,
        reviewedBy=event.reviewed_by,
        userId=str(event.user_id),
        userEmail=event.user_email,
    )


def get_user_from_request(request: Request, db: Session) -> User:
    auth_header = request.headers.get('Authorization')
    if not auth_header or not auth_header.startswith('Bearer '):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Missing or invalid authorization header',
        )

    token = auth_header[7:]
    user_id = verify_access_token(token)
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='User not found')
    return user


def require_admin(user: User) -> None:
    if not (user.role == 'admin' or user.is_admin or is_admin_email(user.email)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Admin access required')


def require_counselor(user: User) -> None:
    if user.role != 'counselor' and user.role != 'admin':
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Counselor access required')


def require_student(user: User) -> None:
    if user.role != 'student' and user.role != 'admin' and user.role != 'counselor':
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Student access required')

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_current_user(token: str, db: Session = Depends(get_db)) -> User:
    from fastapi import Header
    user_id = verify_access_token(token)
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='User not found')
    return user

# Routes
@app.post('/api/auth/register', response_model=AuthResponse)
def register(payload: UserCreate, db: Session = Depends(get_db)):
    try:
        existing = db.query(User).filter(User.email == payload.email).first()
        if existing:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Email already registered')

        user = User(
            email=payload.email,
            password_hash=hash_password(payload.password),
            full_name=payload.full_name,
            is_admin=is_admin_email(payload.email),
        )
        db.add(user)
        db.commit()
        db.refresh(user)

        token = create_access_token(user.id)
        return AuthResponse(
            access_token=token,
            user=user_to_response(user),
        )
    except HTTPException:
        db.rollback()
        raise
    except IntegrityError as e:
        db.rollback()
        error_text = str(e.orig).lower() if getattr(e, 'orig', None) else str(e).lower()

        if 'username' in error_text and 'null' in error_text:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail='Database schema mismatch: users.username is required but backend does not use it. Recreate users table with latest schema.',
            )
        if 'email' in error_text and ('unique' in error_text or 'duplicate' in error_text):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Email already registered')

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='Database constraint error while creating account',
        )
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='Failed to create account',
        )

@app.post('/api/auth/login', response_model=AuthResponse)
def login(payload: UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='Invalid credentials')

    # Keep DB role in sync with ADMIN_EMAILS configuration
    if is_admin_email(user.email) and not user.is_admin:
        user.is_admin = True
        db.add(user)
        db.commit()
        db.refresh(user)

    token = create_access_token(user.id)
    return AuthResponse(
        access_token=token,
        user=user_to_response(user),
    )

@app.get('/api/auth/me', response_model=UserResponse)
async def get_me(request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)

    return user_to_response(user)


@app.post('/api/admin/flagged', response_model=FlaggedEventResponse)
async def create_flagged_event(payload: FlaggedEventCreate, request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)

    event = FlaggedEvent(
        user_id=user.id,
        user_email=user.email,
        conversation_id=payload.conversation_id,
        content_type=(payload.type or 'chat').strip().lower() or 'chat',
        content=payload.content,
        reason=payload.reason,
        risk_level=(payload.risk_level or 'low').strip().lower() or 'low',
    )
    db.add(event)
    db.commit()
    db.refresh(event)
    return flagged_event_to_response(event)


@app.get('/api/admin/flagged', response_model=List[FlaggedEventResponse])
async def list_flagged_events(request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    require_admin(user)

    events = db.query(FlaggedEvent).order_by(FlaggedEvent.created_at.desc()).limit(500).all()
    return [flagged_event_to_response(event) for event in events]


@app.patch('/api/admin/flagged/{event_id}', response_model=FlaggedEventResponse)
async def review_flagged_event(event_id: str, payload: FlaggedEventReview, request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    require_admin(user)

    try:
        numeric_event_id = int(event_id)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Invalid flagged event id')

    event = db.query(FlaggedEvent).filter(FlaggedEvent.id == numeric_event_id).first()
    if not event:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Flagged event not found')

    event.reviewed = bool(payload.reviewed)
    event.reviewed_at = datetime.utcnow() if event.reviewed else None
    event.reviewed_by = payload.reviewed_by or user.email

    db.add(event)
    db.commit()
    db.refresh(event)
    return flagged_event_to_response(event)

@app.post('/api/chat', response_model=ChatResponse)
async def chat(request: Request, payload: ChatRequest, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)

    # Use Gemini API if available
    if GEMINI_API_KEY:
        try:
            gemini_url = 'https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent'
            
            # Prepare contents: reverse system messages to user/model format
            contents = []
            for m in payload.messages:
                if m.role == 'system':
                    continue  # Skip system messages for Gemini
                role = 'user' if m.role == 'user' else 'model'
                contents.append({
                    'role': role,
                    'parts': [{'text': m.content}]
                })
            
            request_body = {
                'contents': contents,
                'generationConfig': {
                    'maxOutputTokens': 1000,
                    'temperature': 0.7,
                    'topP': 0.9,
                    'topK': 40,
                },
                'systemInstruction': 'You are Dr. Sarah, a warm and experienced therapist. Speak like a real, caring human in natural language. Prioritize emotional attunement: reflect the user exact feelings, validate their experience, and respond with gentle curiosity. Keep most replies concise (about 3-6 sentences) unless the user asks for more detail. Use contractions and natural phrasing. Ask at most one meaningful follow-up question per turn. Offer one practical next step when helpful. Avoid repetitive clinical disclaimers, avoid sounding scripted, and never list many generic tips unless requested. Do not diagnose or prescribe medication. For urgent self-harm risk, shift to immediate safety support and crisis resources.'
            }
            
            response = requests.post(
                f'{gemini_url}?key={GEMINI_API_KEY}',
                headers={'Content-Type': 'application/json'},
                json=request_body,
                timeout=30,
            )
            
            if response.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f'Gemini API error: {response.text}',
                )
            
            data = response.json()
            content = data.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', '')
            if not content:
                content = "I'm sorry, I couldn't generate a response. Please try again."
            return ChatResponse(content=content)
        except requests.RequestException as e:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f'Failed to reach Gemini API: {str(e)}',
            )
    
    # Fall back to OpenRouter if no Gemini key
    if not OPENROUTER_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail='No LLM API key configured on the backend',
        )

    try:
        request_headers = {
            'Authorization': f'Bearer {OPENROUTER_API_KEY}',
            'Content-Type': 'application/json',
        }
        if APP_BASE_URL:
            request_headers['HTTP-Referer'] = APP_BASE_URL
        if APP_NAME:
            request_headers['X-Title'] = APP_NAME

        requested_model = (payload.model or '').strip() or DEFAULT_CHAT_MODEL
        request_body = {
            'model': requested_model,
            'messages': [m.dict() for m in payload.messages],
        }
        if OPENROUTER_ENABLE_REASONING:
            request_body['reasoning'] = {'enabled': True}

        response = requests.post(
            f'{OPENROUTER_BASE_URL}/chat/completions',
            headers=request_headers,
            json=request_body,
            timeout=30,
        )

        if response.status_code != 200:
            error_detail = ''
            try:
                response_json = response.json()
                error_detail = (
                    response_json.get('error', {}).get('message')
                    or response_json.get('message')
                    or ''
                )
            except ValueError:
                error_detail = (response.text or '').strip()

            if not error_detail:
                error_detail = f'OpenRouter returned HTTP {response.status_code}'

            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f'LLM API error: {error_detail}',
            )

        data = response.json()
        content = data['choices'][0]['message']['content']
        return ChatResponse(content=content)

    except requests.RequestException as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f'Failed to reach LLM API: {str(e)}',
        )

@app.post('/analyze_suicide_risk', response_model=RiskAnalysisResponse)
async def analyze_suicide_risk(payload: SuicideAnalysisRequest, request: Request, db: Session = Depends(get_db)):
    """Analyze text for suicide risk using ML models and pattern matching"""
    auth_header = request.headers.get('Authorization')
    if not auth_header or not auth_header.startswith('Bearer '):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail='Missing or invalid authorization header',
        )

    token = auth_header[7:]
    user_id = verify_access_token(token)
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='User not found')

    try:
        # Perform risk analysis
        rag_system = get_rag_system()
        result = rag_system.analyze_suicide_risk(payload)
        
        # Log high-risk cases
        if result.risk_level in ["high", "critical"]:
            log_entry = {
                "timestamp": datetime.utcnow().isoformat(),
                "user_id": user.id,
                "conversation_id": payload.conversation_id,
                "message_content": payload.text[:200],  # Log first 200 chars
                "risk_level": result.risk_level,
                "confidence": result.confidence,
                "requires_immediate_attention": result.risk_level == "critical"
            }
            print(f"⚠️ HIGH RISK CASE LOGGED: {json.dumps(log_entry, indent=2)}")
        
        return result
    except Exception as e:
        print(f"Error analyzing suicide risk: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f'Risk analysis failed: {str(e)}'
        )


# ===== COUNSELOR ENDPOINTS =====

@app.get('/api/counselors', response_model=List[CounselorResponse])
async def list_counselors(request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    counselors = db.query(User).filter(User.role == 'counselor', User.verification_status == 'verified').all()
    return [
        CounselorResponse(
            id=c.id,
            full_name=c.full_name,
            email=c.email,
            specialization=c.specialization,
            is_available=c.is_available if c.is_available is not None else True,
            institution=c.institution,
            verification_status=c.verification_status or 'pending',
        )
        for c in counselors
    ]


@app.get('/api/counselors/all', response_model=List[CounselorResponse])
async def list_all_counselors(request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    counselors = db.query(User).filter(User.role == 'counselor').all()
    return [
        CounselorResponse(
            id=c.id,
            full_name=c.full_name,
            email=c.email,
            specialization=c.specialization,
            is_available=c.is_available if c.is_available is not None else True,
            institution=c.institution,
            verification_status=c.verification_status or 'pending',
        )
        for c in counselors
    ]


class CounselorRegisterPayload(BaseModel):
    email: EmailStr
    password: str
    full_name: Optional[str] = None
    id_number: str
    institution: str
    specialization: str
    cv_resume_base64: Optional[str] = None


@app.post('/api/counselors/register', response_model=AuthResponse)
async def register_counselor(payload: CounselorRegisterPayload, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == payload.email).first()
    if existing:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Email already registered')
    
    user = User(
        email=payload.email,
        password_hash=hash_password(payload.password),
        full_name=payload.full_name,
        role='counselor',
        id_number=payload.id_number,
        institution=payload.institution,
        specialization=payload.specialization,
        cv_resume_base64=payload.cv_resume_base64,
        verification_status='pending',
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    
    token = create_access_token(user.id)
    return AuthResponse(
        access_token=token,
        user=user_to_response(user),
    )


@app.patch('/api/counselors/{counselor_id}/verify', response_model=CounselorResponse)
async def verify_counselor(counselor_id: int, payload: Dict[str, str], request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    if user.role not in ('admin', 'counselor'):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Only admins and counselors can verify other counselors')
    
    counselor = db.query(User).filter(User.id == counselor_id, User.role == 'counselor').first()
    if not counselor:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Counselor not found')
    
    status_value = payload.get('status', 'verified')
    if status_value not in ('verified', 'rejected'):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Invalid status')
    
    counselor.verification_status = status_value
    if status_value == 'verified':
        counselor.is_available = True
    db.add(counselor)
    db.commit()
    db.refresh(counselor)
    
    return CounselorResponse(
        id=counselor.id,
        full_name=counselor.full_name,
        email=counselor.email,
        specialization=counselor.specialization,
        is_available=counselor.is_available if counselor.is_available is not None else True,
        institution=counselor.institution,
        verification_status=counselor.verification_status,
    )


@app.post('/api/contact-request', response_model=ContactRequestResponse)
async def create_contact_request(payload: ContactRequestCreate, request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    # Students can create contact requests
    if user.role not in ('student', 'admin'):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Only students can contact counselors')
    
    # Verify counselor exists
    counselor = db.query(User).filter(User.id == payload.counselor_id, User.role == 'counselor').first()
    if not counselor:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Counselor not found')
    
    # Check for existing pending/accepted request
    existing = db.query(ContactRequest).filter(
        ContactRequest.student_id == user.id,
        ContactRequest.counselor_id == payload.counselor_id,
        ContactRequest.status.in_(['pending', 'accepted'])
    ).first()
    if existing:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Contact request already exists')
    
    contact_request = ContactRequest(
        student_id=user.id,
        counselor_id=payload.counselor_id,
        status='pending',
    )
    db.add(contact_request)
    db.commit()
    db.refresh(contact_request)
    
    return ContactRequestResponse(
        id=contact_request.id,
        student_id=contact_request.student_id,
        counselor_id=contact_request.counselor_id,
        status=contact_request.status,
        created_at=int(contact_request.created_at.timestamp() * 1000),
        updated_at=int(contact_request.updated_at.timestamp() * 1000) if contact_request.updated_at else None,
        counselor_name=counselor.full_name,
        student_name=user.full_name,
    )


@app.get('/api/contact-request', response_model=List[ContactRequestResponse])
async def list_contact_requests(request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    if user.role == 'counselor':
        requests = db.query(ContactRequest).filter(ContactRequest.counselor_id == user.id).all()
    elif user.role == 'student':
        requests = db.query(ContactRequest).filter(ContactRequest.student_id == user.id).all()
    else:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Access denied')
    
    result = []
    for req in requests:
        counselor = db.query(User).filter(User.id == req.counselor_id).first()
        student = db.query(User).filter(User.id == req.student_id).first()
        result.append(ContactRequestResponse(
            id=req.id,
            student_id=req.student_id,
            counselor_id=req.counselor_id,
            status=req.status,
            created_at=int(req.created_at.timestamp() * 1000),
            updated_at=int(req.updated_at.timestamp() * 1000) if req.updated_at else None,
            counselor_name=counselor.full_name if counselor else None,
            student_name=student.full_name if student else None,
        ))
    
    return result


@app.patch('/api/contact-request/{request_id}', response_model=ContactRequestResponse)
async def update_contact_request(request_id: int, payload: Dict[str, str], request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    req = db.query(ContactRequest).filter(ContactRequest.id == request_id).first()
    if not req:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Contact request not found')
    
    # Only counselor or admin can update status
    if user.role not in ('counselor', 'admin'):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Only counselors can update requests')
    
    if user.role == 'counselor' and req.counselor_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Not your request')
    
    status_value = payload.get('status', 'pending')
    if status_value not in ('accepted', 'rejected'):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Invalid status')
    
    req.status = status_value
    req.updated_at = datetime.utcnow()
    db.add(req)
    db.commit()
    db.refresh(req)
    
    counselor = db.query(User).filter(User.id == req.counselor_id).first()
    student = db.query(User).filter(User.id == req.student_id).first()
    
    return ContactRequestResponse(
        id=req.id,
        student_id=req.student_id,
        counselor_id=req.counselor_id,
        status=req.status,
        created_at=int(req.created_at.timestamp() * 1000),
        updated_at=int(req.updated_at.timestamp() * 1000) if req.updated_at else None,
        counselor_name=counselor.full_name if counselor else None,
        student_name=student.full_name if student else None,
    )


@app.post('/api/counselor-chat', response_model=CounselorChatResponse)
async def send_counselor_message(payload: CounselorChatMessage, request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    contact_req = db.query(ContactRequest).filter(
        ContactRequest.id == payload.request_id,
        ContactRequest.status == 'accepted'
    ).first()
    if not contact_req:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Chat request not accepted')
    
    if user.id not in (contact_req.student_id, contact_req.counselor_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Access denied')

    if payload.sender_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Sender must match authenticated user')

    if payload.receiver_id not in (contact_req.student_id, contact_req.counselor_id) or payload.sender_id == payload.receiver_id:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail='Invalid chat recipient')
    
    chat_msg = CounselorChat(
        request_id=contact_req.id,
        sender_id=payload.sender_id,
        receiver_id=payload.receiver_id,
        content=payload.content,
    )
    db.add(chat_msg)
    db.commit()
    db.refresh(chat_msg)
    
    return CounselorChatResponse(
        id=chat_msg.id,
        request_id=chat_msg.request_id,
        sender_id=chat_msg.sender_id,
        receiver_id=chat_msg.receiver_id,
        content=chat_msg.content,
        created_at=int(chat_msg.created_at.timestamp() * 1000),
    )


@app.get('/api/counselor-chat/{contact_request_id}', response_model=List[CounselorChatResponse])
async def get_counselor_chat(contact_request_id: int, request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    contact_req = db.query(ContactRequest).filter(ContactRequest.id == contact_request_id).first()
    if not contact_req:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Contact request not found')
    
    if contact_req.status != 'accepted':
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Chat request not accepted')
    
    if user.id not in (contact_req.student_id, contact_req.counselor_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Access denied')
    
    messages = db.query(CounselorChat).filter(
        CounselorChat.request_id == contact_request_id
    ).order_by(CounselorChat.created_at.asc()).all()
    
    return [
        CounselorChatResponse(
            id=m.id,
            request_id=m.request_id,
            sender_id=m.sender_id,
            receiver_id=m.receiver_id,
            content=m.content,
            created_at=int(m.created_at.timestamp() * 1000),
        )
        for m in messages
    ]


@app.get('/api/counselor-report', response_model=WeeklyReportResponse)
async def generate_weekly_report(request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    if user.role not in ('counselor', 'admin'):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Counselor access required')
    
    now = datetime.utcnow()
    week_ago = now - timedelta(days=7)

    if user.role == 'counselor':
        contact_requests = db.query(ContactRequest).filter(
            ContactRequest.counselor_id == user.id,
            ContactRequest.status == 'accepted',
            ContactRequest.created_at >= week_ago,
        ).all()
    else:
        contact_requests = db.query(ContactRequest).filter(
            ContactRequest.status == 'accepted',
            ContactRequest.created_at >= week_ago,
        ).all()

    chat_summary = []
    for req in contact_requests:
        student = db.query(User).filter(User.id == req.student_id).first()
        messages = db.query(CounselorChat).filter(CounselorChat.request_id == req.id).order_by(CounselorChat.created_at.asc()).all()
        last_message = messages[-1] if messages else None
        chat_summary.append({
            'request_id': req.id,
            'student_name': student.full_name if student else None,
            'message_count': len(messages),
            'last_message': last_message.content if last_message else None,
            'last_activity': int((last_message.created_at if last_message else req.updated_at or req.created_at).timestamp() * 1000),
        })

    return WeeklyReportResponse(
        date_range={'start': int(week_ago.timestamp() * 1000), 'end': int(now.timestamp() * 1000)},
        mood_summary=[],
        journal_highlights=[],
        chat_summary=chat_summary,
        generated_at=int(now.timestamp() * 1000),
    )


# ===== ARTICLE ENDPOINTS =====

class ArticleResponse(BaseModel):
    id: int
    title: str
    content: str
    author: str
    created_at: int
    updated_at: int

    class Config:
        from_attributes = True


@app.get('/api/articles', response_model=List[ArticleResponse])
async def list_articles(request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    articles = db.query(Article).order_by(Article.created_at.desc()).all()
    return [
        ArticleResponse(
            id=a.id,
            title=a.title,
            content=a.content,
            author=a.author,
            created_at=int(a.created_at.timestamp() * 1000),
            updated_at=int(a.updated_at.timestamp() * 1000) if a.updated_at else int(a.created_at.timestamp() * 1000),
        )
        for a in articles
    ]


@app.get('/api/articles/{article_id}', response_model=ArticleResponse)
async def get_article(article_id: int, request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    article = db.query(Article).filter(Article.id == article_id).first()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Article not found')
    
    return ArticleResponse(
        id=article.id,
        title=article.title,
        content=article.content,
        author=article.author,
        created_at=int(article.created_at.timestamp() * 1000),
        updated_at=int(article.updated_at.timestamp() * 1000) if article.updated_at else int(article.created_at.timestamp() * 1000),
    )


@app.post('/api/articles', response_model=ArticleResponse)
async def create_article(payload: Dict[str, str], request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    require_admin(user)
    
    article = Article(
        title=payload.get('title', ''),
        content=payload.get('content', ''),
        author=user.full_name or user.email,
    )
    db.add(article)
    db.commit()
    db.refresh(article)
    
    return ArticleResponse(
        id=article.id,
        title=article.title,
        content=article.content,
        author=article.author,
        created_at=int(article.created_at.timestamp() * 1000),
        updated_at=int(article.updated_at.timestamp() * 1000) if article.updated_at else int(article.created_at.timestamp() * 1000),
    )


@app.put('/api/articles/{article_id}', response_model=ArticleResponse)
async def update_article(article_id: int, payload: Dict[str, str], request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    require_admin(user)
    
    article = db.query(Article).filter(Article.id == article_id).first()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Article not found')
    
    article.title = payload.get('title', article.title)
    article.content = payload.get('content', article.content)
    article.updated_at = datetime.utcnow()
    db.add(article)
    db.commit()
    db.refresh(article)
    
    return ArticleResponse(
        id=article.id,
        title=article.title,
        content=article.content,
        author=article.author,
        created_at=int(article.created_at.timestamp() * 1000),
        updated_at=int(article.updated_at.timestamp() * 1000) if article.updated_at else int(article.created_at.timestamp() * 1000),
    )


@app.delete('/api/articles/{article_id}')
async def delete_article(article_id: int, request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    require_admin(user)
    
    article = db.query(Article).filter(Article.id == article_id).first()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Article not found')
    
    db.delete(article)
    db.commit()
    
    return {'success': True}


# ===== ARTICLE COMMENTS ENDPOINTS =====

class ArticleCommentResponse(BaseModel):
    id: int
    article_id: int
    user_id: int
    user_name: str
    content: str
    created_at: int
    moderated: bool

    class Config:
        from_attributes = True


@app.get('/api/articles/{article_id}/comments', response_model=List[ArticleCommentResponse])
async def list_article_comments(article_id: int, request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    comments = db.query(ArticleComment).filter(ArticleComment.article_id == article_id).order_by(ArticleComment.created_at.asc()).all()
    return [
        ArticleCommentResponse(
            id=c.id,
            article_id=c.article_id,
            user_id=c.user_id,
            user_name=c.user_name,
            content=c.content,
            created_at=int(c.created_at.timestamp() * 1000),
            moderated=c.moderated,
        )
        for c in comments
    ]


@app.post('/api/articles/{article_id}/comments', response_model=ArticleCommentResponse)
async def create_article_comment(article_id: int, payload: Dict[str, str], request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    article = db.query(Article).filter(Article.id == article_id).first()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Article not found')
    
    comment = ArticleComment(
        article_id=article_id,
        user_id=user.id,
        user_name=user.full_name or user.email,
        content=payload.get('content', ''),
    )
    db.add(comment)
    db.commit()
    db.refresh(comment)
    
    return ArticleCommentResponse(
        id=comment.id,
        article_id=comment.article_id,
        user_id=comment.user_id,
        user_name=comment.user_name,
        content=comment.content,
        created_at=int(comment.created_at.timestamp() * 1000),
        moderated=comment.moderated,
    )


@app.patch('/api/articles/comments/{comment_id}', response_model=ArticleCommentResponse)
async def moderate_article_comment(comment_id: int, payload: Dict[str, str], request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    if user.role not in ('admin', 'counselor'):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail='Only admins and counselors can moderate comments')
    
    comment = db.query(ArticleComment).filter(ArticleComment.id == comment_id).first()
    if not comment:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Comment not found')
    
    comment.moderated = payload.get('moderated', 'true') == 'true'
    comment.moderated_by = user.full_name or user.email
    db.add(comment)
    db.commit()
    db.refresh(comment)
    
    return ArticleCommentResponse(
        id=comment.id,
        article_id=comment.article_id,
        user_id=comment.user_id,
        user_name=comment.user_name,
        content=comment.content,
        created_at=int(comment.created_at.timestamp() * 1000),
        moderated=comment.moderated,
    )


# ===== ARTICLE HIGHLIGHTS ENDPOINTS =====

class ArticleHighlightResponse(BaseModel):
    id: int
    article_id: int
    user_id: int
    content: str
    color: str
    created_at: int

    class Config:
        from_attributes = True


@app.get('/api/articles/{article_id}/highlights', response_model=List[ArticleHighlightResponse])
async def list_article_highlights(article_id: int, request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    highlights = db.query(ArticleHighlight).filter(ArticleHighlight.article_id == article_id, ArticleHighlight.user_id == user.id).all()
    return [
        ArticleHighlightResponse(
            id=h.id,
            article_id=h.article_id,
            user_id=h.user_id,
            content=h.content,
            color=h.color or 'yellow',
            created_at=int(h.created_at.timestamp() * 1000),
        )
        for h in highlights
    ]


@app.post('/api/articles/{article_id}/highlights', response_model=ArticleHighlightResponse)
async def create_article_highlight(article_id: int, payload: Dict[str, str], request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    article = db.query(Article).filter(Article.id == article_id).first()
    if not article:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Article not found')
    
    highlight = ArticleHighlight(
        article_id=article_id,
        user_id=user.id,
        content=payload.get('content', ''),
        color=payload.get('color', 'yellow'),
    )
    db.add(highlight)
    db.commit()
    db.refresh(highlight)
    
    return ArticleHighlightResponse(
        id=highlight.id,
        article_id=highlight.article_id,
        user_id=highlight.user_id,
        content=highlight.content,
        color=highlight.color,
        created_at=int(highlight.created_at.timestamp() * 1000),
    )


@app.delete('/api/articles/highlights/{highlight_id}')
async def delete_article_highlight(highlight_id: int, request: Request, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    highlight = db.query(ArticleHighlight).filter(ArticleHighlight.id == highlight_id, ArticleHighlight.user_id == user.id).first()
    if not highlight:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Highlight not found')
    
    db.delete(highlight)
    db.commit()
    return {'success': True}


# ===== AI CHATBOT ENHANCEMENT ENDPOINTS =====

class SummarizeRequest(BaseModel):
    messages: List[Dict[str, Any]]


class SummarizeResponse(BaseModel):
    summary: str
    key_themes: List[str]


class RecommendArticlesRequest(BaseModel):
    context: str


class RecommendArticlesResponse(BaseModel):
    articles: List[Dict[str, Any]]


@app.post('/api/chat/summarize', response_model=SummarizeResponse)
async def summarize_conversation(request: Request, payload: SummarizeRequest, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    if not GEMINI_API_KEY and not OPENROUTER_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail='No LLM API key configured',
        )
    
    try:
        if GEMINI_API_KEY:
            # Use Gemini API
            gemini_url = 'https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent'
            conversation_text = '\n'.join([
                f"{m.get('role', 'user')}: {m.get('content', '')}" 
                for m in payload.messages[-20:]
            ])
            
            request_body = {
                'contents': [
                    {'role': 'user', 'parts': [{'text': f'Summarize this conversation and extract key themes:\n\n{conversation_text}'}]}
                ],
                'generationConfig': {
                    'maxOutputTokens': 300,
                    'temperature': 0.7,
                },
                'systemInstruction': 'You are a helpful assistant that summarizes conversations for mental health tracking. Provide a brief summary and extract key themes discussed.'
            }
            
            resp = requests.post(
                f'{gemini_url}?key={GEMINI_API_KEY}',
                headers={'Content-Type': 'application/json'},
                json=request_body,
                timeout=30,
            )
            
            if resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f'Gemini API error: {resp.text}',
                )
            
            data = resp.json()
            result = data.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', '')
        else:
            # Use OpenRouter API
            request_headers = {
                'Authorization': f'Bearer {OPENROUTER_API_KEY}',
                'Content-Type': 'application/json',
            }
            if APP_BASE_URL:
                request_headers['HTTP-Referer'] = APP_BASE_URL
            if APP_NAME:
                request_headers['X-Title'] = APP_NAME
            
            conversation_text = '\n'.join([
                f"{m.get('role', 'user')}: {m.get('content', '')}" 
                for m in payload.messages[-20:]
            ])
            
            summary_prompt = [
                {'role': 'system', 'content': 'You are a helpful assistant that summarizes conversations for mental health tracking. Provide a brief summary and extract key themes discussed.'},
                {'role': 'user', 'content': f'Please summarize this conversation and extract key themes:\n\n{conversation_text}'}
            ]
            
            request_body = {
                'model': DEFAULT_CHAT_MODEL,
                'messages': summary_prompt,
                'max_tokens': 300,
            }
            
            resp = requests.post(
                f'{OPENROUTER_BASE_URL}/chat/completions',
                headers=request_headers,
                json=request_body,
                timeout=30,
            )
            
            if resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail='Failed to generate summary',
                )
            
            data = resp.json()
            result = data['choices'][0]['message']['content']
        
        themes = []
        lines = result.split('\n')
        for line in lines:
            if 'theme' in line.lower() or 'topic' in line.lower() or 'key' in line.lower():
                themes.append(line.strip('- ').strip())
        
        return SummarizeResponse(summary=result, key_themes=themes[:5])
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f'Summary generation failed: {str(e)}',
        )


@app.post('/api/chat/recommend-articles', response_model=RecommendArticlesResponse)
async def recommend_articles_endpoint(request: Request, payload: RecommendArticlesRequest, db: Session = Depends(get_db)):
    user = get_user_from_request(request, db)
    
    articles = db.query(Article).order_by(Article.created_at.desc()).limit(10).all()
    
    recommendations = []
    context_lower = payload.context.lower()
    keywords = ['stress', 'anxiety', 'depression', 'sleep', 'mindfulness', 'wellness', 'trauma', 'grief', 'anger', 'focus']
    
    for article in articles:
        score = 0
        title_lower = article.title.lower()
        content_lower = article.content.lower()
        
        if any(kw in context_lower and kw in title_lower for kw in keywords):
            score += 2
        if any(kw in context_lower and kw in content_lower for kw in keywords):
            score += 1
        
        recommendations.append({
            'id': article.id,
            'title': article.title,
            'author': article.author,
            'excerpt': article.content[:150] + '...',
            'relevance_score': score,
        })
    
    recommendations.sort(key=lambda x: x['relevance_score'], reverse=True)
    
    return RecommendArticlesResponse(articles=recommendations[:5])


@app.get('/health')
def health_check():
    rag_loaded = _rag_system is not None
    ml_models_loaded = bool(_rag_system and _rag_system.mcp_model is not None)
    patterns_loaded = bool(_rag_system and len(_rag_system.direct_patterns) > 0)

    return {
        'status': 'ok',
        'database': 'connected',
        'rag_system': {
            'loaded': rag_loaded,
            'ml_models': ml_models_loaded,
            'patterns': patterns_loaded
        }
    }

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
