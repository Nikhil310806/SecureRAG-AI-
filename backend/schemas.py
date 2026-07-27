from pydantic import BaseModel
from passlib.context import CryptContext

from database import SessionLocal

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

class QueryRequest(BaseModel):
    question: str
    history: list = []


permissions = {
    "engineering": ["engineering"],
    "finance":     ["finance"],
    "hr":          ["hr"],
    "marketing":   ["marketing"],
    "employee":    ["general"],
    "ceo":         ["engineering", "finance", "hr", "marketing", "general"],
}

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()