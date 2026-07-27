from fastapi import Header
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from langsmith import traceable
from security import create_token, decode_token
from models import User

from schemas import pwd_context, QueryRequest, permissions, get_db
from generation import detect_prompt_injection, generate_rag_answer

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/signup")
def signup(username: str, password: str, role: str, department: str, db=Depends(get_db)):
    existing = db.query(User).filter(User.username == username).first()
    if existing:
        return {"error": "User already exists"}

    hashed_password = pwd_context.hash(password)
    user = User(
        username=username,
        password=hashed_password,
        role=role,
        department=department,
    )
    db.add(user)
    db.commit()
    return {"message": "User created successfully"}


@app.post("/login")
def login(form_data: OAuth2PasswordRequestForm = Depends(), db=Depends(get_db)):
    user = db.query(User).filter(User.username == form_data.username).first()

    if not user:
        raise HTTPException(status_code=400, detail="Invalid user")

    if not pwd_context.verify(form_data.password, user.password):
        raise HTTPException(status_code=400, detail="Wrong password")
 
    token = create_token({
        "sub":        user.username,
        "role":       user.role,
        "department": user.department,
    })

    return {"access_token": token, "token_type": "bearer"}


@app.post("/chat")
@traceable(name="chat-request")
def chat(request: QueryRequest, authorization: str = Header(None)):

    if not authorization:
        raise HTTPException(status_code=401, detail="Missing token")

    token = authorization.split(" ")[1]

    user_data = decode_token(token)

    role = user_data["role"]

    department = user_data["department"]


    if department == "all":

        allowed_departments = [
            "engineering",
            "finance",
            "hr",
            "marketing",
            "general"
        ]

    else:

        allowed_departments = [department]


    company_topics = [
        "engineering",
        "finance",
        "hr",
        "marketing",
        "employee",
        "company",
        "project",
        "budget",
        "salary",
        "policy",
        "leave",
        "attendance",
        "payroll",
        "meeting",
        "deadline",
        "vacation",
        "training",
        "benefits",
        "revenue",
        "growth",
        "vendor",
        "gross margin",
        "margin",
        "financial",
        "market",
        "risk",
        "sales",
        "dso",
        "benchmark",
        "roi",
        "campaign",
        "profit",
        "cost",
        "expense",
        "investment",
    ]

    if not any(
        word in request.question.lower()
        for word in company_topics
    ):

        return {
            "answer": "Question is outside company scope."
        }

    prediction = detect_prompt_injection(request.question)

    if prediction == "Unsafe":

        return {
            "answer": "Unsafe request detected."
        }


    result = generate_rag_answer(
        question=request.question,
        history=request.history,
        allowed_departments=allowed_departments
    )


    sources = []

    for doc in result["docs"]:

        source_info = {
            "department": doc.metadata.get("department"),
            "source": doc.metadata.get("source"),
        }

        if source_info not in sources:

            sources.append(source_info)


    return {
        "answer": result["answer"],
        "sources": sources
    }