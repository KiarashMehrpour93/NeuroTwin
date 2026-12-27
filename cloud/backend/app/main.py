from datetime import datetime, timedelta, timezone
from hashlib import sha256
from secrets import token_urlsafe
from uuid import uuid4

from fastapi import FastAPI, Depends, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import Boolean, DateTime, ForeignKey, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from pwdlib import PasswordHash
import jwt
from jwt import InvalidTokenError
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from .settings import settings

engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
password_hash = PasswordHash.recommended()
bearer = HTTPBearer(auto_error=False)
limiter = Limiter(key_func=get_remote_address)

class Base(DeclarativeBase):
    pass

class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(80), default="")
    password_hash: Mapped[str] = mapped_column(String(255))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

class RefreshSession(Base):
    __tablename__ = "refresh_sessions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=12, max_length=128)
    display_name: str = Field(default="", max_length=80)

class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

class ProfileOut(BaseModel):
    id: str
    email: EmailStr
    display_name: str
    created_at: datetime

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def issue_access(user: User) -> str:
    now = datetime.now(timezone.utc)
    payload = {"sub": user.id, "iat": now, "exp": now + timedelta(minutes=settings.access_token_minutes)}
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")

def current_user(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db)) -> User:
    token = credentials.credentials if credentials else request.cookies.get("nt_access")
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required")
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
        user = db.get(User, payload.get("sub"))
    except (InvalidTokenError, TypeError):
        user = None
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="Invalid or expired session")
    return user

def profile(user: User) -> ProfileOut:
    return ProfileOut(id=user.id, email=user.email, display_name=user.display_name, created_at=user.created_at)

app = FastAPI(title="NeuroTwin Cloud API", version="0.1.0", description="Research and educational EEG platform; not a medical device.")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True, allow_methods=["GET","POST","PATCH","DELETE"], allow_headers=["Authorization","Content-Type","X-Request-ID"])

@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)

@app.get("/api/v1/health")
def health():
    return {"status": "ok", "service": "neurotwin-cloud-api"}

@app.post("/api/v1/auth/register", response_model=ProfileOut, status_code=201)
@limiter.limit("5/minute")
def register(payload: RegisterIn, request: Request, db: Session = Depends(get_db)):
    email = str(payload.email).strip().lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status_code=409, detail="An account with this email already exists")
    user = User(email=email, display_name=payload.display_name.strip(), password_hash=password_hash.hash(payload.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return profile(user)

@app.post("/api/v1/auth/login")
@limiter.limit("10/minute")
def login(payload: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == str(payload.email).lower()))
    if not user or not password_hash.verify(payload.password, user.password_hash) or not user.is_active:
        raise HTTPException(status_code=401, detail="Email or password is incorrect")
    raw_refresh = token_urlsafe(48)
    db.add(RefreshSession(user_id=user.id, token_hash=sha256(raw_refresh.encode()).hexdigest(), expires_at=datetime.now(timezone.utc)+timedelta(days=settings.refresh_token_days)))
    db.commit()
    response.set_cookie("nt_refresh", raw_refresh, httponly=True, secure=settings.cookie_secure, samesite="lax", max_age=settings.refresh_token_days*86400, path="/api/v1/auth")
    response.set_cookie("nt_access", issue_access(user), httponly=True, secure=settings.cookie_secure, samesite="lax", max_age=settings.access_token_minutes*60, path="/")
    return {"user": profile(user)}

@app.post("/api/v1/auth/refresh")
@limiter.limit("20/minute")
def refresh(request: Request, response: Response, db: Session = Depends(get_db)):
    raw = request.cookies.get("nt_refresh")
    if not raw:
        raise HTTPException(status_code=401, detail="Refresh session missing")
    digest = sha256(raw.encode()).hexdigest()
    session = db.scalar(select(RefreshSession).where(RefreshSession.token_hash == digest))
    now = datetime.now(timezone.utc)
    if not session or session.revoked_at or session.expires_at.replace(tzinfo=timezone.utc) <= now:
        raise HTTPException(status_code=401, detail="Refresh session expired or revoked")
    user = db.get(User, session.user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="Account unavailable")
    session.revoked_at = now
    new_raw = token_urlsafe(48)
    db.add(RefreshSession(user_id=user.id, token_hash=sha256(new_raw.encode()).hexdigest(), expires_at=now+timedelta(days=settings.refresh_token_days)))
    db.commit()
    response.set_cookie("nt_refresh", new_raw, httponly=True, secure=settings.cookie_secure, samesite="lax", max_age=settings.refresh_token_days*86400, path="/api/v1/auth")
    response.set_cookie("nt_access", issue_access(user), httponly=True, secure=settings.cookie_secure, samesite="lax", max_age=settings.access_token_minutes*60, path="/")
    return {"user": profile(user)}

@app.post("/api/v1/auth/logout", status_code=204)
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    raw = request.cookies.get("nt_refresh")
    if raw:
        session = db.scalar(select(RefreshSession).where(RefreshSession.token_hash == sha256(raw.encode()).hexdigest()))
        if session and not session.revoked_at:
            session.revoked_at = datetime.now(timezone.utc)
            db.commit()
    response.delete_cookie("nt_refresh", path="/api/v1/auth")
    response.delete_cookie("nt_access", path="/")
    return Response(status_code=204)

@app.get("/api/v1/users/me", response_model=ProfileOut)
def me(user: User = Depends(current_user)):
    return profile(user)

class ProfileUpdate(BaseModel):
    display_name: str = Field(min_length=1, max_length=80)

@app.patch("/api/v1/users/me", response_model=ProfileOut)
def update_me(payload: ProfileUpdate, user: User = Depends(current_user), db: Session = Depends(get_db)):
    user.display_name = payload.display_name.strip()
    db.commit()
    db.refresh(user)
    return profile(user)

@app.get("/api/v1/dashboard/summary")
def dashboard(user: User = Depends(current_user)):
    # Counts intentionally remain zero until dataset and experiment services are implemented.
    return {"datasets": 0, "experiments": 0, "reports": 0, "plan": "FREE", "account_created_at": user.created_at}
