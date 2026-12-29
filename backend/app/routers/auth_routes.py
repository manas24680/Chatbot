"""Authentication and user profile endpoints: register, login, profile, and avatar."""

from __future__ import annotations

import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.auth import create_access_token, get_current_user, hash_password, verify_password
from app.database import get_db
from app.models import User
from app.rag import get_user_storage_dir
from app.schemas import LoginRequest, ProfileUpdateRequest, RegisterRequest, TokenResponse, UserOut

router = APIRouter(prefix="/api/auth", tags=["auth"])

MAX_AVATAR_BYTES = 2 * 1024 * 1024  # 2 MB
ALLOWED_AVATAR_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
_DOB_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# (min_digits, max_digits) for supported international calling codes
COUNTRY_PHONE_RULES: dict[str, tuple[int, int]] = {
    "+91": (10, 10),
    "+1": (10, 10),
    "+44": (10, 10),
    "+61": (9, 9),
    "+971": (9, 9),
    "+966": (9, 9),
    "+65": (8, 8),
    "+81": (10, 10),
    "+82": (9, 10),
    "+86": (11, 11),
    "+49": (10, 11),
    "+33": (9, 9),
    "+39": (9, 10),
    "+34": (9, 9),
    "+31": (9, 9),
    "+55": (10, 11),
    "+52": (10, 10),
    "+27": (9, 9),
    "+234": (10, 10),
    "+62": (9, 12),
    "+63": (10, 10),
    "+60": (9, 10),
    "+92": (10, 10),
    "+880": (10, 10),
    "+94": (9, 9),
    "+977": (10, 10),
    "+64": (8, 10),
    "+7": (10, 10),
}


def _serialize_user(user: User) -> UserOut:
    avatar_exists = False
    if user.avatar_filename:
        avatar_path = get_user_storage_dir(user.id) / user.avatar_filename
        avatar_exists = avatar_path.is_file()
    return UserOut(
        id=user.id,
        username=user.username,
        email=user.email,
        created_at=user.created_at,
        first_name=user.first_name,
        last_name=user.last_name,
        dob=user.dob,
        gender=user.gender,
        phone=user.phone,
        location=user.location,
        has_avatar=avatar_exists,
        avatar_updated_at=user.avatar_updated_at if avatar_exists else None,
    )


def _clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _remove_avatar_files(user: User) -> None:
    user_dir = get_user_storage_dir(user.id)
    for ext in ALLOWED_AVATAR_TYPES:
        candidate = user_dir / f"avatar{ext}"
        if candidate.is_file():
            candidate.unlink(missing_ok=True)
    user.avatar_filename = None
    user.avatar_updated_at = None


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> TokenResponse:
    username = payload.username.strip()
    email = payload.email.strip().lower()

    if len(username) < 3:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username must be at least 3 characters.",
        )

    existing = db.scalar(
        select(User).where(or_(User.email == email, User.username == username))
    )
    if existing is not None:
        field = "email" if existing.email == email else "username"
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"An account with this {field} already exists.",
        )

    user = User(
        username=username,
        email=email,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, user.email)
    return TokenResponse(access_token=token, user=_serialize_user(user))


def _phone_digits(value: str | None) -> str:
    return re.sub(r"\D", "", value or "")


def _find_user_by_identifier(db: Session, raw_identifier: str) -> User | None:
    """Resolve a login identifier as either email or saved mobile number."""
    cleaned = raw_identifier.strip()
    if not cleaned:
        return None
    if "@" in cleaned:
        return db.scalar(select(User).where(User.email == cleaned.lower()))

    input_digits = _phone_digits(cleaned)
    if len(input_digits) < 8:
        return None

    # Exact formatted match first (fast path)
    candidates = db.scalars(select(User).where(User.phone.is_not(None))).all()
    exact_matches = [u for u in candidates if _phone_digits(u.phone) == input_digits]
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        return None

    # Allow logging in with local digits (without country code) if uniquely matched
    local_matches = []
    for u in candidates:
        parts = (u.phone or "").split(" ", 1)
        if len(parts) == 2 and _phone_digits(parts[1]) == input_digits:
            local_matches.append(u)
    return local_matches[0] if len(local_matches) == 1 else None


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    raw_identifier = (payload.identifier or (str(payload.email) if payload.email else "")).strip()
    if not raw_identifier:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email or mobile number is required.",
        )

    is_phone_login = "@" not in raw_identifier
    user = _find_user_by_identifier(db, raw_identifier)
    if user is None:
        if is_phone_login:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    "Mobile number not found. Sign in with your email and add "
                    "your mobile number in Profile first."
                ),
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    if not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=(
                "Invalid mobile number or password."
                if is_phone_login
                else "Invalid email or password."
            ),
        )

    token = create_access_token(user.id, user.email)
    return TokenResponse(access_token=token, user=_serialize_user(user))


@router.get("/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)) -> UserOut:
    return _serialize_user(current_user)


@router.put("/me", response_model=UserOut)
def update_profile(
    payload: ProfileUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserOut:
    dob = _clean_optional(payload.dob)
    if dob is not None:
        if not _DOB_PATTERN.match(dob):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Date of birth must be in YYYY-MM-DD format.",
            )
        try:
            parsed = datetime.strptime(dob, "%Y-%m-%d").date()
            if parsed > datetime.now(timezone.utc).date():
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Date of birth cannot be in the future.",
                )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid calendar date for date of birth.",
            ) from exc

    username = _clean_optional(payload.username)
    if username is not None and username != current_user.username:
        if len(username) < 3:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Username must be at least 3 characters.",
            )
        taken = db.scalar(
            select(User).where(User.username == username, User.id != current_user.id)
        )
        if taken is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This username is already taken.",
            )
        current_user.username = username

    phone = _clean_optional(payload.phone)
    if phone is not None:
        m = re.fullmatch(r"(\+\d{1,4})\s+(\d+)", phone)
        if m:
            code, digits = m.group(1), m.group(2)
            rule = COUNTRY_PHONE_RULES.get(code)
            if rule is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported country code '{code}'.",
                )
            min_len, max_len = rule
            if not (min_len <= len(digits) <= max_len):
                expected = f"{min_len}" if min_len == max_len else f"{min_len}–{max_len}"
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Phone number for {code} must be {expected} digits.",
                )
            phone = f"{code} {digits}"
        elif re.fullmatch(r"\d{10}", phone):
            # Backwards compatibility for bare 10-digit numbers
            phone = f"+91 {phone}"
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Phone number must include a valid country code and digits.",
            )

        # Prevent duplicate mobile numbers across accounts since phone can be used to log in
        other_users = db.scalars(
            select(User).where(User.id != current_user.id, User.phone.is_not(None))
        ).all()
        new_digits = _phone_digits(phone)
        if any(_phone_digits(u.phone) == new_digits for u in other_users):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This mobile number is already linked to another account.",
            )

    current_user.first_name = _clean_optional(payload.first_name)
    current_user.last_name = _clean_optional(payload.last_name)
    current_user.dob = dob
    current_user.gender = _clean_optional(payload.gender)
    current_user.phone = phone
    current_user.location = _clean_optional(payload.location)

    db.commit()
    db.refresh(current_user)
    return _serialize_user(current_user)


@router.post("/me/avatar", response_model=UserOut)
async def upload_avatar(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserOut:
    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AVATAR_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .jpg, .jpeg, .png, and .webp profile photos are supported.",
        )

    data = await file.read()
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image is empty.",
        )
    if len(data) > MAX_AVATAR_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Profile photo must be 2 MB or smaller.",
        )

    _remove_avatar_files(current_user)
    stored_name = f"avatar{ext}"
    target = get_user_storage_dir(current_user.id) / stored_name
    target.write_bytes(data)

    current_user.avatar_filename = stored_name
    current_user.avatar_updated_at = str(int(datetime.now(timezone.utc).timestamp() * 1000))
    db.commit()
    db.refresh(current_user)
    return _serialize_user(current_user)


@router.get("/me/avatar")
def get_avatar(current_user: User = Depends(get_current_user)):
    if not current_user.avatar_filename:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No profile photo uploaded.",
        )
    target = get_user_storage_dir(current_user.id) / current_user.avatar_filename
    if not target.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Profile photo not found.",
        )
    media_type = ALLOWED_AVATAR_TYPES.get(target.suffix.lower(), "application/octet-stream")
    return FileResponse(path=target, media_type=media_type)


@router.delete("/me/avatar", response_model=UserOut)
def delete_avatar(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserOut:
    _remove_avatar_files(current_user)
    db.commit()
    db.refresh(current_user)
    return _serialize_user(current_user)


@router.delete("/me")
def delete_account(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    """Permanently delete the authenticated user, cascaded SQL rows, and local storage."""
    user_id = current_user.id
    user_dir = get_user_storage_dir(user_id)

    db.delete(current_user)
    db.commit()

    if user_dir.exists():
        shutil.rmtree(user_dir, ignore_errors=True)

    return {"deleted": True, "user_id": user_id}
