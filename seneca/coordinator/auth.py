"""Authentication, Ed25519 Anonymous Sandboxing & GitHub/Discord OAuth for SENECA.

Security model:
  - Anonymous Guest Mode (`--anon`):
      * Client generates an Ed25519 keypair locally and signs a registration challenge.
      * Starts at Trust Score 15 ("Cadet"), 0.25x aggregation weight, 100% spot-check,
        max 1 active GPU lease per IP hash.
      * Zero email/account friction — try SENECA in 60 seconds!
  - GitHub / Discord OAuth Mode:
      * Verifies OAuth access token directly against GitHub/Discord API (or signed
        dev token in local test mode).
      * Starts at Trust Score 35 ("Verified Node"), 0.85x weight, up to 4 GPUs (scales to 16 at Sentinel).
      * Seamless migration: anonymous contributors can bind GitHub/Discord later and keep
        their earned Trust Score & token history!
"""
from __future__ import annotations

import hashlib
import os
import re
import secrets
import uuid

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from seneca.coordinator.db import User, utcnow
from seneca.shared.trust import START_TRUST_ANON, START_TRUST_OAUTH


HANDLE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{2,31}$")


def hash_secret(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def hash_ip(ip: str, salt: str = "seneca-ip-v1") -> str:
    return hashlib.sha256(f"{salt}:{ip}".encode("utf-8")).hexdigest()[:32]


def generate_api_key() -> tuple[str, str]:
    raw = "snk_" + secrets.token_urlsafe(32)
    return raw, hash_secret(raw)


def verify_ed25519_signature(public_key_hex: str, message: str, signature_hex: str) -> bool:
    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
        pub.verify(bytes.fromhex(signature_hex), message.encode("utf-8"))
        return True
    except Exception:
        return False


def register_anonymous_user(
    db: Session,
    public_key_hex: str,
    signature_hex: str,
    challenge: str,
    preferred_handle: str | None = None,
) -> tuple[User, str]:
    """Registers or rotates an anonymous Ed25519 guest contributor."""
    if not verify_ed25519_signature(public_key_hex, challenge, signature_hex):
        raise ValueError("Invalid Ed25519 signature for anonymous registration")

    existing = db.scalar(select(User).where(User.public_key_hex == public_key_hex))
    api_key, api_hash = generate_api_key()
    if existing is not None:
        existing.api_key_hash = api_hash
        existing.last_seen_at = utcnow()
        db.commit()
        return existing, api_key

    suffix = hashlib.sha256(bytes.fromhex(public_key_hex)).hexdigest()[:8]
    if preferred_handle and HANDLE_RE.match(preferred_handle):
        base_handle = preferred_handle
    else:
        base_handle = f"anon-{suffix}"

    handle = base_handle
    if db.scalar(select(User).where(User.handle == handle)) is not None:
        handle = f"{base_handle[:22]}-{suffix[:6]}"

    user = User(
        id=f"usr_{uuid.uuid4().hex[:16]}",
        handle=handle,
        provider="anon",
        public_key_hex=public_key_hex,
        api_key_hash=api_hash,
        trust_score=float(START_TRUST_ANON),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user, api_key


def resolve_oauth_identity(provider: str, access_token: str, allow_dev_tokens: bool = False) -> tuple[str, str]:
    """Verifies a GitHub or Discord OAuth access token and returns (provider_uid, handle)."""
    provider = provider.lower().strip()
    if provider not in ("github", "discord"):
        raise ValueError("Unsupported OAuth provider. Choose 'github' or 'discord'.")

    # Optional test-only offline OAuth prefix (explicitly disabled in production)
    if allow_dev_tokens and access_token.startswith("dev:"):
        handle = access_token.split(":", 1)[1].strip() or "dev-user"
        uid = hash_secret(f"{provider}:{handle}")[:16]
        return uid, handle

    with httpx.Client(timeout=8.0) as client:
        if provider == "github":
            r = client.get(
                "https://api.github.com/user",
                headers={"Authorization": f"Bearer {access_token}", "Accept": "application/vnd.github+json"},
            )
            if r.status_code != 200:
                raise ValueError("GitHub OAuth token verification failed")
            data = r.json()
            return str(data["id"]), str(data["login"])
        else:
            r = client.get(
                "https://discord.com/api/v10/users/@me",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            if r.status_code != 200:
                raise ValueError("Discord OAuth token verification failed")
            data = r.json()
            return str(data["id"]), str(data.get("username") or f"discord-{data['id']}")


def register_or_login_oauth_user(
    db: Session,
    provider: str,
    access_token: str,
    allow_dev_tokens: bool = False,
) -> tuple[User, str]:
    provider_uid, raw_handle = resolve_oauth_identity(provider, access_token, allow_dev_tokens=allow_dev_tokens)
    existing = db.scalar(
        select(User).where(User.provider == provider, User.provider_uid == provider_uid)
    )
    if allow_dev_tokens and access_token.startswith("dev:"):
        # Deterministic key per dev user so multi-GPU & multi-PC logins never invalidate each other!
        secret = os.getenv("SENECA_SIGNING_SECRET", "seneca-dev-secret")
        api_key = "snk_" + hashlib.sha256(f"{secret}:{provider}:{provider_uid}".encode("utf-8")).hexdigest()[:48]
        api_hash = hash_secret(api_key)
    else:
        api_key, api_hash = generate_api_key()
    if existing is not None:
        existing.api_key_hash = api_hash
        existing.last_seen_at = utcnow()
        db.commit()
        return existing, api_key

    clean_handle = re.sub(r"[^a-zA-Z0-9_-]", "-", raw_handle)[:28] or f"{provider}-node"
    handle = clean_handle
    if db.scalar(select(User).where(User.handle == handle)) is not None:
        handle = f"{clean_handle[:22]}-{provider_uid[:5]}"

    user = User(
        id=f"usr_{uuid.uuid4().hex[:16]}",
        handle=handle,
        provider=provider,
        provider_uid=provider_uid,
        api_key_hash=api_hash,
        trust_score=float(START_TRUST_OAUTH),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user, api_key


def migrate_anon_to_oauth(
    db: Session,
    anon_user: User,
    provider: str,
    access_token: str,
    allow_dev_tokens: bool = False,
) -> User:
    """Upgrades an anonymous guest account to GitHub/Discord while preserving Trust Score & history."""
    if anon_user.provider != "anon":
        raise ValueError("Account is already linked to an OAuth provider")
    provider_uid, raw_handle = resolve_oauth_identity(provider, access_token, allow_dev_tokens=allow_dev_tokens)
    conflict = db.scalar(select(User).where(User.provider == provider, User.provider_uid == provider_uid))
    if conflict is not None:
        raise ValueError("This OAuth identity is already linked to another SENECA account")

    clean_handle = re.sub(r"[^a-zA-Z0-9_-]", "-", raw_handle)[:28]
    if clean_handle and db.scalar(select(User).where(User.handle == clean_handle)) is None:
        anon_user.handle = clean_handle
    anon_user.provider = provider
    anon_user.provider_uid = provider_uid
    anon_user.trust_score = max(float(anon_user.trust_score), float(START_TRUST_OAUTH))
    anon_user.last_seen_at = utcnow()
    db.commit()
    db.refresh(anon_user)
    return anon_user


def authenticate_bearer(db: Session, authorization: str | None) -> User:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise PermissionError("Missing Bearer API key")
    raw_key = authorization.split(" ", 1)[1].strip()
    user = db.scalar(select(User).where(User.api_key_hash == hash_secret(raw_key)))
    if user is None:
        raise PermissionError("Invalid SENECA API key")
    if user.is_quarantined:
        raise PermissionError("Account is quarantined due to Byzantine anomaly detection")
    return user
