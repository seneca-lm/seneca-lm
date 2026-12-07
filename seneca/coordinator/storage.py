"""Zero-egress Presigned Object Storage abstraction for SENECA.

- Production (Package A): Cloudflare R2 via S3-compatible Presigned GET/PUT URLs
  ($0 egress bandwidth, coordinator never proxies binary model/delta payloads).
- Local Dev / Tests: LocalDiskStorage backed by HMAC-signed single-purpose URLs
  served by the coordinator's dev storage routes, enforcing identical size caps.
"""
from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
import time
from typing import Protocol
from urllib.parse import urlencode


class StorageBackend(Protocol):
    def presign_get(self, object_key: str, expires_sec: int = 3600) -> str: ...
    def presign_put(self, object_key: str, max_bytes: int, expires_sec: int = 3600) -> str: ...
    def read_bytes(self, object_key: str) -> bytes: ...
    def write_bytes(self, object_key: str, data: bytes) -> None: ...
    def exists(self, object_key: str) -> bool: ...
    def size_bytes(self, object_key: str) -> int: ...


class LocalDiskStorage:
    """Zero-cost local filesystem storage with HMAC-signed URL tokens for dev & testing."""

    def __init__(self, root_dir: str | Path, public_base_url: str = "", signing_secret: str = "seneca-dev-secret"):
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.public_base_url = public_base_url.rstrip("/")
        self.signing_secret = signing_secret.encode("utf-8")

    def _safe_path(self, object_key: str) -> Path:
        clean = object_key.lstrip("/").replace("\\", "/")
        if ".." in clean.split("/"):
            raise ValueError(f"Path traversal blocked in object_key: {object_key!r}")
        target = (self.root / clean).resolve()
        if not str(target).startswith(str(self.root)):
            raise ValueError(f"Escaped storage root: {object_key!r}")
        return target

    def sign_token(self, method: str, object_key: str, expires_at: int, max_bytes: int = 0) -> str:
        msg = f"{method.upper()}:{object_key}:{expires_at}:{max_bytes}".encode("utf-8")
        return hmac.new(self.signing_secret, msg, hashlib.sha256).hexdigest()

    def verify_token(self, method: str, object_key: str, expires_at: int, max_bytes: int, sig: str) -> bool:
        if int(time.time()) > int(expires_at):
            return False
        expected = self.sign_token(method, object_key, expires_at, max_bytes)
        return hmac.compare_digest(expected, sig)

    def presign_get(self, object_key: str, expires_sec: int = 3600) -> str:
        exp = int(time.time()) + expires_sec
        sig = self.sign_token("GET", object_key, exp, 0)
        q = urlencode({"exp": exp, "sig": sig})
        return f"{self.public_base_url}/v1/storage/{object_key.lstrip('/')}?{q}"

    def presign_put(self, object_key: str, max_bytes: int, expires_sec: int = 3600) -> str:
        exp = int(time.time()) + expires_sec
        sig = self.sign_token("PUT", object_key, exp, max_bytes)
        q = urlencode({"exp": exp, "max_bytes": max_bytes, "sig": sig})
        return f"{self.public_base_url}/v1/storage/{object_key.lstrip('/')}?{q}"

    def read_bytes(self, object_key: str) -> bytes:
        return self._safe_path(object_key).read_bytes()

    def write_bytes(self, object_key: str, data: bytes) -> None:
        p = self._safe_path(object_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)

    def exists(self, object_key: str) -> bool:
        return self._safe_path(object_key).is_file()

    def size_bytes(self, object_key: str) -> int:
        return self._safe_path(object_key).stat().st_size


class CloudflareR2Storage:
    """S3-compatible Cloudflare R2 backend with strict presigned URLs ($0 egress)."""

    def __init__(
        self,
        endpoint_url: str,
        bucket: str,
        access_key_id: str,
        secret_access_key: str,
        region_name: str = "auto",
    ):
        import boto3
        from botocore.config import Config

        self.bucket = bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name=region_name,
            config=Config(signature_version="s3v4"),
        )

    def presign_get(self, object_key: str, expires_sec: int = 3600) -> str:
        return self.client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": object_key.lstrip("/")},
            ExpiresIn=expires_sec,
        )

    def presign_put(self, object_key: str, max_bytes: int, expires_sec: int = 3600) -> str:
        # Note: ContentLength can be enforced at upload time or checked via head_object before aggregation.
        return self.client.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self.bucket,
                "Key": object_key.lstrip("/"),
                "ContentType": "application/octet-stream",
            },
            ExpiresIn=expires_sec,
        )

    def read_bytes(self, object_key: str) -> bytes:
        resp = self.client.get_object(Bucket=self.bucket, Key=object_key.lstrip("/"))
        return resp["Body"].read()

    def write_bytes(self, object_key: str, data: bytes) -> None:
        self.client.put_object(
            Bucket=self.bucket,
            Key=object_key.lstrip("/"),
            Body=data,
            ContentType="application/octet-stream",
        )

    def exists(self, object_key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=object_key.lstrip("/"))
            return True
        except Exception:
            return False

    def size_bytes(self, object_key: str) -> int:
        resp = self.client.head_object(Bucket=self.bucket, Key=object_key.lstrip("/"))
        return int(resp["ContentLength"])


def build_storage_from_env(default_local_dir: str | Path = "./seneca_data/storage") -> StorageBackend:
    """Instantiates CloudflareR2Storage when R2 env vars are set, otherwise LocalDiskStorage."""
    r2_endpoint = os.getenv("SENECA_R2_ENDPOINT", "").strip()
    r2_bucket = os.getenv("SENECA_R2_BUCKET", "").strip()
    r2_key = os.getenv("SENECA_R2_ACCESS_KEY_ID", "").strip()
    r2_secret = os.getenv("SENECA_R2_SECRET_ACCESS_KEY", "").strip()
    if r2_endpoint and r2_bucket and r2_key and r2_secret:
        return CloudflareR2Storage(
            endpoint_url=r2_endpoint,
            bucket=r2_bucket,
            access_key_id=r2_key,
            secret_access_key=r2_secret,
        )
    return LocalDiskStorage(
        root_dir=os.getenv("SENECA_LOCAL_STORAGE_DIR", str(default_local_dir)),
        public_base_url=os.getenv("SENECA_PUBLIC_BASE_URL", ""),
        signing_secret=os.getenv("SENECA_SIGNING_SECRET", "seneca-dev-secret"),
    )
