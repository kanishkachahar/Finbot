"""RBAC policy loader and retrieval-time Qdrant metadata filter builder."""

from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import yaml
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from app.config import get_settings


class RBACPolicyError(ValueError):
    """Raised when a role or RBAC configuration is invalid."""


@lru_cache(maxsize=1)
def load_rbac_config(config_path: str | None = None) -> Dict[str, dict]:
    """Load and validate role-to-department mappings from rbac_config.yaml."""
    settings = get_settings()
    path = Path(config_path) if config_path else settings.resolve_path(settings.rbac_config_path)
    if not path.exists():
        raise RBACPolicyError(f"RBAC config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    roles = raw.get("roles")
    if not isinstance(roles, dict) or not roles:
        raise RBACPolicyError("RBAC config must define a non-empty 'roles' mapping")

    normalized: Dict[str, dict] = {}
    for role_name, entry in roles.items():
        depts = entry.get("allowed_departments") if isinstance(entry, dict) else None
        if not isinstance(depts, list) or not depts:
            raise RBACPolicyError(f"Role '{role_name}' must specify allowed_departments")
        raw_upload_depts = entry.get("upload_departments", [])
        if not isinstance(raw_upload_depts, list):
            raise RBACPolicyError(f"Role '{role_name}' upload_departments must be a list")
        normalized[role_name] = {
            "description": str(entry.get("description", "")),
            "allowed_departments": [str(d).strip() for d in depts],
            "upload_departments": [str(d).strip() for d in raw_upload_depts if str(d).strip()],
        }
    return normalized


def list_roles() -> List[str]:
    """Return all configured role names."""
    return list(load_rbac_config().keys())


def get_allowed_departments(role: str) -> List[str]:
    """Return permitted read departments for a verified role. Fails closed on unknown roles."""
    roles = load_rbac_config()
    if role not in roles:
        raise RBACPolicyError(f"Unknown role '{role}' rejected by RBAC policy")
    return list(roles[role]["allowed_departments"])


def get_upload_departments(role: str) -> List[str]:
    """Return permitted upload departments for a verified role. Fails closed on unknown roles."""
    roles = load_rbac_config()
    if role not in roles:
        raise RBACPolicyError(f"Unknown role '{role}' rejected by RBAC policy")
    return list(roles[role]["upload_departments"])


def can_upload_to_department(role: str, department: str) -> bool:
    """Return True if the verified role is explicitly permitted to upload to `department`."""
    return department.strip().lower() in {d.lower() for d in get_upload_departments(role)}


def get_allowed_roles_for_department(department: str) -> List[str]:
    """Return every role permitted to read chunks from the given department."""
    roles = load_rbac_config()
    allowed = [
        role_name
        for role_name, cfg in roles.items()
        if department in cfg["allowed_departments"]
    ]
    return sorted(allowed)


def build_qdrant_filter(role: str) -> Filter:
    """
    Build a strict retrieval-time Qdrant payload filter for a verified JWT role.

    Enforces both:
      1. department IN allowed_departments(role)
      2. allowed_roles CONTAINS role
    """
    allowed_depts = get_allowed_departments(role)
    return Filter(
        must=[
            FieldCondition(key="department", match=MatchAny(any=allowed_depts)),
            FieldCondition(key="allowed_roles", match=MatchValue(value=role)),
        ]
    )
