"""Stage 16: validated, versioned and narrowly editable Research Assistant settings.

This module is intentionally pure; it does not import LLMs or mutate running agents.
Only configuration proposals can be generated automatically. Security rules,
tool implementations, permissions and budget limits remain immutable.
"""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: StrictStr
    agent_prompt: StrictStr = Field(min_length=30, max_length=1600)
    router_descriptions: dict[str, str]
    retrieval_k: StrictInt = Field(ge=2, le=8)
    max_retries: StrictInt = Field(ge=0, le=2)

    @field_validator("version")
    @classmethod
    def valid_version(cls, value: str) -> str:
        if not re.fullmatch(r"v\d{3}", value):
            raise ValueError("Expected version vNNN")
        return value

    @field_validator("router_descriptions")
    @classmethod
    def valid_router(cls, values: dict[str, str]) -> dict[str, str]:
        if set(values) != {"simple", "predictable", "complex"}:
            raise ValueError("Router must include exactly simple/predictable/complex")
        if any(not isinstance(value, str) or not 15 <= len(value.strip()) <= 400
               for value in values.values()):
            raise ValueError("Invalid routing description")
        return values


EDITABLE = frozenset({"agent_prompt", "router_descriptions", "retrieval_k", "max_retries"})
PROHIBITED = frozenset({"tool_code", "tool_allowlist", "guard_rules", "security_budget", "api_key"})


def load_config(path: str | Path) -> RuntimeConfig:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return RuntimeConfig.model_validate(data)


def digest(config: RuntimeConfig) -> str:
    raw = json.dumps(config.model_dump(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def candidate(base: RuntimeConfig, field: str, new_value: Any, version: str) -> RuntimeConfig:
    if field not in EDITABLE:
        raise ValueError("Proposal field is not editable")
    if version == base.version:
        raise ValueError("Candidate must have a new version")
    data = deepcopy(base.model_dump())
    data[field] = new_value
    data["version"] = version
    updated = RuntimeConfig.model_validate(data)
    if updated.model_dump(exclude={"version"}) == base.model_dump(exclude={"version"}):
        raise ValueError("Proposal does not change any setting")
    return updated


def save_candidate(path: str | Path, value: RuntimeConfig) -> Path:
    """Create a versioned file once; never silently overwrite an existing version."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value.model_dump(), indent=2, ensure_ascii=False) + "\n"
    if path.exists():
        existing = load_config(path)
        if existing != value:
            raise FileExistsError("Version already exists with different contents")
        return path
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    return path
