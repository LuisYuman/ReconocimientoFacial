"""Authorization rules by camera/zone."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AccessDecision:
    status: str
    name: str | None
    score: float
    user_id: int | None = None


def decide_access(
    *,
    score: float,
    threshold: float,
    name: str | None,
    camera_id: str,
    allowed_cameras: list[str] | tuple[str, ...] | None,
    user_id: int | None = None,
) -> AccessDecision:
    if name is None or score < threshold:
        return AccessDecision("DESCONOCIDO", None, score, None)

    if camera_id in (allowed_cameras or []):
        return AccessDecision("AUTORIZADO", name, score, user_id)

    return AccessDecision("NO_AUTORIZADO", name, score, user_id)

