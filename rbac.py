from enum import Enum

from fastapi import Header, HTTPException


class Role(str, Enum):
    DATA_ENGINEER = "data_engineer"
    DATA_ANALYST = "data_analyst"
    ML_ENGINEER = "ml_engineer"


ROLE_PERMISSIONS: dict[Role, dict[str, set[str]]] = {
    Role.DATA_ENGINEER: {
        "upload": {"all"},
        "read": {"bronze", "silver", "gold"},
        "write": {"bronze", "silver", "gold"},
    },
    Role.DATA_ANALYST: {
        "upload": set(),
        "read": {"silver", "gold"},
        "write": set(),
    },
    Role.ML_ENGINEER: {
        "upload": set(),
        "read": {"gold"},
        "write": set(),
    },
}


def require_role(required_role: Role):
    def dependency(x_user_role: str = Header(default="", alias="X-User-Role")) -> Role:
        try:
            role = Role(x_user_role.strip().lower())
        except ValueError as error:
            raise HTTPException(
                status_code=401,
                detail="X-User-Role must be one of: data_engineer, data_analyst, ml_engineer",
            ) from error

        allowed_roles = {
            Role.ML_ENGINEER: {Role.ML_ENGINEER},
            Role.DATA_ANALYST: {Role.DATA_ANALYST, Role.DATA_ENGINEER},
            Role.DATA_ENGINEER: {Role.DATA_ENGINEER},
        }
        if role not in allowed_roles[required_role]:
            raise HTTPException(
                status_code=403,
                detail=f"Role {role.value} cannot perform this action",
            )
        return role

    return dependency


def can(role: Role, action: str, layer: str) -> bool:
    permissions = ROLE_PERMISSIONS[role]
    if action == "upload":
        return "all" in permissions["upload"]
    return layer in permissions.get(action, set())
