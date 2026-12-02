import logging
from pathlib import PurePosixPath
from uuid import uuid4

from azure.core.exceptions import AzureError
from azure.storage.blob import ContentSettings
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile

from blob_storage import get_blob_container_client
from rbac import ROLE_PERMISSIONS, Role, can, require_role


logger = logging.getLogger(__name__)
app = FastAPI(title="Demand Forecasting Medallion Pipeline")


@app.post("/upload", status_code=201)
def upload_csv(
    file: UploadFile = File(...),
    role: Role = Depends(require_role(Role.DATA_ENGINEER)),
) -> dict[str, str]:
    original_filename = (file.filename or "").replace("\\", "/")
    filename = PurePosixPath(original_filename).name
    if not filename or PurePosixPath(filename).suffix.lower() != ".csv":
        raise HTTPException(
            status_code=400, detail="Upload a file with a .csv extension"
        )

    blob_name = f"{uuid4().hex}_{filename}"
    try:
        container = get_blob_container_client()
        blob = container.get_blob_client(blob_name)
        file.file.seek(0)
        blob.upload_blob(
            file.file,
            overwrite=False,
            content_settings=ContentSettings(content_type="text/csv"),
        )
    except AzureError as error:
        logger.exception("Failed to upload CSV to Azure Blob Storage")
        raise HTTPException(
            status_code=503, detail="Failed to store the CSV in Blob Storage"
        ) from error

    return {
        "container": container.container_name,
        "blob_name": blob_name,
        "message": "CSV uploaded successfully",
    }


@app.get("/roles")
def list_roles() -> dict[str, dict[str, list[str]]]:
    return {
        role.value: {
            action: sorted(resources)
            for action, resources in permissions.items()
        }
        for role, permissions in ROLE_PERMISSIONS.items()
    }


@app.get("/access-check")
def access_check(
    action: str,
    layer: str,
    x_user_role: str = Header(default="", alias="X-User-Role"),
) -> dict[str, bool | str]:
    try:
        role = Role(x_user_role.strip().lower())
    except ValueError as error:
        raise HTTPException(
            status_code=401,
            detail="X-User-Role must be one of: data_engineer, data_analyst, ml_engineer",
        ) from error
    layer = layer.lower()
    if action not in {"read", "write", "upload"} or layer not in {
        "bronze",
        "silver",
        "gold",
        "all",
    }:
        raise HTTPException(status_code=400, detail="Invalid action or layer")
    return {"role": role.value, "allowed": can(role, action, layer)}
