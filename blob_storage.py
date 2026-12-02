import os

from azure.core.exceptions import ResourceExistsError
from azure.storage.blob import BlobServiceClient, ContainerClient


_AZURITE_CONNECTION_STRING = (
    "DefaultEndpointsProtocol=http;"
    "AccountName=devstoreaccount1;"
    "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/"
    "K1SZFPTOtr/KBHBeksoGMGw==;"
    "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"
)


def get_blob_container_client() -> ContainerClient:
    connection_string = os.getenv(
        "AZURE_STORAGE_CONNECTION_STRING", _AZURITE_CONNECTION_STRING
    )
    container_name = os.getenv(
        "AZURE_STORAGE_CONTAINER_NAME", "demand-forecasting"
    )
    blob_service = BlobServiceClient.from_connection_string(connection_string)
    container = blob_service.get_container_client(container_name)

    try:
        container.create_container()
    except ResourceExistsError:
        pass

    return container
