import boto3
from botocore.client import Config
from app.config import settings


def get_r2_client():
    return boto3.client(
        "s3",
        endpoint_url=settings.R2_ENDPOINT_URL,
        aws_access_key_id=settings.R2_ACCESS_KEY_ID,
        aws_secret_access_key=settings.R2_SECRET_ACCESS_KEY,
        config=Config(signature_version="s3v4"),
        region_name=settings.R2_REGION,
    )


async def upload_file(file_bytes: bytes, storage_path: str, content_type: str) -> str:
    """Upload file to R2 and return the storage path."""
    import asyncio
    client = get_r2_client()

    def _upload():
        client.put_object(
            Bucket=settings.R2_BUCKET_NAME,
            Key=storage_path,
            Body=file_bytes,
            ContentType=content_type,
        )
    await asyncio.to_thread(_upload)
    return storage_path


async def download_file(storage_path: str) -> bytes:
    """Download file from R2."""
    import asyncio
    client = get_r2_client()

    def _download():
        response = client.get_object(Bucket=settings.R2_BUCKET_NAME, Key=storage_path)
        return response["Body"].read()

    return await asyncio.to_thread(_download)


async def delete_files(storage_paths: list[str]) -> None:
    """Delete multiple files from R2."""
    import asyncio
    if not storage_paths:
        return
    client = get_r2_client()

    def _delete():
        for i in range(0, len(storage_paths), 1000):  # API limit per request
            result = client.delete_objects(
                Bucket=settings.R2_BUCKET_NAME,
                Delete={"Objects": [{"Key": p} for p in storage_paths[i:i + 1000]]},
            )
            if result.get("Errors"):  # reported in the response, not raised
                raise RuntimeError(f"File deletion failed: {result['Errors'][:3]}")
    await asyncio.to_thread(_delete)


def generate_presigned_upload_url(storage_path: str, content_type: str, expires_in: int = 3600) -> str:
    client = get_r2_client()
    return client.generate_presigned_url(
        "put_object",
        Params={
            "Bucket": settings.R2_BUCKET_NAME,
            "Key": storage_path,
            "ContentType": content_type,
        },
        ExpiresIn=expires_in,
    )
