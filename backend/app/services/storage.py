from pathlib import Path
from uuid import uuid4
from app.core.config import settings


class LocalStorage:
    """Local development adapter. Replace with an S3 adapter for deployment."""
    def __init__(self):
        self.root = Path(settings.local_storage_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    async def save(self, organization_id: str, filename: str, content: bytes) -> str:
        safe_name = Path(filename).name
        key = f"{organization_id}/{uuid4()}-{safe_name}"
        destination = self.root / key
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        return key

    async def read(self, key: str) -> bytes:
        path = (self.root / key).resolve()
        if self.root not in path.parents:
            raise ValueError("Invalid storage key")
        return path.read_bytes()


storage = LocalStorage()
