from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List
from ..config import get_lakefs_storage
import logging

logger = logging.getLogger(__name__)

repos_router = APIRouter(prefix="/api/v1/repos", tags=["Repositories"])


class RepoInfo(BaseModel):
    id: str


class RepoListResponse(BaseModel):
    repos: List[RepoInfo]
    total: int


@repos_router.get("/list", response_model=RepoListResponse)
async def list_repositories():
    try:
        lakefs = get_lakefs_storage()
        if not lakefs:
            raise HTTPException(
                status_code=503,
                detail="LakeFS is not configured. Please set LAKEFS_* environment variables.",
            )

        repos = lakefs.list_repositories()
        return RepoListResponse(
            repos=[RepoInfo(id=r["id"]) for r in repos], total=len(repos)
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to list repositories: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list repositories: {e}")
