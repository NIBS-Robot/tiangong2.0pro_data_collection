from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from ..config import get_lakefs_storage
import logging

logger = logging.getLogger(__name__)

branches_router = APIRouter(prefix="/api/v1/branches", tags=["Branches"])


class BranchCreateRequest(BaseModel):
    """Request model for creating a new branch"""

    branch_name: str = Field(..., description="Name for the new branch")
    source_branch: str = Field(default="main", description="Source branch to fork from")


class BranchInfo(BaseModel):
    """Information about a branch"""

    id: str
    commit_id: str
    creation_date: Optional[str] = None
    source_branch: Optional[str] = None


class BranchCreateResponse(BaseModel):
    """Response model for branch creation"""

    success: bool
    branch: Optional[BranchInfo] = None
    error: Optional[str] = None


class BranchListResponse(BaseModel):
    """Response model for listing branches"""

    branches: List[BranchInfo]
    total: int


@branches_router.post("/create", response_model=BranchCreateResponse)
async def create_branch(
    request: BranchCreateRequest,
    repo: str = Query(..., description="LakeFS repository ID"),
):
    """
    Create a new branch in LakeFS.

    This endpoint creates a new branch from an existing source branch.
    The branch will be a fork of the source branch at its current state.
    """
    try:
        lakefs = get_lakefs_storage()

        if not lakefs:
            raise HTTPException(
                status_code=503,
                detail="LakeFS is not configured. Please set LAKEFS_* environment variables.",
            )

        # Create the branch
        branch_info = lakefs.create_branch(
            repo_name=repo,
            branch_name=request.branch_name,
            source_branch=request.source_branch,
        )

        return BranchCreateResponse(
            success=True,
            branch=BranchInfo(
                id=branch_info["id"],
                commit_id=branch_info["commit_id"],
                creation_date=str(branch_info.get("creation_date")),
                source_branch=branch_info.get("source_branch"),
            ),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create branch: {str(e)}")
        return BranchCreateResponse(
            success=False, error=f"Failed to create branch: {str(e)}"
        )


@branches_router.get("/list", response_model=BranchListResponse)
async def list_branches(
    repo: str = Query(..., description="LakeFS repository ID"),
    prefix: Optional[str] = None,
):
    """
    List all branches in the LakeFS repository.

    Optionally filter branches by prefix.
    """
    try:
        lakefs = get_lakefs_storage()

        if not lakefs:
            raise HTTPException(
                status_code=503,
                detail="LakeFS is not configured. Please set LAKEFS_* environment variables.",
            )

        # List branches
        branches = lakefs.list_branches(repo_name=repo, prefix=prefix)

        return BranchListResponse(
            branches=[
                BranchInfo(
                    id=branch["id"],
                    commit_id=branch["commit_id"],
                    creation_date=str(branch.get("creation_date"))
                    if branch.get("creation_date")
                    else None,
                )
                for branch in branches
            ],
            total=len(branches),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to list branches: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to list branches: {str(e)}"
        )


@branches_router.get("/{branch_name}", response_model=BranchInfo)
async def get_branch(
    branch_name: str, repo: str = Query(..., description="LakeFS repository ID")
):
    """
    Get information about a specific branch.
    """
    try:
        lakefs = get_lakefs_storage()

        if not lakefs:
            raise HTTPException(
                status_code=503,
                detail="LakeFS is not configured. Please set LAKEFS_* environment variables.",
            )

        # Get branch info
        branch_info = lakefs.get_branch(repo_name=repo, branch_name=branch_name)

        return BranchInfo(
            id=branch_info["id"],
            commit_id=branch_info["commit_id"],
            creation_date=str(branch_info.get("creation_date"))
            if branch_info.get("creation_date")
            else None,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get branch '{branch_name}': {str(e)}")
        raise HTTPException(status_code=404, detail=f"Branch '{branch_name}' not found")


class CommitInfo(BaseModel):
    """Information about a commit"""

    id: str
    message: str
    author: str
    creation_date: Optional[str] = None
    metadata: Dict[str, Any] = {}


class CommitHistoryResponse(BaseModel):
    """Response model for commit history"""

    commits: List[CommitInfo]
    total: int
    branch: str
    dataset_path: Optional[str] = None


class CommitDetailsResponse(BaseModel):
    """Detailed commit information"""

    id: str
    message: str
    author: str
    creation_date: Optional[str] = None
    metadata: Dict[str, Any] = {}
    parents: List[str] = []


@branches_router.get("/{branch_name}/commits", response_model=CommitHistoryResponse)
async def get_commit_history(
    branch_name: str,
    repo: str = Query(..., description="LakeFS repository ID"),
    dataset_path: Optional[str] = Query(
        None, description="Filter commits by dataset path"
    ),
    limit: int = Query(50, description="Maximum number of commits to return", le=100),
):
    """
    Get commit history for a branch, optionally filtered by dataset path.

    This endpoint returns the commit history for a specific branch.
    If a dataset_path is provided, it filters commits related to that dataset.
    """
    try:
        lakefs = get_lakefs_storage()

        if not lakefs:
            raise HTTPException(
                status_code=503,
                detail="LakeFS is not configured. Please set LAKEFS_* environment variables.",
            )

        # Infer branch from dataset path if provided (second segment)
        effective_branch = branch_name
        if dataset_path:
            parts = str(dataset_path).strip("/").split("/")
            if len(parts) >= 2:
                # parts[0] is repo, parts[1] is branch
                effective_branch = parts[1]

        # Get commit history
        commits = lakefs.get_commit_history(
            repo_name=repo,
            branch_name=effective_branch,
            path_prefix=dataset_path,
            limit=limit,
        )

        return CommitHistoryResponse(
            commits=[
                CommitInfo(
                    id=commit["id"],
                    message=commit["message"],
                    author=commit["author"],
                    creation_date=commit.get("creation_date"),
                    metadata=commit.get("metadata", {}),
                )
                for commit in commits
            ],
            total=len(commits),
            branch=effective_branch,
            dataset_path=dataset_path,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            f"Failed to get commit history for branch '{branch_name}': {str(e)}"
        )
        raise HTTPException(
            status_code=500, detail=f"Failed to get commit history: {str(e)}"
        )


@branches_router.get(
    "/{branch_name}/commits/{commit_id}", response_model=CommitDetailsResponse
)
async def get_commit_details(
    branch_name: str,
    commit_id: str,
    repo: str = Query(..., description="LakeFS repository ID"),
):
    """
    Get detailed information about a specific commit.
    """
    try:
        lakefs = get_lakefs_storage()

        if not lakefs:
            raise HTTPException(
                status_code=503,
                detail="LakeFS is not configured. Please set LAKEFS_* environment variables.",
            )

        # Get commit details
        commit = lakefs.get_commit_details(repo, branch_name, commit_id)

        return CommitDetailsResponse(
            id=commit["id"],
            message=commit["message"],
            author=commit["author"],
            creation_date=commit.get("creation_date"),
            metadata=commit.get("metadata", {}),
            parents=commit.get("parents", []),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get commit details for '{commit_id}': {str(e)}")
        raise HTTPException(status_code=404, detail=f"Commit '{commit_id}' not found")
