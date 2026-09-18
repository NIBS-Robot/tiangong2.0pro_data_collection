"""API routes for repo-level inspection functionality."""

from fastapi import APIRouter, Query, HTTPException
from typing import Optional, List, Dict, Any
from pydantic import BaseModel

from .repo_job_manager import repo_job_manager, RepoJobStatus
from .storage import RepoInspectionStorage
from ..models import DatasetSummaryMeta

router = APIRouter(prefix="/api/repo_inspection", tags=["repo_inspection"])

# Storage instance
storage = RepoInspectionStorage()


class RepoComputeRequest(BaseModel):
    """Request model for starting repo inspection computation."""

    repo: str
    branch: str
    inspection_type: str = "dataset_summary"
    force_recompute: bool = False
    dataset_filter: Optional[str] = None


class RepoInspectionType(BaseModel):
    """Model for repo inspection type information."""

    type: str
    name: str
    description: str


class RepoInspectionStatusResponse(BaseModel):
    """Response model for repo inspection status."""

    status: str
    progress: Optional[float] = None
    message: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    elapsed_seconds: Optional[float] = None
    total_datasets: Optional[int] = None
    completed_datasets: Optional[int] = None
    failed_datasets: Optional[int] = None


class RepoInspectionResultResponse(BaseModel):
    """Response model for repo inspection result."""

    data: Dict[str, Any]
    metadata: Dict[str, Any]


class RepoInspectionListItem(BaseModel):
    """Item in repo inspection list response."""

    type: str
    name: str
    description: str
    status: str
    last_computed: Optional[str] = None


# Available repo inspection types
REPO_INSPECTION_TYPES = [
    RepoInspectionType(
        type="dataset_summary",
        name="Dataset Summary",
        description="Generate comprehensive summary of all datasets in the repository branch, including episode counts, quality distributions, and review status",
    ),
    # Future inspection types can be added here
    # RepoInspectionType(
    #     type="first_frame_variance_grid",
    #     name="First Frame Variance Grid",
    #     description="Visual grid of first frame variance analysis across all datasets",
    # ),
]


@router.post("/compute")
async def compute_repo_inspection(request: RepoComputeRequest):
    """Start or get status of repo inspection computation."""
    # Validate inspection type
    valid_types = [t.type for t in REPO_INSPECTION_TYPES]
    if request.inspection_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid inspection type: {request.inspection_type}. Valid types: {valid_types}",
        )

    # Start or get inspection status
    result = repo_job_manager.start_repo_inspection(
        repo=request.repo,
        branch=request.branch,
        inspection_type=request.inspection_type,
        force=request.force_recompute,
    )

    return result


@router.get("/status")
async def get_repo_inspection_status(
    repo: str = Query(..., description="Repository name"),
    branch: str = Query(..., description="Branch name"),
    inspection_type: str = Query(..., description="Inspection type"),
) -> RepoInspectionStatusResponse:
    """Get status of a repo inspection job."""
    job_info = repo_job_manager.get_job_info(repo, branch, inspection_type)

    if not job_info:
        # Check if there's a cached result
        cached_result = await storage.get_repo_result(repo, branch, inspection_type)
        if cached_result:
            return RepoInspectionStatusResponse(
                status="completed",
                progress=100.0,
                message="Cached result available",
                completed_at=cached_result.get("metadata", {}).get("computed_at"),
            )
        return RepoInspectionStatusResponse(
            status="idle", message="No inspection running or cached"
        )

    return RepoInspectionStatusResponse(
        status=job_info.status.value,
        progress=job_info.progress,
        message=job_info.message,
        started_at=job_info.started_at.isoformat() if job_info.started_at else None,
        completed_at=job_info.completed_at.isoformat()
        if job_info.completed_at
        else None,
        elapsed_seconds=job_info.elapsed_seconds,
        total_datasets=job_info.total_datasets,
        completed_datasets=job_info.completed_datasets,
        failed_datasets=job_info.failed_datasets,
    )


@router.get("/result")
async def get_repo_inspection_result(
    repo: str = Query(..., description="Repository name"),
    branch: str = Query(..., description="Branch name"),
    inspection_type: str = Query(..., description="Inspection type"),
) -> RepoInspectionResultResponse:
    """Get result of completed repo inspection."""
    # First check if job has result in memory
    job_info = repo_job_manager.get_job_info(repo, branch, inspection_type)

    if job_info and job_info.status == RepoJobStatus.COMPLETED and job_info.result:
        # Save to storage if not already saved
        await storage.save_repo_result(
            repo=repo,
            branch=branch,
            inspection_type=inspection_type,
            result=job_info.result,
            computation_time=job_info.elapsed_seconds,
        )

        return RepoInspectionResultResponse(
            data=job_info.result,
            metadata={
                "computed_at": job_info.completed_at.isoformat()
                if job_info.completed_at
                else None,
                "computation_time": job_info.elapsed_seconds,
                "repo": repo,
                "branch": branch,
                "inspection_type": inspection_type,
            },
        )

    # Check storage for cached result
    cached_result = await storage.get_repo_result(repo, branch, inspection_type)
    if cached_result:
        return RepoInspectionResultResponse(
            data=cached_result["data"], metadata=cached_result["metadata"]
        )

    raise HTTPException(
        status_code=404, detail="No result available for this repo inspection"
    )


@router.get("/list")
async def list_repo_inspections(
    repo: str = Query(..., description="Repository name"),
    branch: str = Query(..., description="Branch name"),
) -> List[RepoInspectionListItem]:
    """List all available repo inspections with their status."""
    items = []

    for inspection_type in REPO_INSPECTION_TYPES:
        # Check job status
        job_info = repo_job_manager.get_job_info(repo, branch, inspection_type.type)

        if job_info and job_info.status not in [
            RepoJobStatus.COMPLETED,
            RepoJobStatus.FAILED,
        ]:
            status = job_info.status.value
            last_computed = None
        else:
            # Check for cached result
            cached_result = await storage.get_repo_result(
                repo, branch, inspection_type.type
            )
            if cached_result:
                status = "completed"
                last_computed = cached_result.get("metadata", {}).get("computed_at")
            else:
                status = "idle"
                last_computed = None

        items.append(
            RepoInspectionListItem(
                type=inspection_type.type,
                name=inspection_type.name,
                description=inspection_type.description,
                status=status,
                last_computed=last_computed,
            )
        )

    return items


@router.get("/types")
async def get_repo_inspection_types() -> List[RepoInspectionType]:
    """Get all available repo inspection types."""
    return REPO_INSPECTION_TYPES


@router.delete("/result")
async def delete_repo_inspection_result(
    repo: str = Query(..., description="Repository name"),
    branch: str = Query(..., description="Branch name"),
    inspection_type: str = Query(..., description="Inspection type"),
):
    """Delete cached repo inspection result."""
    success = await storage.delete_repo_result(repo, branch, inspection_type)

    if success:
        return {"message": f"Deleted result for {repo}/{branch}:{inspection_type}"}
    else:
        raise HTTPException(
            status_code=500, detail="Failed to delete repo inspection result"
        )


@router.get("/dataset_summary")
async def get_dataset_summary(
    repo: str = Query(..., description="Repository name"),
    branch: str = Query(..., description="Branch name"),
) -> DatasetSummaryMeta:
    """Get dataset summary for a repo/branch (convenience endpoint)."""
    result = await get_repo_inspection_result(repo, branch, "dataset_summary")

    # Validate and return as DatasetSummaryMeta
    try:
        return DatasetSummaryMeta.model_validate(result.data)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to parse dataset summary: {e}"
        )
