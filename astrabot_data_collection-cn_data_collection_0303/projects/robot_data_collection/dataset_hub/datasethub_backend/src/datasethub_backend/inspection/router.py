"""API routes for inspection functionality."""

from fastapi import APIRouter, Query, HTTPException
from typing import Optional, List
from pydantic import BaseModel
from urllib.parse import unquote

from .job_manager import job_manager, JobStatus
from .storage import InspectionStorage
from .first_frame_variance import compute_first_frame_variance
from .performance_analysis import compute_performance_analysis


router = APIRouter(prefix="/api/inspection", tags=["inspection"])

# Storage instance
storage = InspectionStorage()


class ComputeRequest(BaseModel):
    """Request model for starting inspection computation."""

    dataset_path: str
    inspection_type: str
    force_recompute: bool = False


class InspectionType(BaseModel):
    """Model for inspection type information."""

    type: str
    name: str
    description: str


class InspectionStatusResponse(BaseModel):
    """Response model for inspection status."""

    status: str
    progress: Optional[float] = None
    message: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    elapsed_seconds: Optional[float] = None


class InspectionListItem(BaseModel):
    """Item in inspection list response."""

    type: str
    name: str
    description: str
    status: str
    progress: Optional[float] = None
    last_computed: Optional[str] = None


# Available inspection types
INSPECTION_TYPES = [
    InspectionType(
        type="first_frame_variance",
        name="First Frame Variance",
        description="Analyze visual consistency across episode starts for each camera view",
    ),
    InspectionType(
        type="performance_analysis",
        name="Performance Analysis",
        description="Analyze episode and skill execution quality grouped by model name",
    ),
]

# Register inspection handlers
job_manager.register_inspection("first_frame_variance", compute_first_frame_variance)
job_manager.register_inspection("performance_analysis", compute_performance_analysis)


@router.post("/compute")
async def compute_inspection(request: ComputeRequest):
    """Start or get status of inspection computation."""
    # Validate inspection type
    valid_types = [t.type for t in INSPECTION_TYPES]
    if request.inspection_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid inspection type: {request.inspection_type}",
        )

    # Decode the dataset path to handle URL-encoded characters
    decoded_path = unquote(request.dataset_path)

    # Start or get inspection status
    result = job_manager.start_inspection(
        dataset_path=decoded_path,
        inspection_type=request.inspection_type,
        force=request.force_recompute,
    )

    return result


@router.get("/status")
async def get_inspection_status(
    dataset_path: str = Query(..., description="Dataset path"),
    inspection_type: str = Query(..., description="Inspection type"),
) -> InspectionStatusResponse:
    """Get status of an inspection job."""
    # Decode the dataset path to handle URL-encoded characters
    decoded_path = unquote(dataset_path)

    job_info = job_manager.get_job_info(decoded_path, inspection_type)

    if not job_info:
        # Check if there's a cached result
        cached_result = await storage.get_result(decoded_path, inspection_type)
        if cached_result:
            return InspectionStatusResponse(
                status="completed",
                progress=100,
                message="Cached result available",
                completed_at=cached_result.get("metadata", {}).get("computed_at"),
            )
        return InspectionStatusResponse(
            status="idle", message="No inspection running or cached"
        )

    return InspectionStatusResponse(
        status=job_info.status.value,
        progress=job_info.progress,
        message=job_info.message,
        error=job_info.error,
        started_at=job_info.started_at.isoformat() if job_info.started_at else None,
        completed_at=job_info.completed_at.isoformat()
        if job_info.completed_at
        else None,
        elapsed_seconds=job_info.elapsed_seconds,
    )


@router.get("/result")
async def get_inspection_result(
    dataset_path: str = Query(..., description="Dataset path"),
    inspection_type: str = Query(..., description="Inspection type"),
):
    """Get result of completed inspection."""
    # Decode the dataset path to handle URL-encoded characters
    decoded_path = unquote(dataset_path)

    # First check if job has result in memory
    job_info = job_manager.get_job_info(decoded_path, inspection_type)

    if job_info and job_info.status == JobStatus.COMPLETED and job_info.result:
        # Save to storage if not already saved
        await storage.save_result(
            dataset_path=decoded_path,
            inspection_type=inspection_type,
            result=job_info.result,
            computation_time=job_info.elapsed_seconds,
        )
        # Extract episodes processed from result or metadata
        episodes_processed = 0
        if job_info.result:
            # Check for stored metadata
            if "_episodes_processed" in job_info.result:
                episodes_processed = job_info.result["_episodes_processed"]
            # Check for summary field (first_frame_variance)
            elif "summary" in job_info.result:
                episodes_processed = job_info.result["summary"].get(
                    "total_episodes_requested", 0
                )
            # Fallback to total_episodes
            else:
                episodes_processed = job_info.result.get("total_episodes", 0)

        return {
            "data": job_info.result,
            "metadata": {
                "computed_at": job_info.completed_at.isoformat()
                if job_info.completed_at
                else None,
                "computation_time": job_info.elapsed_seconds,
                "episodes_processed": episodes_processed,
            },
        }

    # Check storage for cached result
    cached_result = await storage.get_result(decoded_path, inspection_type)
    if cached_result:
        return cached_result

    raise HTTPException(
        status_code=404, detail="No result available for this inspection"
    )


@router.get("/list")
async def list_inspections(
    dataset_path: str = Query(..., description="Dataset path"),
) -> List[InspectionListItem]:
    """List all available inspections for a dataset with their status."""
    # Decode the dataset path to handle URL-encoded characters
    decoded_path = unquote(dataset_path)

    items = []

    for inspection_type in INSPECTION_TYPES:
        # Check job status
        job_info = job_manager.get_job_info(decoded_path, inspection_type.type)

        if job_info:
            status = job_info.status.value
            progress = (
                job_info.progress if job_info.status == JobStatus.RUNNING else None
            )
            last_computed = (
                job_info.completed_at.isoformat() if job_info.completed_at else None
            )
        else:
            # Check for cached result
            cached_result = await storage.get_result(decoded_path, inspection_type.type)
            if cached_result:
                status = "completed"
                progress = None
                last_computed = cached_result.get("metadata", {}).get("computed_at")
            else:
                status = "idle"
                progress = None
                last_computed = None

        items.append(
            InspectionListItem(
                type=inspection_type.type,
                name=inspection_type.name,
                description=inspection_type.description,
                status=status,
                progress=progress,
                last_computed=last_computed,
            )
        )

    return items


@router.get("/types")
async def get_inspection_types() -> List[InspectionType]:
    """Get all available inspection types."""
    return INSPECTION_TYPES
