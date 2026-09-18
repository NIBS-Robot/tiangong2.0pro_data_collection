# Backend Dockerfile
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy application files
# Note: Build context must be set to /home/cc/codes/code/projects
# Build command: docker build -f robot_data_collection/dataset_hub/datasethub_backend/Dockerfile .
COPY robot_data_collection/dataset_hub/datasethub_backend/pyproject.toml robot_data_collection/dataset_hub/datasethub_backend/README.md ./

# Install application dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e .

# Copy application code
COPY robot_data_collection/dataset_hub/datasethub_backend/src ./src

# Create data directory for SQLite database
RUN mkdir -p /app/data

# Create non-root user and ensure they own all app files
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 8000

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1

# Run the application
CMD ["uvicorn", "src.datasethub_backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
