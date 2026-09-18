# Data Label Backend

A FastAPI backend service for data labeling operations that provides RESTful API endpoints for managing datasets, episodes, and file operations with S3 storage integration.

## Features

- **Dataset Management**: List, retrieve, and manage datasets stored in S3
- **Episode Handling**: Get and update episode metadata and status
- **File Operations**: Stream files and list directories from S3 storage
- **S3 Integration**: Full support for AWS S3 and S3-compatible storage services
- **SSO Authentication**: Integrated Authentik OIDC/OAuth2 authentication
- **Vault Integration**: Secure credential management using HashiCorp Vault
- **Auto Documentation**: Built-in Swagger UI and ReDoc API documentation
- **CORS Support**: Configured for frontend integration
- **Distributed Tracing**: OpenTelemetry integration with Uptrace for real-time monitoring and performance analysis
- **Centralized Logging**: Application logs exported to Uptrace for unified observability

## Prerequisites

- **Tailscale**: Required for development environment to access shared Uptrace server
  - Install: `curl -fsSL https://tailscale.com/install.sh | sh`
  - Authenticate: `sudo tailscale up`
  - Verify connectivity: `ping uptrace.tail44e147.ts.net`

## API Endpoints

### Dataset Endpoints
- `GET /api/v1/datasets` - List all available datasets (with optional filtering)
- `GET /api/v1/dataset/{path:path}` - Get dataset information
- `GET /api/v1/dataset/{path:path}/episodes/{episode_id}` - Get episode status
- `PUT /api/v1/dataset/{path:path}/episodes/{episode_id}` - Update episode metadata

### File Endpoints
- `GET /api/v1/files/{path:path}` - List directory contents
- `GET /api/v1/files/{path:path}/stream` - Stream file contents

### System Endpoints
- `GET /` - Redirects to API documentation
- `GET /health` - Health check endpoint
- `GET /docs` - Swagger UI documentation
- `GET /redoc` - ReDoc documentation

## Requirements

- Python 3.10.13+ (< 3.11)
- FastAPI 0.104.0+
- uvicorn 0.24.0+
- boto3 1.34.0+ (for S3 integration)
- python-dotenv 1.0.0+

## Installation

### 1. Clone and Navigate to Project
```bash
cd /path/to/data_label_backend
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -e .
```

Alternatively, you can install using a package manager like uv:
```bash
uv sync
```

## Configuration

### Environment Variables

Copy the example environment file and configure your settings:

```bash
cp .env.example .env
```

Edit `.env` file with your configuration:

```bash
# Vault Configuration (REQUIRED)
VAULT_URL=https://vault.tail44e147.ts.net:8200
VAULT_TOKEN=your-vault-token-here
VAULT_SECRET_PATH=kv/digitalocean/object-storage/us-robot-dataset  # For S3 credentials
# VAULT_SSO_PATH=kv/DatasetHub  # For SSO credentials (defaults to kv/DatasetHub)

# Application URLs
BACKEND_URL=http://localhost:8000
FRONTEND_URL=http://localhost:3000

# S3 Configuration (credentials fetched from Vault)
S3_PATH_PREFIX=datasets/  # Optional: path prefix for organizing data
S3_DEBUG=false  # Set to true for debug logging
```

### Vault Configuration

The application fetches sensitive credentials from HashiCorp Vault for enhanced security.

#### S3 Credentials (at VAULT_SECRET_PATH)

Your Vault secret must contain:
```json
{
  "access_key_id": "your-s3-access-key",
  "secret_access_key": "your-s3-secret-key",
  "bucket_name": "your-data-label-bucket",
  "s3_endpoint": "https://s3.amazonaws.com"
}
```

#### SSO Credentials (at kv/DatasetHub)

Your Vault secret must contain:
```json
{
  "sso_client_id": "your-authentik-client-id",
  "sso_client_secret": "your-authentik-client-secret"
}
```

#### Uptrace Credentials (at kv/DatasetHub)

Your Vault secret must contain:
```json
{
  "UPTRACE_DSN": "http://token@uptrace.tail44e147.ts.net?grpc=4317"
}
```

**Note**: The Uptrace DSN contains authentication tokens and is stored in Vault for security rather than in environment variables.

### Configuration Parameters

| Parameter | Description | Default | Required |
|-----------|-------------|---------|----------|
| `VAULT_URL` | HashiCorp Vault server URL | None | ✅ |
| `VAULT_TOKEN` | Vault authentication token | None | ✅ |
| `VAULT_SECRET_PATH` | Path to S3 credentials in Vault | None | ✅ |
| `VAULT_SSO_PATH` | Path to SSO credentials in Vault | `kv/DatasetHub` | ❌ |
| `BACKEND_URL` | Backend API URL | `http://localhost:8000` | ✅ |
| `FRONTEND_URL` | Frontend application URL | `http://localhost:3000` | ✅ |
| `S3_PATH_PREFIX` | Path prefix for dataset organization | Empty | ❌ |
| `S3_DEBUG` | Enable debug logging for S3 operations | `false` | ❌ |

## Running the Application

### Method 1: Using the run script (Recommended)
```bash
python src/data_label_backend/run.py
```

### Method 2: Using main module
```bash
cd src/data_label_backend
python main.py
```

### Method 3: Using uvicorn directly
```bash
uvicorn data_label_backend.main:app --host 0.0.0.0 --port 8000 --reload
```

The server will start on `http://localhost:8000` by default.

## Development

### Project Structure
```
data_label_backend/
├── pyproject.toml          # Project configuration and dependencies
├── .env.example            # Environment configuration template
├── .env                    # Your local environment configuration
└── src/
    └── data_label_backend/
        ├── __init__.py
        ├── main.py         # FastAPI application entry point
        ├── run.py          # Alternative run script
        ├── config.py       # Configuration management
        ├── models.py       # Pydantic models for API
        ├── routers.py      # API route definitions
        └── storage.py      # S3 storage abstraction
```

### API Documentation

Once the server is running, you can access the interactive API documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### Development Mode

The application runs with auto-reload enabled by default, so changes to the code will automatically restart the server during development.

## Usage Examples

### List Available Datasets
```bash
curl http://localhost:8000/api/v1/datasets
```

### Get Dataset Information
```bash
curl http://localhost:8000/api/v1/dataset/path/to/your/dataset
```

### Get Episode Status
```bash
curl http://localhost:8000/api/v1/dataset/path/to/dataset/episodes/0
```

### Update Episode Metadata
```bash
curl -X PUT http://localhost:8000/api/v1/dataset/path/to/dataset/episodes/0 \
  -H "Content-Type: application/json" \
  -d '{"status": "completed", "progress": 100}'
```

### Stream a File
```bash
curl http://localhost:8000/api/v1/files/path/to/file.mp4
```

### List Directory Contents
```bash
curl http://localhost:8000/api/v1/files/path/to/directory?recursive=true
```

## Health Check

Check if the service is running:
```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "message": "Data Label Backend is running"
}
```

## Troubleshooting

### Common Issues

1. **S3 Connection Errors**
   - Verify your AWS credentials in `.env`
   - Check that the S3 bucket exists and you have proper permissions
   - Ensure the AWS region is correct

2. **Module Import Errors**
   - Make sure you've installed the package: `pip install -e .`
   - Verify you're in the correct virtual environment

3. **Port Already in Use**
   - Change the port in the run scripts or use a different port:
     ```bash
     uvicorn data_label_backend.main:app --port 8001
     ```

### Debug Mode

Enable S3 debug logging by setting `S3_DEBUG=true` in your `.env` file for detailed S3 operation logs.

## Contributing

When contributing to this project:

1. Follow the existing code style and patterns
2. Add appropriate error handling for new endpoints
3. Update the API documentation if you add new endpoints
4. Test your changes with various dataset configurations

## License

This project is part of the model_runtime system for data labeling operations.
