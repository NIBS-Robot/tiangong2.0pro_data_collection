#!/usr/bin/env python3
"""
Run the FastAPI application with uvicorn.

For single-instance development:
    python -m datasethub_backend.run

For multi-instance deployment (multiple workers sharing the same port):
    python -m datasethub_backend.run --workers 4

For production with multiple workers:
    python -m datasethub_backend.run --workers 4 --no-reload
"""

import uvicorn
import sys
import os


def parse_args():
    """Parse command line arguments."""
    workers = 1
    port = int(os.getenv("PORT", 8000))
    reload = True

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--workers":
            if i + 1 >= len(args):
                print("Error: --workers requires a value")
                sys.exit(1)
            try:
                workers = int(args[i + 1])
                if workers < 1:
                    print("Error: workers must be >= 1")
                    sys.exit(1)
                i += 2
            except ValueError:
                print(f"Error: Invalid workers value: {args[i + 1]}")
                sys.exit(1)
        elif arg == "--port":
            if i + 1 >= len(args):
                print("Error: --port requires a value")
                sys.exit(1)
            try:
                port = int(args[i + 1])
                i += 2
            except ValueError:
                print(f"Error: Invalid port value: {args[i + 1]}")
                sys.exit(1)
        elif arg == "--reload":
            reload = True
            i += 1
        elif arg == "--no-reload":
            reload = False
            i += 1
        else:
            print(f"Unknown argument: {arg}")
            print("\nUsage: python -m datasethub_backend.run [OPTIONS]")
            print("Options:")
            print("  --workers N     Number of worker processes (default: 1)")
            print("  --port N        Port to listen on (default: 8000)")
            print("  --reload        Enable auto-reload (default, dev only)")
            print("  --no-reload     Disable auto-reload (production)")
            sys.exit(1)

    return workers, port, reload


if __name__ == "__main__":
    workers, port, reload = parse_args()

    # Print startup info
    print("=" * 80)
    print("DatasetHub Backend - Multi-Instance Ready")
    print("=" * 80)
    print(f"Workers:  {workers}")
    print(f"Port:     {port}")
    print(f"Reload:   {reload}")
    print(f"URL:      http://0.0.0.0:{port}")
    print(f"Docs:     http://0.0.0.0:{port}/docs")

    if workers > 1:
        print(f"\n✓ Running with {workers} workers (multi-instance mode)")
        print("  - Workers share the same port and distribute load automatically")
        print("  - All workers share Redis for job state")
        print("  - All workers share JWT secret from Vault/environment")
        if reload:
            print(
                "\n⚠️  Warning: --reload with multiple workers has limited functionality"
            )
            print("   Consider using --no-reload for production")
    else:
        print("\nRunning in single-instance mode")
        print("For multi-instance deployment, use: --workers 4")

    print("=" * 80)
    print()

    uvicorn.run(
        "datasethub_backend.main:app",
        host="0.0.0.0",
        port=port,
        reload=reload,
        workers=workers,
        log_level="info",
    )
