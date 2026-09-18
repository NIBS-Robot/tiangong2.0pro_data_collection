# Makefile for DatasetHub Docker operations

.PHONY: help build up down restart logs clean dev prod

# Default target
help:
	@echo "DatasetHub Docker Management"
	@echo "============================"
	@echo "Available commands:"
	@echo "  make build        - Build Docker images"
	@echo "  make up           - Start services in development mode"
	@echo "  make down         - Stop and remove containers"
	@echo "  make restart      - Restart all services"
	@echo "  make logs         - Show logs from all services"
	@echo "  make logs-backend - Show backend logs"
	@echo "  make logs-frontend- Show frontend logs"
	@echo "  make clean        - Remove containers, volumes, and images"
	@echo "  make dev          - Build and start in development mode"
	@echo "  make prod         - Build and start in production mode"
	@echo "  make shell-backend- Open shell in backend container"
	@echo "  make shell-frontend- Open shell in frontend container"

# Build Docker images
build:
	docker-compose build --no-cache

build-backend:
	docker-compose build --no-cache backend

build-frontend:
	docker-compose build --no-cache frontend

# Start services
up:
	docker-compose up -d

up-verbose:
	docker-compose up

# Stop services
down:
	docker-compose down

down-volumes:
	docker-compose down -v

# Restart services
restart:
	docker-compose restart

restart-backend:
	docker-compose restart backend

restart-frontend:
	docker-compose restart frontend

# View logs
logs:
	docker-compose logs -f

logs-backend:
	docker-compose logs -f backend

logs-frontend:
	docker-compose logs -f frontend

# Clean up
clean:
	docker-compose down -v
	docker rmi datasethub-backend datasethub-frontend 2>/dev/null || true

clean-all:
	docker-compose down -v
	docker system prune -af --volumes

# Development workflow
dev: build
	docker-compose up

dev-rebuild:
	docker-compose down
	docker-compose build --no-cache
	docker-compose up

# Production workflow
prod:
	docker-compose -f docker-compose.prod.yml build --no-cache
	docker-compose -f docker-compose.prod.yml up -d

prod-down:
	docker-compose -f docker-compose.prod.yml down

prod-logs:
	docker-compose -f docker-compose.prod.yml logs -f

# Shell access
shell-backend:
	docker-compose exec backend /bin/bash

shell-frontend:
	docker-compose exec frontend /bin/sh

# Health check
health:
	@echo "Checking backend health..."
	@curl -f http://localhost:8000/health || echo "Backend is not healthy"
	@echo "\nChecking frontend health..."
	@curl -f http://localhost:3000 || echo "Frontend is not healthy"

# Database operations
db-shell:
	docker-compose exec backend python -c "from src.data_viz_backend.database import engine; from sqlalchemy import text; conn = engine.connect(); print('SQLite shell ready')"

# Environment setup
env-setup:
	@if [ ! -f .env ]; then \
		cp .env.docker.example .env; \
		echo "Created .env file from .env.docker.example"; \
		echo "Please update .env with your actual values"; \
	else \
		echo ".env file already exists"; \
	fi
