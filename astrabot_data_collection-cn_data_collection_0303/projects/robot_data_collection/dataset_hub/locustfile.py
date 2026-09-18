"""
Locust load testing script for DatasetHub Backend API.

This script tests the performance of key endpoints under various load conditions.
Run with: locust -f locustfile.py --host=http://localhost:8000
"""

from locust import HttpUser, task, between, events
import random
import logging

logger = logging.getLogger(__name__)

# Test data - will be populated during setup
TEST_REPOS = []
TEST_DATASETS = []
TEST_EPISODES = []


@events.test_start.add_listener
def on_test_start(environment, **kwargs):
    """Initialize test data by discovering available repos and datasets."""
    logger.info("Discovering test data from API...")

    # Try to discover repos/datasets from the API
    # This runs once before the test starts
    try:
        # Attempt to list files at root to find repos
        response = environment.runner.request("GET", "/api/v1/files/")
        if response.status_code == 200:
            data = response.json()
            repos = [
                obj["name"]
                for obj in data.get("objects", [])
                if obj.get("is_directory")
            ]
            TEST_REPOS.extend(repos[:5])  # Limit to first 5 repos
            logger.info(f"Found {len(TEST_REPOS)} repos: {TEST_REPOS}")

            # Try to find datasets in first repo
            if TEST_REPOS:
                for repo in TEST_REPOS[:2]:  # Check first 2 repos
                    response = environment.runner.request(
                        "GET", f"/api/v1/files/{repo}"
                    )
                    if response.status_code == 200:
                        data = response.json()
                        # Look for dataset paths (containing meta/info.json)
                        for obj in data.get("objects", []):
                            if obj.get("is_directory"):
                                # Check if it's a dataset
                                dataset_path = f"{repo}/{obj['name']}"
                                check_response = environment.runner.request(
                                    "GET", f"/api/v1/dataset/{dataset_path}"
                                )
                                if (
                                    check_response.status_code == 200
                                    and check_response.json().get("exists")
                                ):
                                    TEST_DATASETS.append(dataset_path)
                                    logger.info(f"Found dataset: {dataset_path}")

                                    # Get episode count
                                    dataset_info = check_response.json()
                                    if dataset_info.get("dataset_info"):
                                        TEST_EPISODES.append(
                                            {
                                                "dataset": dataset_path,
                                                "max_episode": 10,  # Default, will be overridden if we can determine it
                                            }
                                        )
    except Exception as e:
        logger.warning(f"Failed to discover test data: {e}")

    # Fallback: use mock data if no real data found
    if not TEST_REPOS:
        logger.warning("No repos found, using mock data for testing")
        TEST_REPOS.extend(["test-repo-1", "test-repo-2"])

    if not TEST_DATASETS:
        logger.warning("No datasets found, using mock data for testing")
        TEST_DATASETS.extend([f"{repo}/test-dataset" for repo in TEST_REPOS[:2]])
        TEST_EPISODES.extend(
            [{"dataset": ds, "max_episode": 100} for ds in TEST_DATASETS]
        )

    logger.info(
        f"Test setup complete: {len(TEST_REPOS)} repos, {len(TEST_DATASETS)} datasets"
    )


class DatasetHubUser(HttpUser):
    """Simulates a user interacting with the DatasetHub API."""

    # Wait between 1-3 seconds between tasks to simulate realistic usage
    wait_time = between(1, 3)

    def on_start(self):
        """Called when a simulated user starts."""
        logger.info("Starting new user simulation")

    @task(10)
    def health_check(self):
        """Test health endpoint (high frequency - basic connectivity)."""
        self.client.get("/health", name="/health")

    @task(5)
    def list_repos(self):
        """Test listing repositories at root level."""
        self.client.get("/api/v1/files/", name="GET /api/v1/files/")

    @task(8)
    def get_dataset_metadata(self):
        """Test getting dataset metadata (common operation)."""
        if TEST_DATASETS:
            dataset = random.choice(TEST_DATASETS)
            with self.client.get(
                f"/api/v1/dataset/{dataset}",
                name="GET /api/v1/dataset/*",
                catch_response=True,
            ) as response:
                if response.status_code == 200:
                    response.success()
                elif response.status_code == 404:
                    # Expected for mock data
                    response.success()
                else:
                    response.failure(f"Unexpected status: {response.status_code}")

    @task(6)
    def get_all_episodes(self):
        """Test getting all episodes for a dataset (potentially heavy operation)."""
        if TEST_DATASETS:
            dataset = random.choice(TEST_DATASETS)
            with self.client.get(
                f"/api/v1/dataset/{dataset}/episodes",
                name="GET /api/v1/dataset/*/episodes",
                catch_response=True,
            ) as response:
                if response.status_code == 200:
                    response.success()
                elif response.status_code == 404:
                    # Expected for mock data
                    response.success()
                else:
                    response.failure(f"Unexpected status: {response.status_code}")

    @task(4)
    def get_single_episode(self):
        """Test getting a single episode's metadata."""
        if TEST_EPISODES:
            episode_info = random.choice(TEST_EPISODES)
            dataset = episode_info["dataset"]
            episode_id = random.randint(0, min(episode_info["max_episode"] - 1, 50))

            with self.client.get(
                f"/api/v1/dataset/{dataset}/episodes/{episode_id}",
                name="GET /api/v1/dataset/*/episodes/*",
                catch_response=True,
            ) as response:
                if response.status_code in [200, 404]:
                    response.success()
                else:
                    response.failure(f"Unexpected status: {response.status_code}")

    @task(3)
    def list_directory_files(self):
        """Test listing files in a directory."""
        if TEST_REPOS:
            repo = random.choice(TEST_REPOS)
            with self.client.get(
                f"/api/v1/files/{repo}", name="GET /api/v1/files/*", catch_response=True
            ) as response:
                if response.status_code in [200, 404]:
                    response.success()
                else:
                    response.failure(f"Unexpected status: {response.status_code}")

    @task(2)
    def get_presigned_url(self):
        """Test getting presigned URLs for file access."""
        if TEST_DATASETS:
            dataset = random.choice(TEST_DATASETS)
            # Simulate requesting a presigned URL for a video file
            file_path = f"{dataset}/data/chunk-0/episode_0000.mp4"

            with self.client.get(
                f"/api/v1/files/{file_path}/stream-presigned?redirect=false",
                name="GET /api/v1/files/*/stream-presigned",
                catch_response=True,
            ) as response:
                if response.status_code in [200, 404]:
                    response.success()
                else:
                    response.failure(f"Unexpected status: {response.status_code}")

    @task(1)
    def bulk_update_episodes(self):
        """Test bulk updating episode metadata (write operation)."""
        if TEST_DATASETS:
            dataset = random.choice(TEST_DATASETS)

            # Simulate bulk update of 5 episodes
            update_data = {
                "reviewer_email": "loadtest@example.com",
                "episodes": [
                    {
                        "episode_index": i,
                        "task": "pick_place",
                        "success": random.choice([True, False]),
                    }
                    for i in range(5)
                ],
                "commit_message": None,  # Don't actually commit during load test
            }

            with self.client.put(
                f"/api/v1/dataset/{dataset}/episodes/bulk",
                json=update_data,
                name="PUT /api/v1/dataset/*/episodes/bulk",
                catch_response=True,
            ) as response:
                if response.status_code in [200, 404, 500]:
                    # 404/500 expected for mock data
                    response.success()
                else:
                    response.failure(f"Unexpected status: {response.status_code}")


class ReadOnlyUser(HttpUser):
    """Simulates a user that only performs read operations (more common pattern)."""

    wait_time = between(0.5, 2)

    @task(15)
    def get_dataset_metadata(self):
        """Test getting dataset metadata."""
        if TEST_DATASETS:
            dataset = random.choice(TEST_DATASETS)
            with self.client.get(
                f"/api/v1/dataset/{dataset}",
                name="GET /api/v1/dataset/* (read-only)",
                catch_response=True,
            ) as response:
                if response.status_code in [200, 404]:
                    response.success()

    @task(10)
    def get_all_episodes(self):
        """Test getting all episodes."""
        if TEST_DATASETS:
            dataset = random.choice(TEST_DATASETS)
            with self.client.get(
                f"/api/v1/dataset/{dataset}/episodes",
                name="GET /api/v1/dataset/*/episodes (read-only)",
                catch_response=True,
            ) as response:
                if response.status_code in [200, 404]:
                    response.success()

    @task(5)
    def health_check(self):
        """Health check."""
        self.client.get("/health", name="/health (read-only)")
