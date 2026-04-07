"""FastAPI server exposing the Git maintenance environment over HTTP/WebSocket.

Run main() to start the server (see project [project.scripts] entry point).
"""

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required. Install dependencies with: uv sync"
    ) from e

from git_maintenance.models import GitMaintenanceAction, GitMaintenanceObservation

from .git_maintenance_environment import GitMaintenanceEnvironment

app = create_app(
    GitMaintenanceEnvironment,
    GitMaintenanceAction,
    GitMaintenanceObservation,
    env_name="git_maintenance",
    max_concurrent_envs=1,
)


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(port=args.port)
