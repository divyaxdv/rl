"""WebSocket client for the Git maintenance environment."""

from typing import Any, Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from .models import GitMaintenanceAction, GitMaintenanceObservation, GitMaintenanceState


class GitMaintenanceEnv(
    EnvClient[GitMaintenanceAction, GitMaintenanceObservation, GitMaintenanceState]
):
    """Client for GitMaintenanceEnvironment (local server or Docker)."""

    def _step_payload(self, action: GitMaintenanceAction) -> Dict[str, Any]:
        return action.model_dump()

    def _parse_result(
        self, payload: Dict[str, Any]
    ) -> StepResult[GitMaintenanceObservation]:
        obs_data = payload.get("observation", {})
        observation = GitMaintenanceObservation(
            task_id=obs_data.get("task_id", "easy"),
            instruction=obs_data.get("instruction", ""),
            feedback=obs_data.get("feedback", ""),
            last_action_error=obs_data.get("last_action_error"),
            data=obs_data.get("data") or {},
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict[str, Any]) -> GitMaintenanceState:
        return GitMaintenanceState(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
            task_id=payload.get("task_id", "easy"),
            current_branch=payload.get("current_branch", "main"),
            last_commit_message=payload.get("last_commit_message"),
            submitted=payload.get("submitted", False),
        )
