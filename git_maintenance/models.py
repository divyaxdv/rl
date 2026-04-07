"""Typed Action, Observation, and State models for the Git maintenance environment."""

from __future__ import annotations

from typing import Any

from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field


class GitMaintenanceAction(Action):
    """Structured command for simulated GitHub / git workflows."""

    command: str = Field(
        ...,
        description=(
            "Command name: list_issues | create_branch | write_file | commit | "
            "get_pull_request | get_pull_request_file | add_review_comment | submit"
        ),
    )
    labels: list[str] | None = Field(
        default=None, description="Filter issues by labels (e.g. ['bug'])"
    )
    issue_state: str | None = Field(
        default=None,
        description="Filter issues: open | closed | all (default: open for list_issues)",
    )
    branch_name: str | None = Field(default=None, description="Name for create_branch")
    from_branch: str | None = Field(
        default=None, description="Base branch when creating a new branch"
    )
    path: str | None = Field(default=None, description="Repo-relative file path")
    content: str | None = Field(default=None, description="Full file content for write_file")
    commit_message: str | None = Field(default=None, description="Commit message")
    pull_number: int | None = Field(default=None, description="Pull request number")
    line_number: int | None = Field(
        default=None, description="1-based line number for inline review comments"
    )
    comment_body: str | None = Field(default=None, description="Pull request review comment text")
    issue_ids: list[int] | None = Field(
        default=None,
        description="For submit on easy task: issue numbers identified as open bugs",
    )


class GitMaintenanceObservation(Observation):
    """Observation with natural-language feedback plus optional structured payload."""

    task_id: str = Field(..., description="easy | medium | hard")
    instruction: str = Field(..., description="Task instructions for the agent")
    feedback: str = Field(default="", description="Result or hint from the last command")
    last_action_error: str | None = Field(
        default=None,
        description="Validation or execution error for the last action, if any",
    )
    data: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured payload (issues, pull_request, file_content, etc.)",
    )


class GitMaintenanceState(State):
    """Server-visible state beyond episode_id / step_count."""

    task_id: str = Field(default="easy", description="Active benchmark task")
    current_branch: str = Field(default="main", description="Checked-out branch name")
    last_commit_message: str | None = Field(
        default=None, description="Message of the last commit on the current branch"
    )
    submitted: bool = Field(default=False, description="Whether the agent called submit")
