"""In-process golden-path checks for all three benchmark tasks (no server, no LLM)."""

from git_maintenance.models import GitMaintenanceAction
from server.git_maintenance_environment import GitMaintenanceEnvironment


def test_easy_submit_perfect_score():
    env = GitMaintenanceEnvironment()
    env.reset(task="easy")
    env.step(
        GitMaintenanceAction(
            command="list_issues", labels=["bug"], issue_state="open"
        )
    )
    out = env.step(GitMaintenanceAction(command="submit", issue_ids=[1, 3]))
    assert out.done
    assert out.data["score"] == 1.0


def test_medium_full_workflow_score():
    env = GitMaintenanceEnvironment()
    env.reset(task="medium")
    env.step(
        GitMaintenanceAction(
            command="create_branch",
            branch_name="fix/readme-update",
            from_branch="main",
        )
    )
    env.step(
        GitMaintenanceAction(
            command="write_file",
            path="docs/README.md",
            content="# Project\n\nBaseline readme.\nMaintained by OpenEnv.\n",
        )
    )
    env.step(
        GitMaintenanceAction(
            command="commit",
            commit_message="docs: update README maintenance note",
        )
    )
    out = env.step(GitMaintenanceAction(command="submit"))
    assert out.done
    assert out.data["score"] == 1.0


def test_hard_pr_review_score():
    env = GitMaintenanceEnvironment()
    env.reset(task="hard")
    env.step(GitMaintenanceAction(command="get_pull_request", pull_number=7))
    env.step(
        GitMaintenanceAction(
            command="add_review_comment",
            pull_number=7,
            path="src/config.py",
            line_number=4,
            comment_body=(
                "SyntaxError: invalid syntax on `def load(` — add a parameter name "
                "before the colon."
            ),
        )
    )
    out = env.step(GitMaintenanceAction(command="submit"))
    assert out.done
    assert out.data["score"] == 1.0


def test_unknown_command_returns_error_observation():
    env = GitMaintenanceEnvironment()
    env.reset(task="easy")
    out = env.step(GitMaintenanceAction(command="nope"))
    assert out.last_action_error is not None
    assert "Unknown command" in out.last_action_error
