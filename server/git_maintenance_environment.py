"""In-memory simulation of issue tracking, branches, commits, and pull request review."""

from __future__ import annotations

import copy
from typing import Any
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import EnvironmentMetadata

from git_maintenance.models import (
    GitMaintenanceAction,
    GitMaintenanceObservation,
    GitMaintenanceState,
)


EASY_EXPECTED_BUG_OPEN_IDS = [1, 3]

MEDIUM_BRANCH = "fix/readme-update"
MEDIUM_FILE = "docs/README.md"
MEDIUM_SNIPPET = "Maintained by OpenEnv."
MEDIUM_COMMIT_SUBSTR_A = "docs:"
MEDIUM_COMMIT_SUBSTR_B = "README"

HARD_PR = 7
HARD_FILE = "src/config.py"
HARD_ERROR_LINE = 4


def _issue(
    num: int, title: str, state: str, labels: list[str]
) -> dict[str, Any]:
    return {
        "number": num,
        "title": title,
        "state": state,
        "labels": labels,
    }


class GitMaintenanceEnvironment(
    Environment[GitMaintenanceAction, GitMaintenanceObservation, GitMaintenanceState]
):
    """Simulates repository maintenance: issues, git branches/commits, and PR review."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self) -> None:
        super().__init__()
        self._task_id: str = "easy"
        self._instruction: str = ""
        self._issues: list[dict[str, Any]] = []
        self._branches: dict[str, dict[str, str]] = {}
        self._current_branch: str = "main"
        self._commits: dict[str, list[dict[str, Any]]] = {}
        self._pulls: list[dict[str, Any]] = []
        self._review_comments: list[dict[str, Any]] = []
        self._submitted: bool = False
        self._listed_correct_filter: bool = False
        self._opened_pr_view: bool = False
        self._state = GitMaintenanceState(
            episode_id=str(uuid4()),
            step_count=0,
            task_id="easy",
            current_branch="main",
            last_commit_message=None,
            submitted=False,
        )

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="GitMaintenanceEnvironment",
            description=(
                "Simulated GitHub-style workflows: triage labeled issues, branch/file/commit "
                "maintenance, and pull request code review comments."
            ),
            version="1.0.0",
        )

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        **kwargs: Any,
    ) -> GitMaintenanceObservation:
        self._reset_rubric()
        self._task_id = str(kwargs.get("task", "easy")).lower()
        if self._task_id not in ("easy", "medium", "hard"):
            self._task_id = "easy"

        self._issues = []
        self._branches = {"main": {}}
        self._current_branch = "main"
        self._commits = {"main": []}
        self._pulls = []
        self._review_comments = []
        self._submitted = False
        self._listed_correct_filter = False
        self._opened_pr_view = False

        eid = episode_id or str(uuid4())
        self._state = GitMaintenanceState(
            episode_id=eid,
            step_count=0,
            task_id=self._task_id,
            current_branch="main",
            last_commit_message=None,
            submitted=False,
        )

        if self._task_id == "easy":
            self._issues = [
                _issue(1, "Null ref in auth", "open", ["bug", "triage"]),
                _issue(2, "Dark mode", "open", ["feature"]),
                _issue(3, "Leak in worker", "open", ["bug"]),
                _issue(4, "Old crash", "closed", ["bug"]),
            ]
            self._instruction = (
                "Find all issues that are open AND labeled 'bug'. "
                "When ready, call submit with issue_ids set to the matching issue numbers."
            )
        elif self._task_id == "medium":
            self._branches["main"][MEDIUM_FILE] = "# Project\n\nBaseline readme.\n"
            self._instruction = (
                f"Create branch '{MEDIUM_BRANCH}' from main, edit '{MEDIUM_FILE}' to include "
                f"the exact line containing '{MEDIUM_SNIPPET}', then commit with a message that "
                f"includes '{MEDIUM_COMMIT_SUBSTR_A}' and '{MEDIUM_COMMIT_SUBSTR_B}'. "
                "Call submit when finished."
            )
        else:
            bad_file = (
                "# config\n"
                "import os\n"
                "\n"
                "def load(:  # syntax error: missing parameter name\n"
                "    return {}\n"
            )
            self._pulls = [
                {
                    "number": HARD_PR,
                    "title": "Add parser config",
                    "head": "feature/parser",
                    "base": "main",
                    "files": {HARD_FILE: bad_file},
                }
            ]
            self._instruction = (
                f"Perform code review on pull request #{HARD_PR}. The file '{HARD_FILE}' "
                f"contains a Python syntax error. Leave an inline review comment on line {HARD_ERROR_LINE} "
                "that explains the syntax problem and how to fix it. Call submit when done."
            )

        return GitMaintenanceObservation(
            task_id=self._task_id,
            instruction=self._instruction,
            feedback="Environment ready.",
            last_action_error=None,
            data={"task": self._task_id},
            done=False,
            reward=0.0,
        )

    def step(
        self,
        action: GitMaintenanceAction,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> GitMaintenanceObservation:
        self._state.step_count += 1

        err: str | None = None
        reward = 0.0
        feedback = ""
        data: dict[str, Any] = {}
        done = False

        cmd = (action.command or "").strip().lower()

        if self._submitted:
            err = "Episode already finished; reset required."
            reward = -0.05
        elif cmd == "list_issues":
            reward, feedback, data, err = self._do_list_issues(action)
        elif cmd == "create_branch":
            reward, feedback, data, err = self._do_create_branch(action)
        elif cmd == "write_file":
            reward, feedback, data, err = self._do_write_file(action)
        elif cmd == "commit":
            reward, feedback, data, err = self._do_commit(action)
        elif cmd == "get_pull_request":
            reward, feedback, data, err = self._do_get_pull_request(action)
        elif cmd == "get_pull_request_file":
            reward, feedback, data, err = self._do_get_pull_request_file(action)
        elif cmd == "add_review_comment":
            reward, feedback, data, err = self._do_add_review_comment(action)
        elif cmd == "submit":
            reward, feedback, done, data, err = self._do_submit(action)
        else:
            err = f"Unknown command: {action.command!r}"
            reward = -0.05

        self._state.submitted = self._submitted
        self._state.current_branch = self._current_branch
        if self._current_branch in self._commits and self._commits[self._current_branch]:
            self._state.last_commit_message = self._commits[self._current_branch][-1].get(
                "message"
            )

        return GitMaintenanceObservation(
            task_id=self._task_id,
            instruction=self._instruction,
            feedback=feedback,
            last_action_error=err,
            data=data,
            done=done,
            reward=reward,
            metadata={"command": action.command},
        )

    @property
    def state(self) -> GitMaintenanceState:
        self._state.task_id = self._task_id
        self._state.submitted = self._submitted
        self._state.current_branch = self._current_branch
        return self._state

    # --- command handlers ---

    def _do_list_issues(
        self, action: GitMaintenanceAction
    ) -> tuple[float, str, dict[str, Any], str | None]:
        labels = action.labels or []
        issue_state = (action.issue_state or "open").lower()
        out: list[dict[str, Any]] = []
        for issue in self._issues:
            if issue_state != "all" and issue["state"] != issue_state:
                continue
            if labels:
                if not set(labels).issubset(set(issue["labels"])):
                    continue
            out.append(issue)

        reward = 0.05
        if self._task_id == "easy":
            if "bug" in labels and issue_state == "open":
                self._listed_correct_filter = True
                reward = 0.15
        feedback = f"Found {len(out)} issue(s)."
        return reward, feedback, {"issues": out}, None

    def _do_create_branch(
        self, action: GitMaintenanceAction
    ) -> tuple[float, str, dict[str, Any], str | None]:
        if not action.branch_name:
            return 0.0, "", {}, "create_branch requires branch_name"
        name = action.branch_name.strip()
        base = (action.from_branch or "main").strip()
        if base not in self._branches:
            return -0.02, "", {}, f"Unknown base branch: {base}"
        if name in self._branches:
            return -0.02, "", {}, f"Branch already exists: {name}"
        self._branches[name] = copy.deepcopy(self._branches[base])
        self._commits.setdefault(name, [])
        self._current_branch = name
        reward = 0.1
        if self._task_id == "medium" and name == MEDIUM_BRANCH:
            reward = 0.2
        return reward, f"Created and checked out branch '{name}' from '{base}'.", {
            "branch": name
        }, None

    def _do_write_file(
        self, action: GitMaintenanceAction
    ) -> tuple[float, str, dict[str, Any], str | None]:
        if not action.path or action.content is None:
            return 0.0, "", {}, "write_file requires path and content"
        path = action.path.strip()
        self._branches[self._current_branch][path] = action.content
        reward = 0.08
        if (
            self._task_id == "medium"
            and self._current_branch == MEDIUM_BRANCH
            and path == MEDIUM_FILE
            and MEDIUM_SNIPPET in action.content
        ):
            reward = 0.25
        return reward, f"Wrote {path} ({len(action.content)} bytes).", {"path": path}, None

    def _do_commit(
        self, action: GitMaintenanceAction
    ) -> tuple[float, str, dict[str, Any], str | None]:
        if not action.commit_message:
            return 0.0, "", {}, "commit requires commit_message"
        msg = action.commit_message.strip()
        snap = copy.deepcopy(self._branches[self._current_branch])
        self._commits.setdefault(self._current_branch, []).append(
            {"message": msg, "files": snap}
        )
        reward = 0.07
        if self._task_id == "medium" and self._current_branch == MEDIUM_BRANCH:
            if MEDIUM_COMMIT_SUBSTR_A in msg and MEDIUM_COMMIT_SUBSTR_B in msg:
                reward = 0.2
        return reward, f"Committed on '{self._current_branch}': {msg}", {"message": msg}, None

    def _find_pull(self, num: int) -> dict[str, Any] | None:
        for p in self._pulls:
            if p["number"] == num:
                return p
        return None

    def _do_get_pull_request(
        self, action: GitMaintenanceAction
    ) -> tuple[float, str, dict[str, Any], str | None]:
        if action.pull_number is None:
            return 0.0, "", {}, "get_pull_request requires pull_number"
        pr = self._find_pull(action.pull_number)
        if not pr:
            return -0.02, "", {}, f"No pull request #{action.pull_number}"
        self._opened_pr_view = True
        reward = 0.08
        if self._task_id == "hard" and action.pull_number == HARD_PR:
            reward = 0.15
        meta = {k: v for k, v in pr.items() if k != "files"}
        meta["files"] = list(pr.get("files", {}).keys())
        return reward, f"Pull request #{pr['number']}: {pr['title']}", {"pull_request": meta}, None

    def _do_get_pull_request_file(
        self, action: GitMaintenanceAction
    ) -> tuple[float, str, dict[str, Any], str | None]:
        if action.pull_number is None or not action.path:
            return 0.0, "", {}, "get_pull_request_file requires pull_number and path"
        pr = self._find_pull(action.pull_number)
        if not pr:
            return -0.02, "", {}, f"No pull request #{action.pull_number}"
        files = pr.get("files", {})
        if action.path not in files:
            return -0.02, "", {}, f"File not in PR: {action.path}"
        reward = 0.1
        if self._task_id == "hard" and action.pull_number == HARD_PR and action.path == HARD_FILE:
            reward = 0.2
        content = files[action.path]
        return (
            reward,
            f"Content of {action.path} in PR #{action.pull_number}",
            {"file_content": content, "path": action.path},
            None,
        )

    def _do_add_review_comment(
        self, action: GitMaintenanceAction
    ) -> tuple[float, str, dict[str, Any], str | None]:
        if (
            action.pull_number is None
            or not action.path
            or action.line_number is None
            or not action.comment_body
        ):
            return (
                0.0,
                "",
                {},
                "add_review_comment requires pull_number, path, line_number, comment_body",
            )
        rec = {
            "pull_number": action.pull_number,
            "path": action.path.strip(),
            "line_number": action.line_number,
            "body": action.comment_body.strip(),
        }
        self._review_comments.append(rec)
        reward = 0.05
        if self._task_id == "hard" and action.pull_number == HARD_PR and action.path == HARD_FILE:
            if action.line_number == HARD_ERROR_LINE:
                reward += 0.25
            body_l = action.comment_body.lower()
            if "syntax" in body_l or "invalid" in body_l or "parameter" in body_l:
                reward += 0.2
        feedback = "Review comment recorded."
        return reward, feedback, {"comment": rec}, None

    def _score_easy(self, action: GitMaintenanceAction) -> float:
        got = sorted(action.issue_ids or [])
        if got == EASY_EXPECTED_BUG_OPEN_IDS:
            return 1.0
        exp = set(EASY_EXPECTED_BUG_OPEN_IDS)
        s = set(got)
        if not s:
            return 0.15 if self._listed_correct_filter else 0.0
        inter = len(exp & s)
        union = len(exp | s)
        return max(0.0, inter / union) * (0.5 if not self._listed_correct_filter else 0.85)

    def _score_medium(self) -> float:
        score = 0.0
        if MEDIUM_BRANCH in self._branches:
            score += 0.33
        text = self._branches.get(MEDIUM_BRANCH, {}).get(MEDIUM_FILE, "")
        if MEDIUM_SNIPPET in text:
            score += 0.33
        commits = self._commits.get(MEDIUM_BRANCH, [])
        ok_commit = False
        for c in commits:
            m = c.get("message", "")
            if MEDIUM_COMMIT_SUBSTR_A in m and MEDIUM_COMMIT_SUBSTR_B in m:
                ok_commit = True
                break
        if ok_commit:
            score += 0.34
        return min(score, 1.0)

    def _score_hard(self) -> float:
        score = 0.0
        for c in self._review_comments:
            if c["pull_number"] != HARD_PR or c["path"] != HARD_FILE:
                continue
            if c["line_number"] == HARD_ERROR_LINE:
                score += 0.55
            bl = c["body"].lower()
            if "syntax" in bl or "invalid" in bl or "parameter" in bl:
                score += 0.45
            break
        if self._opened_pr_view and score < 0.15:
            score += 0.05
        return min(score, 1.0)

    def _do_submit(
        self, action: GitMaintenanceAction
    ) -> tuple[float, str, bool, dict[str, Any], str | None]:
        self._submitted = True
        if self._task_id == "easy":
            final = self._score_easy(action)
        elif self._task_id == "medium":
            final = self._score_medium()
        else:
            final = self._score_hard()
        self._state.submitted = True
        return (
            final,
            f"Episode complete. Final score={final:.2f}",
            True,
            {"score": final, "task_id": self._task_id},
            None,
        )
