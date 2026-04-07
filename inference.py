"""
Baseline inference for git_maintenance OpenEnv.

Environment variables (see assignment):
  API_BASE_URL, MODEL_NAME, HF_TOKEN (or OPENAI_API_KEY)
  LOCAL_IMAGE_NAME / IMAGE_NAME — Docker image for from_docker_image()
  GIT_MAINTENANCE_SERVER_URL — optional HTTP URL to a running server (skips Docker)

  GIT_MAINTENANCE_TASK: easy | medium | hard | all
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import textwrap
from typing import Any, List, Optional

from openai import OpenAI

from git_maintenance.client import GitMaintenanceEnv
from git_maintenance.models import GitMaintenanceAction

IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") or os.getenv("IMAGE_NAME")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
BENCHMARK = os.getenv("GIT_MAINTENANCE_BENCHMARK", "git_maintenance")
TASK_ENV = os.getenv("GIT_MAINTENANCE_TASK", "easy")
MAX_STEPS = int(os.getenv("GIT_MAINTENANCE_MAX_STEPS", "24"))
TEMPERATURE = float(os.getenv("GIT_MAINTENANCE_TEMPERATURE", "0.2"))
MAX_TOKENS = int(os.getenv("GIT_MAINTENANCE_MAX_TOKENS", "800"))
SUCCESS_THRESHOLD = float(os.getenv("GIT_MAINTENANCE_SUCCESS_THRESHOLD", "0.8"))

TASK_LABELS = {
    "easy": "find_bug_issues",
    "medium": "branch_readme_commit",
    "hard": "pr_review_syntax",
}

_ALLOWED_ACTION_KEYS = set(GitMaintenanceAction.model_fields)


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(
    step: int,
    action: str,
    reward: float,
    done: bool,
    error: Optional[str],
) -> None:
    err = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={err}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}",
        flush=True,
    )


def _extract_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError("No JSON object in model output")
    return json.loads(m.group(0))


def _sanitize_action_payload(raw: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in raw.items() if k in _ALLOWED_ACTION_KEYS}


def build_system_prompt(task_id: str) -> str:
    common = textwrap.dedent(
        """
        You control a simulated Git / GitHub maintenance API. Each turn reply with ONE JSON object only
        (no markdown fences required). Required key: "command" (string).

        Commands:
        - list_issues: optional "labels" (string array), "issue_state" ("open"|"closed"|"all")
        - create_branch: "branch_name", optional "from_branch" (default "main")
        - write_file: "path", "content"
        - commit: "commit_message"
        - get_pull_request: "pull_number" (int)
        - get_pull_request_file: "pull_number", "path"
        - add_review_comment: "pull_number", "path", "line_number" (1-based int), "comment_body"
        - submit: optional "issue_ids" (int[]) for the easy task only

        End every episode with {"command":"submit", ...} when requirements are met.
        """
    ).strip()
    if task_id == "easy":
        spec = "Task: find open issues labeled bug; then submit with issue_ids listing their numbers."
    elif task_id == "medium":
        spec = (
            "Task: create branch fix/readme-update, edit docs/README.md to include the required "
            "maintenance line, commit with docs: ... README in the message, then submit."
        )
    else:
        spec = (
            "Task: inspect PR 7, read src/config.py from the PR, comment on the syntax-error line, "
            "then submit."
        )
    return common + "\n\n" + spec


async def open_env_client() -> GitMaintenanceEnv:
    url = os.getenv("GIT_MAINTENANCE_SERVER_URL")
    if url:
        env = GitMaintenanceEnv(base_url=url)
        await env.connect()
        return env
    if not IMAGE_NAME:
        raise RuntimeError(
            "Set LOCAL_IMAGE_NAME or IMAGE_NAME for Docker, or GIT_MAINTENANCE_SERVER_URL "
            "for a running OpenEnv server."
        )
    return await GitMaintenanceEnv.from_docker_image(IMAGE_NAME)


async def run_episode(
    client: OpenAI,
    task_id: str,
    env_client: GitMaintenanceEnv,
) -> tuple[bool, int, float, List[float]]:
    task_name = TASK_LABELS.get(task_id, task_id)
    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    last_err: Optional[str] = None
    obs = None

    result = await env_client.reset(task=task_id)
    obs = result.observation

    for step in range(1, MAX_STEPS + 1):
        if result.done:
            break

        user = textwrap.dedent(
            f"""
            task_id={task_id}
            instruction: {obs.instruction}
            feedback: {obs.feedback}
            data: {json.dumps(obs.data, default=str)[:6000]}
            last_error: {obs.last_action_error}
            """
        ).strip()

        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": build_system_prompt(task_id)},
                    {"role": "user", "content": user},
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                stream=False,
            )
            raw = (completion.choices[0].message.content or "").strip()
            payload = _sanitize_action_payload(_extract_json(raw))
            action = GitMaintenanceAction.model_validate(payload)
            action_str = json.dumps(payload, separators=(",", ":"), default=str)
        except Exception as exc:
            action = GitMaintenanceAction(
                command="submit",
                metadata={"parse_error": str(exc)},
            )
            action_str = json.dumps(
                {"command": "submit", "error": str(exc)},
                separators=(",", ":"),
            )

        result = await env_client.step(action)
        obs = result.observation

        reward = float(result.reward if result.reward is not None else 0.0)
        done = bool(result.done)
        last_err = obs.last_action_error

        rewards.append(reward)
        steps_taken = step

        log_step(
            step=step,
            action=action_str[:4000],
            reward=reward,
            done=done,
            error=last_err,
        )

        if done:
            score = float(obs.data.get("score", reward))
            success = score >= SUCCESS_THRESHOLD
            break

    if obs is not None and not result.done:
        result = await env_client.step(GitMaintenanceAction(command="submit"))
        obs = result.observation
        reward = float(result.reward if result.reward is not None else 0.0)
        rewards.append(reward)
        steps_taken += 1
        log_step(
            step=steps_taken,
            action='{"command":"submit"}',
            reward=reward,
            done=bool(result.done),
            error=obs.last_action_error,
        )
        if result.done:
            score = float(obs.data.get("score", reward))
            success = score >= SUCCESS_THRESHOLD

    if not rewards:
        rewards = [0.0]

    return success, steps_taken, score, rewards


async def main() -> None:
    if not API_KEY:
        print("[DEBUG] Missing HF_TOKEN / OPENAI_API_KEY", flush=True)

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY or "dummy")

    tasks: List[str]
    if TASK_ENV.lower() == "all":
        tasks = ["easy", "medium", "hard"]
    else:
        tasks = [TASK_ENV.lower()]

    for tid in tasks:
        env = await open_env_client()
        try:
            ok, steps, score, rewards = await run_episode(client, tid, env)
            log_end(success=ok, steps=steps, score=score, rewards=rewards)
        except Exception as exc:
            log_end(success=False, steps=0, score=0.0, rewards=[])
            print(f"[DEBUG] episode error: {exc}", flush=True)
        finally:
            await env.close()


if __name__ == "__main__":
    asyncio.run(main())
