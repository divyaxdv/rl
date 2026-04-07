# Git maintenance (OpenEnv)

Simulated **repository maintenance** workflows: issue triage (GitHub-style labels), branch/file/commit operations, and pull request review comments. Implements the OpenEnv HTTP/WebSocket server with typed Pydantic models.

## Tasks

| ID | Difficulty | Goal |
|----|------------|------|
| `easy` | Easy | List open issues labeled `bug` and **submit** with the correct `issue_ids`. |
| `medium` | Medium | Create branch `fix/readme-update`, edit `docs/README.md` to include the line containing `Maintained by OpenEnv.`, commit with a message containing `docs:` and `README`, then **submit**. |
| `hard` | Hard | On PR **#7**, review `src/config.py`, leave an inline comment on the syntax-error line (`line_number` 4) describing the problem, then **submit**. |

## Action / observation space

- **Actions** (`GitMaintenanceAction`): `command` plus optional fields (`labels`, `issue_state`, `branch_name`, `path`, `content`, `commit_message`, `pull_number`, `line_number`, `comment_body`, `issue_ids` on submit for easy).
- **Observations** (`GitMaintenanceObservation`): `task_id`, `instruction`, `feedback`, `last_action_error`, structured `data`, `reward`, `done`.
- **State** (`GitMaintenanceState`): `episode_id`, `step_count`, `task_id`, `current_branch`, `last_commit_message`, `submitted`.

## Local setup

```bash
cd /path/to/this/repo
uv sync
openenv validate
pytest
uv run server --port 8000
```

In another shell (`inference.py` defaults to `http://127.0.0.1:8000` when you are not using Docker):

```bash
export HF_TOKEN=...   # or OPENAI_API_KEY
export API_BASE_URL=... 
export MODEL_NAME=...
export GIT_MAINTENANCE_TASK=easy
uv run python inference.py
```

## Docker image + inference

```bash
docker build -f server/Dockerfile -t openenv-git-maintenance:local .
export LOCAL_IMAGE_NAME=openenv-git-maintenance:local
uv run python inference.py
```

## Baseline inference

`inference.py` uses the OpenAI-compatible client (`API_BASE_URL`, `MODEL_NAME`, `HF_TOKEN` / `OPENAI_API_KEY`) and prints the required `[START]` / `[STEP]` / `[END]` lines. Set `GIT_MAINTENANCE_TASK=all` to run easy → medium → hard in one process.

## Hugging Face Spaces

- Build context: repository root (`server/Dockerfile`).
- `openenv.yaml` points at `git_maintenance.server.app:app` on port `8000`.
- After deploy: `openenv validate --url https://<your-space>.hf.space`
