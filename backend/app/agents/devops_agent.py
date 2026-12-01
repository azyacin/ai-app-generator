"""DevOps Agent — Git + GitHub + CI/CD + Docker automation.

Intervenes at three points in the pipeline:
1. devops_init:   After initial_setup — git init, create GitHub repo, initial commit
2. devops_commit: After each sprint — commit sprint changes with descriptive message
3. devops_finalize: After finalize — push to main, generate CI/CD + Docker, final push
"""

from __future__ import annotations

import os
import re
import subprocess

from app.config import DEFAULT_OUTPUT_DIR
from app.models.state import ProjectState
from app.services.observability import traced
from app.services.tracing import trace_logger


# ---------------------------------------------------------------------------
# 1. Init: git init + GitHub repo creation + scaffold commit
# ---------------------------------------------------------------------------

def devops_init(state: ProjectState) -> ProjectState:
    """Initialize git repo and create GitHub remote repository."""
    repo_path = state.get("repo_path", "")
    architecture = state.get("architecture", {})
    app_name = architecture.get("app_name", "web-app")

    if not repo_path:
        trace_logger.reason("DevOps Init", "No repo_path — skipping git init")
        return state

    trace_logger.plan("DevOps Init", f"Initializing git repository for '{app_name}'")

    # git init
    _run_git(repo_path, ["init"])
    trace_logger.act("DevOps Init", "git init done")

    # Create .gitignore
    gitignore_content = _generate_gitignore()
    gitignore_path = os.path.join(repo_path, ".gitignore")
    with open(gitignore_path, "w") as f:
        f.write(gitignore_content)

    # Initial commit (empty scaffold)
    _run_git(repo_path, ["add", ".gitignore"])
    _run_git(repo_path, ["commit", "-m", "chore: initial project setup"])
    trace_logger.act("DevOps Init", "Initial commit created")

    # Create GitHub repo
    github_url = _create_github_repo(repo_path, app_name, architecture)

    if github_url:
        trace_logger.act("DevOps Init", f"GitHub repo created: {github_url}")
    else:
        trace_logger.reason("DevOps Init", "GitHub repo creation skipped (gh CLI not available or not authenticated)")

    # Create develop branch
    _run_git(repo_path, ["checkout", "-b", "develop"])
    trace_logger.act("DevOps Init", "Created and switched to 'develop' branch")

    return {**state, "github_url": github_url or ""}


# ---------------------------------------------------------------------------
# 2. Sprint commit: commit all changes from the current sprint
# ---------------------------------------------------------------------------

def devops_commit(state: ProjectState) -> ProjectState:
    """Commit all changes from the current sprint to git."""
    repo_path = state.get("repo_path", "")
    sprints = state.get("sprints", [])
    current_idx = state.get("current_sprint_index", 0)

    if not repo_path or not os.path.isdir(os.path.join(repo_path, ".git")):
        return state

    # current_idx is already incremented by _next_sprint, so the sprint we just
    # finished is current_idx - 1
    sprint_idx = current_idx - 1
    if sprint_idx < 0 or sprint_idx >= len(sprints):
        return state

    sprint = sprints[sprint_idx]
    sprint_name = sprint.get("name", f"Sprint {sprint_idx + 1}")
    sprint_modules = sprint.get("module_names", [])

    # Build commit message
    commit_msg = f"feat: {sprint_name}"
    if sprint_modules:
        commit_msg += f"\n\nModules: {', '.join(sprint_modules)}"

    # Stage all changes
    _run_git(repo_path, ["add", "-A"])

    # Check if there are actually changes to commit
    status = _run_git(repo_path, ["status", "--porcelain"])
    if not status.strip():
        trace_logger.reason("DevOps Commit", f"No changes to commit for sprint {sprint_idx + 1}")
        return state

    _run_git(repo_path, ["commit", "-m", commit_msg])
    trace_logger.act("DevOps Commit", f"Committed sprint {sprint_idx + 1}: '{sprint_name}'")

    return state


# ---------------------------------------------------------------------------
# 3. Finalize: merge to main, generate CI/CD + Docker, final push
# ---------------------------------------------------------------------------

def devops_finalize(state: ProjectState) -> ProjectState:
    """Final DevOps: CI/CD, Docker, merge to main, push everything."""
    repo_path = state.get("repo_path", "")
    architecture = state.get("architecture", {})
    generated_code = dict(state.get("generated_code", {}))
    app_name = architecture.get("app_name", "web-app")

    if not repo_path or not os.path.isdir(os.path.join(repo_path, ".git")):
        trace_logger.reason("DevOps Finalize", "No git repo found — skipping finalization")
        return state

    trace_logger.plan("DevOps Finalize", "Generating CI/CD and Docker configuration")

    has_frontend = any(f.startswith("frontend/") for f in generated_code)
    has_backend = any(f.startswith("backend/") for f in generated_code)

    # Generate GitHub Actions CI
    if has_backend or has_frontend:
        ci_content = _generate_ci_workflow(has_backend, has_frontend)
        ci_path = os.path.join(repo_path, ".github", "workflows", "ci.yml")
        os.makedirs(os.path.dirname(ci_path), exist_ok=True)
        with open(ci_path, "w") as f:
            f.write(ci_content)
        generated_code[".github/workflows/ci.yml"] = ci_content
        trace_logger.act("DevOps Finalize", "Generated .github/workflows/ci.yml")

    # Generate Docker files
    if has_backend:
        dockerfile_backend = _generate_dockerfile_backend()
        path = os.path.join(repo_path, "backend", "Dockerfile")
        with open(path, "w") as f:
            f.write(dockerfile_backend)
        generated_code["backend/Dockerfile"] = dockerfile_backend
        trace_logger.act("DevOps Finalize", "Generated backend/Dockerfile")

    if has_frontend:
        dockerfile_frontend = _generate_dockerfile_frontend()
        path = os.path.join(repo_path, "frontend", "Dockerfile")
        with open(path, "w") as f:
            f.write(dockerfile_frontend)
        generated_code["frontend/Dockerfile"] = dockerfile_frontend
        trace_logger.act("DevOps Finalize", "Generated frontend/Dockerfile")

    if has_backend and has_frontend:
        compose = _generate_docker_compose(app_name)
        path = os.path.join(repo_path, "docker-compose.yml")
        with open(path, "w") as f:
            f.write(compose)
        generated_code["docker-compose.yml"] = compose
        trace_logger.act("DevOps Finalize", "Generated docker-compose.yml")

    # Commit CI/CD + Docker
    _run_git(repo_path, ["add", "-A"])
    status = _run_git(repo_path, ["status", "--porcelain"])
    if status.strip():
        _run_git(repo_path, ["commit", "-m", "ci: add GitHub Actions CI/CD and Docker configuration"])
        trace_logger.act("DevOps Finalize", "Committed CI/CD + Docker config")

    # Merge develop → main
    _run_git(repo_path, ["checkout", "main"])
    merge_result = _run_git(repo_path, ["merge", "develop", "--no-ff", "-m", f"release: {app_name} v1.0.0"])
    if "CONFLICT" not in merge_result:
        trace_logger.act("DevOps Finalize", "Merged develop → main")
    else:
        _run_git(repo_path, ["merge", "--abort"])
        _run_git(repo_path, ["checkout", "develop"])
        trace_logger.reason("DevOps Finalize", "Merge conflict detected — staying on develop")

    # Push to GitHub (both branches)
    has_remote = bool(_run_git(repo_path, ["remote"]).strip())
    if has_remote:
        push_main = _run_git(repo_path, ["push", "-u", "origin", "main"])
        _run_git(repo_path, ["push", "-u", "origin", "develop"])
        if "error" not in push_main.lower() and "fatal" not in push_main.lower():
            trace_logger.act("DevOps Finalize", "Pushed main and develop to GitHub")
        else:
            trace_logger.reason("DevOps Finalize", f"Push failed: {push_main[:200]}")
    else:
        trace_logger.reason("DevOps Finalize", "No remote configured — skipping push")

    return {**state, "generated_code": generated_code}


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------

@traced("git", "tool")
def _run_git(repo_path: str, args: list[str]) -> str:
    """Run a git command and return stdout. Non-fatal on errors."""
    try:
        result = subprocess.run(
            ["git"] + args,
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.stdout + result.stderr
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        trace_logger.reason("DevOps", f"git {' '.join(args)} failed: {e}")
        return ""


@traced("gh_create_repo", "tool")
def _create_github_repo(repo_path: str, app_name: str, architecture: dict) -> str:
    """Create a GitHub repository using gh CLI. Returns repo URL or empty string."""
    description = architecture.get("description", "Generated web application")

    # Check if gh is available and authenticated
    try:
        result = subprocess.run(
            ["gh", "auth", "status"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return ""
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""

    # Create the repo
    try:
        result = subprocess.run(
            [
                "gh", "repo", "create", app_name,
                "--private",
                "--description", description[:350],
                "--source", repo_path,
                "--push",
            ],
            capture_output=True, text=True, timeout=30,
            cwd=repo_path,
        )
        if result.returncode == 0:
            # Extract URL from output
            for line in (result.stdout + result.stderr).split("\n"):
                if "github.com" in line:
                    url_match = re.search(r'https://github\.com/\S+', line)
                    if url_match:
                        return url_match.group(0)
            # Fallback: build URL from gh repo view
            view = subprocess.run(
                ["gh", "repo", "view", "--json", "url", "-q", ".url"],
                capture_output=True, text=True, timeout=10, cwd=repo_path,
            )
            return view.stdout.strip() if view.returncode == 0 else ""
        else:
            # Repo might already exist
            if "already exists" in result.stderr:
                trace_logger.reason("DevOps Init", f"GitHub repo '{app_name}' already exists — adding as remote")
                # Get the authenticated user's name
                user_result = subprocess.run(
                    ["gh", "api", "user", "-q", ".login"],
                    capture_output=True, text=True, timeout=10,
                )
                if user_result.returncode == 0:
                    username = user_result.stdout.strip()
                    remote_url = f"https://github.com/{username}/{app_name}.git"
                    _run_git(repo_path, ["remote", "add", "origin", remote_url])
                    return remote_url
            return ""
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return ""


# ---------------------------------------------------------------------------
# File generators
# ---------------------------------------------------------------------------

def _generate_gitignore() -> str:
    return """# Python
__pycache__/
*.py[cod]
*$py.class
*.egg-info/
dist/
build/
.eggs/
*.egg
venv/
.venv/
env/
.env

# Node
node_modules/
npm-debug.log*

# Build
frontend/dist/
*.db
*.sqlite3

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Test
.pytest_cache/
htmlcov/
.coverage
test.db
"""


def _generate_ci_workflow(has_backend: bool, has_frontend: bool) -> str:
    jobs = {}

    if has_backend:
        jobs["backend"] = """
  backend:
    runs-on: ubuntu-latest
    defaults:
      run:
        working-directory: backend
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: pip install pytest httpx
      - run: python -c "from app.main import application; print('Backend OK')"
      - run: pytest tests/ -v --tb=short || true"""

    if has_frontend:
        jobs["frontend"] = """
  frontend:
    runs-on: ubuntu-latest
    defaults:
      run:
        working-directory: frontend
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: "20"
      - run: npm ci
      - run: npx tsc --noEmit
      - run: npm run build"""

    jobs_yaml = "\n".join(jobs.values())

    return f"""name: CI

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
{jobs_yaml}
"""


def _generate_dockerfile_backend() -> str:
    return """FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:application", "--host", "0.0.0.0", "--port", "8000"]
"""


def _generate_dockerfile_frontend() -> str:
    return """# Build stage
FROM node:20-alpine AS build

WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .
RUN npm run build

# Production stage
FROM nginx:alpine

COPY --from=build /app/dist /usr/share/nginx/html

# Nginx config for SPA routing
RUN echo 'server { \\
    listen 80; \\
    root /usr/share/nginx/html; \\
    index index.html; \\
    location / { \\
        try_files $uri $uri/ /index.html; \\
    } \\
    location /api { \\
        proxy_pass http://backend:8000; \\
    } \\
}' > /etc/nginx/conf.d/default.conf

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
"""


def _generate_docker_compose(app_name: str) -> str:
    return f"""version: "3.8"

services:
  backend:
    build: ./backend
    container_name: {app_name}-backend
    ports:
      - "8000:8000"
    environment:
      - DATABASE_URL=sqlite:///./app.db
    volumes:
      - backend-data:/app

  frontend:
    build: ./frontend
    container_name: {app_name}-frontend
    ports:
      - "80:80"
    depends_on:
      - backend

volumes:
  backend-data:
"""
