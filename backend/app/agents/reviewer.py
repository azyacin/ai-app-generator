"""Code Reviewer Agent — Validates generated code by actually compiling the project."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.llm import get_main_llm
from app.models.state import ProjectState
from app.services.observability import traced
from app.services.tracing import trace_logger

ERROR_ANALYSIS_PROMPT = """You are a senior full-stack developer debugging compilation errors.

Given a real compilation/build error and the project source code, identify the ROOT CAUSE
and provide an exact fix.

Return ONLY a valid JSON array:

[
  {
    "file": "backend/app/routes/tasks.py",
    "description": "ImportError: cannot import name 'Optional' from 'pydantic'",
    "fix": "Change 'from pydantic import BaseModel, Optional' to two lines: 'from pydantic import BaseModel' and 'from typing import Optional'"
  }
]

RULES:
- Return ONLY valid JSON — no markdown, no ``` fences
- Maximum 5 issues — focus on the ROOT CAUSE (fix the first error; later errors often cascade)
- Every issue MUST have a concrete "fix" field with the exact code change needed
- Trace the error to the SOURCE file that needs changing, not just the file in the traceback
- For ImportError: the fix is usually in the file doing the wrong import, or in a missing __init__.py
- For ModuleNotFoundError on external packages: suggest adding the package to requirements.txt
- For TypeScript errors: identify the exact file and line with the type mismatch or missing import
- IMPORTANT: Only report issues from the compilation error. Do NOT invent additional issues.
"""


def run_reviewer(state: ProjectState) -> ProjectState:
    """Review code by compiling the backend and building the frontend."""
    trace_logger.plan("Reviewer", "Compiling project to validate code")

    repo_path = state.get("repo_path", "")
    generated_code = state.get("generated_code", {})
    architecture = state.get("architecture", {})

    if not generated_code or not repo_path:
        return {**state, "errors": []}

    # Write all files to disk so we can compile them
    from app.services.project_writer import write_project
    write_project(repo_path, generated_code, architecture)
    trace_logger.act("Reviewer", "Files written to disk, starting compilation")

    all_compilation_errors: list[tuple[str, str]] = []

    # 1. Compile backend: try to import the FastAPI app
    has_backend = any(f.startswith("backend/") for f in generated_code)
    if has_backend:
        backend_error = _compile_backend(repo_path)
        if backend_error:
            trace_logger.reason("Reviewer", "Backend compilation FAILED")
            all_compilation_errors.append(("backend", backend_error))
        else:
            trace_logger.reason("Reviewer", "Backend compilation OK")

    # 2. Build frontend: run vite build
    has_frontend = any(f.startswith("frontend/") for f in generated_code)
    if has_frontend:
        frontend_error = _compile_frontend(repo_path)
        if frontend_error:
            trace_logger.reason("Reviewer", "Frontend build FAILED")
            all_compilation_errors.append(("frontend", frontend_error))
        else:
            trace_logger.reason("Reviewer", "Frontend build OK")

    if not all_compilation_errors:
        trace_logger.reason("Reviewer", "All compilations passed!")
        return {**state, "errors": []}

    # 3. Send errors to LLM for analysis — it determines which file/agent should fix what
    fix_instructions = _analyze_errors(all_compilation_errors, generated_code)

    trace_logger.reason("Reviewer", f"Found {len(fix_instructions)} issue(s) to fix")
    return {**state, "errors": fix_instructions}


@traced("compile_backend", "tool", fail_if=lambda r: "compile error" if r else None)
def _compile_backend(repo_path: str) -> str | None:
    """Try to import the FastAPI app — catches all import/syntax/runtime errors."""
    backend_dir = os.path.join(repo_path, "backend")

    if not os.path.exists(os.path.join(backend_dir, "app", "main.py")):
        return None

    try:
        result = subprocess.run(
            [sys.executable, "-c",
             "from app.main import application; print('Backend OK')\n"
            ],
            cwd=backend_dir,
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "PYTHONPATH": backend_dir},
        )
        if result.returncode != 0:
            error = result.stderr.strip()
            # Limit output to last 30 lines (the useful part of the traceback)
            lines = error.split("\n")
            if len(lines) > 30:
                error = "\n".join(lines[-30:])
            return error
        return None
    except subprocess.TimeoutExpired:
        return "Backend compilation timed out (30s)"
    except Exception as e:
        return f"Failed to run backend compilation: {e}"


@traced("compile_frontend", "tool", fail_if=lambda r: "compile error" if r else None)
def _compile_frontend(repo_path: str) -> str | None:
    """Run vite build to validate the frontend can actually be built."""
    frontend_dir = os.path.join(repo_path, "frontend")

    if not os.path.exists(os.path.join(frontend_dir, "package.json")):
        return None

    npm_cmd = _find_command("npm")
    if not npm_cmd:
        trace_logger.reason("Reviewer", "npm not found — skipping frontend build")
        return None

    # Install dependencies if needed
    if not os.path.exists(os.path.join(frontend_dir, "node_modules")):
        trace_logger.act("Reviewer", "Installing frontend dependencies (npm install)")
        try:
            result = subprocess.run(
                [npm_cmd, "install"],
                cwd=frontend_dir,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode != 0:
                error = result.stderr.strip()
                # npm install failures are usually dependency issues, not code issues
                return f"npm install failed:\n{error}"
        except subprocess.TimeoutExpired:
            return "npm install timed out (120s)"

    # Run vite build (catches real build errors: missing imports, syntax errors)
    npx_cmd = _find_command("npx")
    if not npx_cmd:
        trace_logger.reason("Reviewer", "npx not found — skipping frontend build")
        return None

    trace_logger.act("Reviewer", "Building frontend (vite build)")
    try:
        result = subprocess.run(
            [npx_cmd, "vite", "build"],
            cwd=frontend_dir,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode != 0:
            error = (result.stdout + "\n" + result.stderr).strip()
            # Limit to first 30 lines to keep it focused
            lines = error.split("\n")
            if len(lines) > 30:
                error = "\n".join(lines[:30]) + f"\n... ({len(lines) - 30} more lines)"
            return error

        # Clean up build artifacts — we only wanted to check compilation
        dist_dir = os.path.join(frontend_dir, "dist")
        if os.path.exists(dist_dir):
            shutil.rmtree(dist_dir, ignore_errors=True)

        return None
    except subprocess.TimeoutExpired:
        return "Frontend build timed out (60s)"
    except Exception as e:
        return f"Failed to run frontend build: {e}"


def _find_command(name: str) -> str | None:
    """Find a command executable."""
    cmd = shutil.which(name)
    if cmd:
        return cmd
    # Common locations on macOS
    for prefix in ["/usr/local/bin", "/opt/homebrew/bin"]:
        path = os.path.join(prefix, name)
        if os.path.exists(path):
            return path
    return None


def _analyze_errors(
    errors: list[tuple[str, str]],
    generated_code: dict[str, str],
) -> list[str]:
    """Send compilation errors to LLM to identify root cause and fix instructions."""
    llm = get_main_llm()

    error_text = "\n\n".join(
        f"=== {domain.upper()} COMPILATION ERROR ===\n{error}"
        for domain, error in errors
    )

    # Build code summary — prioritize files likely involved in errors
    code_parts = []
    total_chars = 0
    max_chars = 25000

    # Put files mentioned in errors first
    error_blob = " ".join(e for _, e in errors)
    prioritized = sorted(
        generated_code.keys(),
        key=lambda fp: (0 if fp in error_blob or os.path.basename(fp).replace(".py", "") in error_blob else 1),
    )

    for filepath in prioritized:
        code = generated_code[filepath]
        if total_chars + len(code) > max_chars:
            code_parts.append(f"# === {filepath} === (truncated)\n{code[:1500]}\n# ...")
            total_chars += 1500
        else:
            code_parts.append(f"# === {filepath} ===\n{code}")
            total_chars += len(code)

    code_summary = "\n\n".join(code_parts)

    messages = [
        SystemMessage(content=ERROR_ANALYSIS_PROMPT),
        HumanMessage(content=(
            f"COMPILATION ERRORS:\n{error_text}\n\n"
            f"PROJECT SOURCE CODE:\n{code_summary}\n\n"
            f"Analyze the compilation errors and return fix instructions as JSON."
        )),
    ]

    trace_logger.act("Reviewer", "Analyzing compilation errors with LLM")
    response = llm.invoke(messages)

    try:
        issues = _parse_json_response(response.content)

        # Format as strings for the fix agents (they match by filepath substring)
        formatted = []
        for issue in issues[:5]:
            file_path = issue.get("file", "unknown")
            desc = issue.get("description", "Unknown error")
            fix = issue.get("fix", "")
            entry = f"[{file_path}] {desc}"
            if fix:
                entry += f" || FIX: {fix}"
            formatted.append(entry)

        return formatted
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        trace_logger.reason("Reviewer", f"Failed to parse LLM error analysis: {e}")
        # Fallback: return raw compilation error so fix agents can still attempt a fix
        fallback = []
        for domain, error in errors:
            # Try to extract the file from the traceback
            file_match = re.search(r'File ".*?/app/([^"]+)"', error)
            file_hint = f"backend/app/{file_match.group(1)}" if file_match else f"{domain}/unknown"
            fallback.append(f"[{file_hint}] Compilation error: {error[:300]}")
        return fallback


def _parse_json_response(raw: str) -> list[dict]:
    """Parse JSON from LLM response, handling markdown fences."""
    json_str = raw.strip()
    if "```json" in json_str:
        json_str = json_str.split("```json", 1)[1].split("```", 1)[0]
    elif "```" in json_str:
        json_str = json_str.split("```", 1)[1].split("```", 1)[0]

    parsed = json.loads(json_str.strip())
    if isinstance(parsed, dict):
        # Handle {"issues": [...]} format
        return parsed.get("issues", [parsed])
    if isinstance(parsed, list):
        return parsed
    raise TypeError("Expected JSON array or object")
