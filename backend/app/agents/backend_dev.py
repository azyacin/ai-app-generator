"""Backend Developer Agent — Generates Python/FastAPI backend code."""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.llm import get_code_llm
from app.models.state import ProjectState
from app.services.observability import traced
from app.services.tracing import trace_logger

SYSTEM_PROMPT = """You are a senior Python backend developer. You generate production-ready
FastAPI backend code for a web application.

TECH STACK:
- Python 3.11 + FastAPI
- SQLAlchemy ORM + SQLite (synchronous, NOT async)
- Pydantic v2 for validation
- CORS middleware enabled

OUTPUT RULES:
- Return ONLY the Python source code — no markdown, no ``` fences, no explanations
- Write clean, well-structured code with proper type hints
- Import Optional, List, Dict, etc. from typing, NOT from pydantic
- Use ONLY the Python standard library for utility functions (hashlib, secrets, datetime, json, etc.)
- NEVER use third-party libraries beyond FastAPI, SQLAlchemy, Pydantic, and uvicorn
- If you need password hashing, use hashlib + secrets from stdlib
- If you need tokens, generate simple string tokens — do NOT use PyJWT or python-jose

PROJECT STRUCTURE RULES:
- database.py: engine, SessionLocal, Base, get_db() dependency
- models/*.py: SQLAlchemy models inheriting Base from app.database
- routes/*.py: APIRouter() with route handlers + Pydantic schemas in the same file
- main.py: FastAPI app, CORSMiddleware, include_router with prefixes

MODEL RULES:
- Each model inherits from Base with a __tablename__
- relationship() string MUST match the target class name exactly (e.g. relationship("User"), not "Users")
- Use simple class names: User, Project, Task (never UserModel, ProjectModel)
- Define both sides of a relationship with back_populates

ROUTE RULES:
- Use APIRouter() with NO prefix — the prefix is set ONLY in main.py
- Route paths: "/" for collection, "/{id}" for single item
- Include Pydantic request/response schemas in the same file
- ALL endpoints MUST accept JSON body (Pydantic BaseModel) — NEVER use form-data or OAuth2PasswordRequestForm
- The frontend sends JSON via axios — every POST/PUT endpoint takes a BaseModel parameter

MAIN.PY RULES:
- CRITICAL: The FastAPI variable MUST be named `application` (NOT `app`) to avoid conflict with the `app` package:
  `application = FastAPI()`
  Then: `application.include_router(...)`, `application.add_middleware(...)`, etc.
  Runnable with: uvicorn app.main:application --reload
- application.include_router(router, prefix="/api/xxx", tags=["xxx"]) — prefix defined ONLY here
- CORSMiddleware with allow_origins=["*"]
- Import ALL model modules BEFORE Base.metadata.create_all(bind=engine)
- NEVER use `from app.routes import X` style imports — always use explicit: `from app.routes.projects import router as projects_router`
"""

FIX_PROMPT = """You are a senior Python backend developer. Fix the code below.

CRITICAL: Return ONLY the corrected Python source code. No markdown, no fences, no explanations.

You must fix the SPECIFIC errors listed below. Do not rewrite the entire file — only change
what is necessary to fix the errors. Keep all existing functionality intact.
"""


def run_backend_dev(state: ProjectState) -> ProjectState:
    """Generate all backend files."""
    trace_logger.plan("Backend Dev", "Generating backend code files")

    architecture = state.get("architecture", {})
    files_to_generate = state.get("files_to_generate", [])
    generated_code = dict(state.get("generated_code", {}))

    backend_files = [(f, desc) for f, desc in files_to_generate if f.startswith("backend/")]

    if not backend_files:
        trace_logger.reason("Backend Dev", "No backend files to generate")
        return {**state, "generated_code": generated_code}

    llm = get_code_llm()
    entities = architecture.get("entities", [])
    modules = architecture.get("modules", [])

    for filepath, description in backend_files:
        is_update = filepath in generated_code
        action = "Updating" if is_update else "Generating"
        trace_logger.act("Backend Dev", f"{action} {filepath}")

        # Build context from already-generated files (prioritize related files, limit size)
        context_files = _build_context(filepath, generated_code, max_chars=20000)

        # Build a concrete route summary from already-generated route files + main.py
        route_summary = _build_route_summary(generated_code)

        # Extract the SPECIFIC file_spec for this file from the architecture
        file_spec_section = _get_file_spec(filepath, modules)

        # If file already exists (from a previous sprint), include its current code
        # and instruct the LLM to UPDATE it
        existing_code_section = ""
        if is_update:
            existing_code_section = (
                f"\nCURRENT CODE for {filepath} (from previous sprint — "
                f"you MUST keep all existing functionality and ADD the new parts):\n"
                f"```python\n{generated_code[filepath]}\n```\n"
            )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"{'UPDATE' if is_update else 'Generate'} the file: {filepath}\n"
                f"Description: {description}\n\n"
                f"{file_spec_section}"
                f"Entities (data models):\n{json.dumps(entities, indent=2)}\n\n"
                f"{route_summary}"
                f"{existing_code_section}\n"
                f"Already generated files for reference:\n{context_files or '(none yet)'}\n\n"
                f"Return ONLY the complete Python source code for {filepath}."
            )),
        ]

        response = llm.invoke(messages)
        code = _clean_code(response.content)

        # Validate syntax — retry once if broken
        import ast
        try:
            ast.parse(code)
        except SyntaxError as e:
            trace_logger.act(
                "Backend Dev",
                f"Syntax error in {filepath}: {e} — retrying once",
            )
            retry_messages = [
                SystemMessage(content=FIX_PROMPT),
                HumanMessage(content=(
                    f"File: {filepath}\n\n"
                    f"This code has a syntax error:\n```python\n{code}\n```\n\n"
                    f"Error: {e}\n\n"
                    f"Return ONLY the corrected Python source code."
                )),
            ]
            retry_response = llm.invoke(retry_messages)
            retried = _clean_code(retry_response.content)
            try:
                ast.parse(retried)
                code = retried
                trace_logger.reason("Backend Dev", f"Retry fixed syntax in {filepath}")
            except SyntaxError:
                trace_logger.reason("Backend Dev", f"Retry still has syntax error — keeping original for fix loop")

        generated_code[filepath] = code
        trace_logger.reason("Backend Dev", f"Generated {filepath} ({len(code)} chars)")

    return {**state, "generated_code": generated_code}


@traced("fix_backend_dev", "agent")
def fix_backend_dev(state: ProjectState) -> ProjectState:
    """Fix backend files based on reviewer errors — only files mentioned in errors."""
    errors = state.get("errors", [])
    if not errors:
        return state

    # Filter to only backend-related errors
    backend_errors = [e for e in errors if "backend/" in e]
    if not backend_errors:
        return state

    trace_logger.plan("Backend Dev", f"Fixing {len(backend_errors)} backend error(s)")

    generated_code = dict(state.get("generated_code", {}))
    llm = get_code_llm()

    # Extract specific files mentioned in errors
    files_to_fix: dict[str, list[str]] = {}
    for error in backend_errors:
        for filepath in generated_code:
            if filepath.startswith("backend/") and filepath in error:
                files_to_fix.setdefault(filepath, []).append(error)

    if not files_to_fix:
        trace_logger.reason("Backend Dev", "No specific backend files identified in errors")
        return state

    for filepath, file_errors in files_to_fix.items():
        trace_logger.act("Backend Dev", f"Fixing {filepath} ({len(file_errors)} error(s))")

        current_code = generated_code.get(filepath, "")

        # Provide related files as context (limited size, not ALL backend files)
        context_files = _build_context(filepath, generated_code, max_chars=15000)

        error_list = "\n".join(f"- {e}" for e in file_errors)

        messages = [
            SystemMessage(content=FIX_PROMPT),
            HumanMessage(content=(
                f"File to fix: {filepath}\n\n"
                f"Current code:\n```python\n{current_code}\n```\n\n"
                f"Errors in this file:\n{error_list}\n\n"
                f"Other project files for context:\n{context_files or '(none)'}\n\n"
                f"Return ONLY the corrected Python source code for {filepath}."
            )),
        ]

        response = llm.invoke(messages)
        code = _clean_code(response.content)

        # Validate the fix: only apply if it passes syntax check
        try:
            import ast
            ast.parse(code)
            generated_code[filepath] = code
            trace_logger.reason("Backend Dev", f"Fixed {filepath} (syntax OK)")
        except SyntaxError as e:
            trace_logger.reason("Backend Dev", f"Fix for {filepath} has syntax error: {e} — keeping original")

    return {**state, "generated_code": generated_code}


def _get_file_spec(filepath: str, modules: list[dict]) -> str:
    """Extract the specific file_spec for a given file from the architecture modules.

    Instead of dumping ALL modules to the LLM, find the exact spec for the file
    being generated so the developer has a precise blueprint.
    """
    for module in modules:
        file_specs = module.get("file_specs", {})
        if filepath in file_specs:
            spec = file_specs[filepath]
            purpose = spec.get("purpose", "")
            contains = spec.get("contains", [])
            contains_str = "\n".join(f"  - {item}" for item in contains)
            return (
                f"FILE SPECIFICATION (from architect — follow this EXACTLY):\n"
                f"  Purpose: {purpose}\n"
                f"  Must contain:\n{contains_str}\n\n"
                f"  Module: {module.get('name', '?')} — {module.get('description', '')}\n"
                f"  Module endpoints: {json.dumps(module.get('endpoints', []), indent=2)}\n\n"
            )

    # Fallback: no specific file_spec found, provide module context
    for module in modules:
        if filepath in module.get("files", []):
            return (
                f"MODULE CONTEXT:\n"
                f"  Module: {module.get('name', '?')} — {module.get('description', '')}\n"
                f"  Endpoints: {json.dumps(module.get('endpoints', []), indent=2)}\n\n"
            )

    return ""


def _build_route_summary(generated_code: dict[str, str]) -> str:
    """Build a concrete summary of actual API routes from generated code.

    Parses main.py for include_router prefixes and route files for decorators
    to compute the final URLs the frontend should call.

    Handles multiple import patterns:
    - from app.routes.auth import router as auth_router
    - from app.routes import auth  (+  include_router(auth.router, ...))
    """
    main_code = generated_code.get("backend/app/main.py", "")
    if not main_code:
        return ""

    # Map: module_name → prefix
    module_to_prefix: dict[str, str] = {}

    # Pattern 1: from app.routes.X import router as Y
    module_to_var: dict[str, str] = {}
    for match in re.finditer(
        r'from\s+app\.routes\.(\w+)\s+import\s+router\s+as\s+(\w+)', main_code
    ):
        module_to_var[match.group(1)] = match.group(2)

    # Pattern 2: from app.routes import X (module import)
    for match in re.finditer(
        r'from\s+app\.routes\s+import\s+(\w+)', main_code
    ):
        mod = match.group(1)
        if mod not in module_to_var:
            module_to_var[mod] = f"{mod}.router"

    # Extract: include_router(Y, prefix="/api/...") or include_router(X.router, prefix=...)
    for match in re.finditer(
        r'include_router\(\s*([a-zA-Z_.]+).*?prefix\s*=\s*["\']([^"\']+)["\']',
        main_code, re.DOTALL
    ):
        var_ref = match.group(1)
        prefix = match.group(2)
        # Map back to module name
        for mod, var in module_to_var.items():
            if var == var_ref or var_ref == f"{mod}.router" or var_ref == mod:
                module_to_prefix[mod] = prefix
                break
        else:
            # Direct match: include_router(auth_router, ...) where var is auth_router
            for mod, var in module_to_var.items():
                if var_ref == var:
                    module_to_prefix[mod] = prefix
                    break

    # Build routes from each module file
    routes: list[str] = []
    for module in module_to_var:
        prefix = module_to_prefix.get(module, "")
        route_file = f"backend/app/routes/{module}.py"
        code = generated_code.get(route_file, "")
        if not code:
            continue

        for match in re.finditer(
            r'@router\.(get|post|put|patch|delete)\(\s*["\'](/[^"\']*)["\']', code
        ):
            method = match.group(1).upper()
            path = match.group(2)
            full_path = prefix + path
            routes.append(f"  {method} {full_path}")

    if not routes:
        return ""

    return (
        "ACTUAL API ROUTES (already registered in main.py — "
        "these are the FULL paths including prefix):\n"
        + "\n".join(routes) + "\n\n"
    )


def _build_context(
    current_filepath: str,
    generated_code: dict[str, str],
    max_chars: int = 20000,
) -> str:
    """Build a size-limited context string from generated files.

    Prioritizes files most relevant to the current file being generated:
    1. Same directory (e.g. other models when generating a model)
    2. Direct dependencies (database.py, main.py)
    3. Other backend files
    Truncates individual files if needed to stay within budget.
    """
    domain = "backend/" if current_filepath.startswith("backend/") else "frontend/"
    current_dir = "/".join(current_filepath.split("/")[:-1])

    # Categorize files by relevance
    same_dir: list[tuple[str, str]] = []
    core_files: list[tuple[str, str]] = []
    other_files: list[tuple[str, str]] = []

    core_names = {"main.py", "database.py", "api.ts", "App.tsx"}

    for fp, code in generated_code.items():
        if fp == current_filepath or not fp.startswith(domain):
            continue
        fp_dir = "/".join(fp.split("/")[:-1])
        basename = fp.split("/")[-1]

        if fp_dir == current_dir:
            same_dir.append((fp, code))
        elif basename in core_names:
            core_files.append((fp, code))
        else:
            other_files.append((fp, code))

    # Build context respecting budget
    parts: list[str] = []
    total = 0

    for group in [same_dir, core_files, other_files]:
        for fp, code in group:
            if total >= max_chars:
                break
            remaining = max_chars - total
            if len(code) > remaining:
                snippet = code[:remaining] + "\n# ... (truncated)"
            else:
                snippet = code
            parts.append(f"# === {fp} ===\n{snippet}")
            total += len(snippet)

    return "\n\n".join(parts) if parts else "(none yet)"


def _clean_code(raw: str) -> str:
    """Remove markdown fences from LLM output."""
    code = raw.strip()
    # Handle ```python or ```py
    for prefix in ("```python", "```py", "```"):
        if code.startswith(prefix):
            code = code[len(prefix):].strip()
            break
    if code.endswith("```"):
        code = code[:-3].strip()
    return code
