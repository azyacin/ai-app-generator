"""Frontend Developer Agent — Generates React + TypeScript + Tailwind frontend code."""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.llm import get_code_llm
from app.models.state import ProjectState
from app.services.observability import traced
from app.services.tracing import trace_logger

SYSTEM_PROMPT = """You are a senior React/TypeScript frontend developer. You generate
production-ready frontend code for a web application.

TECH STACK:
- React 18 + TypeScript
- Tailwind CSS for styling
- Vite as build tool
- Axios for API calls
- React Router v6 for routing

CRITICAL RULES:
- Return ONLY the source code — no markdown, no ``` fences, no explanations
- Write clean TypeScript with proper types and interfaces
- Use functional components with hooks (useState, useEffect)
- Use Tailwind CSS classes for all styling (no separate CSS files)
- NEVER duplicate imports from the same module — merge them into ONE import statement
  WRONG: import { Foo } from './api'; import { Bar } from './api';
  RIGHT: import { Foo, Bar } from './api';

API SERVICE RULES (api.ts):
- Create an axios instance: const api = axios.create({ baseURL: "http://localhost:8000/api" })
- Export typed functions for each API endpoint
- Handle errors properly

APP.TSX RULES:
- Import BrowserRouter, Routes, Route from react-router-dom
- Import ALL page components from their files in "./pages/PageName"
- Define routes for ALL pages from the architecture using the imported page components
- Include a navigation bar/header INLINE in App.tsx (do NOT import a separate Navbar component)
- If you need a shared component (Navbar, Layout, etc.), define it in the SAME file as App.tsx
- NEVER define page components inline in App.tsx — always import them from ./pages/
- NEVER import components from files that are not in the "Already generated frontend files" list

PAGE RULES:
- Each page is a functional component with proper TypeScript types
- Use useState for state, useEffect for data fetching
- Show loading spinners during API calls
- Show error messages on API failures
- Use Tailwind CSS classes for responsive layout

DEFENSIVE CODING RULES (CRITICAL — follow these for EVERY page):
- useParams() values are ALWAYS strings | undefined. ALWAYS guard before converting:
  const { id } = useParams();
  if (!id) return <div>Not found</div>;
  const numericId = parseInt(id, 10);
  if (isNaN(numericId)) return <div>Invalid ID</div>;
- NEVER pass Number(undefined) or parseInt(undefined) to any function
- ALWAYS initialize array state with []: useState<SomeType[]>([])
- ALWAYS add null/undefined checks before .map(), .filter(), .find(): (data ?? []).map(...)
- localStorage.getItem() can return null — ALWAYS check before use
- For forms: ALWAYS prevent default, validate inputs, and wrap API call in try/catch
- For useEffect with async calls: ALWAYS wrap the await in try/catch
- For API responses: ALWAYS check response.data before using it

COMPONENT RULES:
- Components should be self-contained
- Accept props with TypeScript interfaces
- Use lucide-react for icons (import { IconName } from "lucide-react")
"""

FIX_PROMPT = """You are a senior React/TypeScript developer. Fix the code below.

CRITICAL: Return ONLY the corrected source code. No markdown, no fences, no explanations.

Fix the SPECIFIC errors listed below. Do not rewrite the entire file — only change
what is necessary to fix the errors. Keep all existing functionality intact.
"""


def run_frontend_dev(state: ProjectState) -> ProjectState:
    """Generate all frontend files."""
    trace_logger.plan("Frontend Dev", "Generating frontend code files")

    architecture = state.get("architecture", {})
    files_to_generate = state.get("files_to_generate", [])
    generated_code = dict(state.get("generated_code", {}))

    frontend_files = [(f, desc) for f, desc in files_to_generate if f.startswith("frontend/")]

    if not frontend_files:
        trace_logger.reason("Frontend Dev", "No frontend files to generate")
        return {**state, "generated_code": generated_code}

    llm = get_code_llm()
    pages = architecture.get("pages", [])
    entities = architecture.get("entities", [])

    # Use structured API contract if available, fallback to route parsing
    api_contract = state.get("api_contract", [])
    if api_contract:
        contract_lines = []
        for ep in api_contract:
            line = f"  {ep['method']} {ep['path']}"
            if ep.get("body"):
                line += f"  (body: {ep['body']})"
            contract_lines.append(line)
        route_summary = (
            "BACKEND API CONTRACT — In api.ts the axios baseURL is 'http://localhost:8000/api'.\n"
            "Use ONLY the path shown below in your axios calls (do NOT add /api prefix).\n"
            "Example: api.get('/tasks')  — NOT api.get('/api/tasks')\n\n"
            "Endpoints:\n" + "\n".join(contract_lines)
        )
    else:
        route_summary = _build_frontend_route_context(generated_code)

    # Collect Pydantic schemas from backend (limited size for context efficiency)
    backend_schemas_parts = []
    schema_budget = 8000
    schema_total = 0
    for fp, code in generated_code.items():
        if not fp.startswith("backend/") or not fp.endswith(".py"):
            continue
        if "routes" not in fp and "schemas" not in fp:
            continue
        # Only include Pydantic schema definitions, not full route logic
        schema_lines = []
        for line in code.split("\n"):
            if any(kw in line for kw in ("class ", "BaseModel", ": str", ": int", ": float", ": bool", ": Optional", ": list", ": List")):
                schema_lines.append(line)
        if schema_lines:
            snippet = "\n".join(schema_lines)
            if schema_total + len(snippet) < schema_budget:
                backend_schemas_parts.append(f"# {fp}\n{snippet}")
                schema_total += len(snippet)
    backend_schemas = "\n\n".join(backend_schemas_parts)

    # Build a summary of ALL pages and their routes for navigation awareness
    all_pages_summary = _build_pages_route_map(pages)

    for filepath, description in frontend_files:
        is_update = filepath in generated_code
        action = "Updating" if is_update else "Generating"
        trace_logger.act("Frontend Dev", f"{action} {filepath}")

        context_files = _build_frontend_context(filepath, generated_code, max_chars=20000)

        # Extract the SPECIFIC page spec for this file
        page_spec_section = _get_page_spec(filepath, pages, entities)

        # If file already exists (from a previous sprint), include its current code
        existing_code_section = ""
        if is_update:
            existing_code_section = (
                f"\nCURRENT CODE for {filepath} (from previous sprint — "
                f"you MUST keep all existing functionality and ADD the new parts):\n"
                f"```typescript\n{generated_code[filepath]}\n```\n"
            )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=(
                f"{'UPDATE' if is_update else 'Generate'} the file: {filepath}\n"
                f"Description: {description}\n\n"
                f"{page_spec_section}"
                f"Entities (data models):\n{json.dumps(entities, indent=2)}\n\n"
                f"{route_summary}\n\n"
                f"{all_pages_summary}\n\n"
                f"Backend Pydantic schemas (for TypeScript type matching):\n"
                f"{backend_schemas or '(not yet generated)'}\n\n"
                f"{existing_code_section}\n"
                f"Already generated frontend files:\n{context_files or '(none yet)'}\n\n"
                f"Return ONLY the complete source code for {filepath}."
            )),
        ]

        response = llm.invoke(messages)
        code = _clean_code(response.content, filepath)
        generated_code[filepath] = code

        trace_logger.reason("Frontend Dev", f"Generated {filepath} ({len(code)} chars)")

    return {**state, "generated_code": generated_code}


@traced("fix_frontend_dev", "agent")
def fix_frontend_dev(state: ProjectState) -> ProjectState:
    """Fix frontend files based on reviewer errors — only files mentioned in errors."""
    errors = state.get("errors", [])
    if not errors:
        return state

    # Filter to only frontend-related errors
    frontend_errors = [e for e in errors if "frontend/" in e]
    if not frontend_errors:
        return state

    trace_logger.plan("Frontend Dev", f"Fixing {len(frontend_errors)} frontend error(s)")

    generated_code = dict(state.get("generated_code", {}))
    llm = get_code_llm()

    # Extract specific files mentioned in errors
    files_to_fix: dict[str, list[str]] = {}
    for error in frontend_errors:
        for filepath in generated_code:
            if filepath.startswith("frontend/") and filepath in error:
                files_to_fix.setdefault(filepath, []).append(error)

    if not files_to_fix:
        trace_logger.reason("Frontend Dev", "No specific frontend files identified in errors")
        return state

    for filepath, file_errors in files_to_fix.items():
        trace_logger.act("Frontend Dev", f"Fixing {filepath} ({len(file_errors)} error(s))")

        current_code = generated_code.get(filepath, "")
        context_files = _build_frontend_context(filepath, generated_code, max_chars=15000)

        error_list = "\n".join(f"- {e}" for e in file_errors)

        messages = [
            SystemMessage(content=FIX_PROMPT),
            HumanMessage(content=(
                f"File to fix: {filepath}\n\n"
                f"Current code:\n```typescript\n{current_code}\n```\n\n"
                f"Errors in this file:\n{error_list}\n\n"
                f"Other project files for context:\n{context_files or '(none)'}\n\n"
                f"Return ONLY the corrected source code for {filepath}."
            )),
        ]

        response = llm.invoke(messages)
        code = _clean_code(response.content, filepath)
        generated_code[filepath] = code

        trace_logger.reason("Frontend Dev", f"Fixed {filepath}")

    return {**state, "generated_code": generated_code}


def _build_pages_route_map(pages: list[dict]) -> str:
    """Build a summary of all pages and their routes so the LLM knows what exists.

    This lets each page component know about ALL other pages, enabling it to add
    proper navigation links (<Link>, navigate()) to related pages.
    """
    if not pages:
        return ""

    lines = [
        "ALL PAGES & ROUTES IN THIS APPLICATION:",
        "Every route below MUST be reachable from at least one other page.",
        "On list pages: add View/Edit/Delete action buttons per item.",
        "On form pages: after submit, navigate back to the list or detail page.",
        "On detail pages: add an Edit button linking to the edit page.",
        "Use <Link to=\"...\"> from react-router-dom for navigation.",
        "",
    ]
    for page in pages:
        name = page.get("name", "Unknown")
        route = page.get("route", "/")
        desc = page.get("description", "")
        lines.append(f"  - {name} → {route}" + (f"  ({desc})" if desc else ""))

    return "\n".join(lines)


def _get_page_spec(filepath: str, pages: list[dict], entities: list[dict]) -> str:
    """Extract the specific page spec for a given file from the architecture.

    Instead of dumping ALL pages to the LLM, find the exact spec for the page
    being generated so the developer has a precise blueprint.
    """
    import os

    basename = os.path.basename(filepath).replace(".tsx", "").replace(".ts", "")

    # For page files: match by page name
    for page in pages:
        page_name = page.get("name", "")
        if page_name == basename:
            api_calls = page.get("api_calls", [])
            components = page.get("components_needed", [])
            state_vars = page.get("state", [])
            route = page.get("route", "")

            return (
                f"PAGE SPECIFICATION (from architect — follow this EXACTLY):\n"
                f"  Page: {page_name}\n"
                f"  Route: {route}\n"
                f"  Description: {page.get('description', '')}\n"
                f"  API calls to make: {', '.join(api_calls)}\n"
                f"  Components needed: {', '.join(components)}\n"
                f"  React state variables: {', '.join(state_vars)}\n\n"
            )

    # For App.tsx: provide all pages summary for routing
    if basename == "App":
        all_routes = []
        for page in pages:
            all_routes.append(f"  {page.get('route', '/')} → {page.get('name', '?')}")
        return (
            f"APP.TSX ROUTING — Define routes for ALL these pages:\n"
            + "\n".join(all_routes) + "\n\n"
        )

    # For api.ts: no specific page spec needed (uses route_summary)
    return ""


def _build_frontend_route_context(generated_code: dict[str, str]) -> str:
    """Build a clear API contract for the frontend dev from actual backend code.

    Parses main.py prefixes + route files to compute final URLs.
    Handles multiple import patterns:
    - from app.routes.auth import router as auth_router
    - from app.routes import auth  (+  include_router(auth.router, ...))
    """
    import re as _re

    main_code = generated_code.get("backend/app/main.py", "")
    if not main_code:
        return "BACKEND API ROUTES: (not yet generated)"

    # Map: module_name → prefix
    module_to_prefix: dict[str, str] = {}

    # Pattern 1: from app.routes.X import router as Y
    module_to_var: dict[str, str] = {}
    for match in _re.finditer(
        r'from\s+app\.routes\.(\w+)\s+import\s+router\s+as\s+(\w+)', main_code
    ):
        module_to_var[match.group(1)] = match.group(2)

    # Pattern 2: from app.routes import X (module import)
    for match in _re.finditer(
        r'from\s+app\.routes\s+import\s+(\w+)', main_code
    ):
        mod = match.group(1)
        if mod not in module_to_var:
            module_to_var[mod] = f"{mod}.router"

    # Extract: include_router(Y, prefix="/api/...") or include_router(X.router, prefix=...)
    for match in _re.finditer(
        r'include_router\(\s*([a-zA-Z_.]+).*?prefix\s*=\s*["\']([^"\']+)["\']',
        main_code, _re.DOTALL
    ):
        var_ref = match.group(1)
        prefix = match.group(2)
        for mod, var in module_to_var.items():
            if var == var_ref or var_ref == f"{mod}.router" or var_ref == mod:
                module_to_prefix[mod] = prefix
                break
        else:
            for mod, var in module_to_var.items():
                if var_ref == var:
                    module_to_prefix[mod] = prefix
                    break

    routes: list[str] = []
    for module in module_to_var:
        prefix = module_to_prefix.get(module, "")
        route_file = f"backend/app/routes/{module}.py"
        code = generated_code.get(route_file, "")
        if not code:
            continue

        for match in _re.finditer(
            r'@router\.(get|post|put|patch|delete)\(\s*["\'](/[^"\']*)["\']', code
        ):
            method = match.group(1).upper()
            path = match.group(2)
            full_path = prefix + path
            # Strip the /api prefix because the axios baseURL already includes it
            if full_path.startswith("/api"):
                display_path = full_path[4:]
            else:
                display_path = full_path
            routes.append(f"  {method} {display_path}")

    if not routes:
        return "BACKEND API ROUTES: (not yet generated)"

    return (
        "BACKEND API ROUTES — In api.ts the axios baseURL is 'http://localhost:8000/api'.\n"
        "So use ONLY the path AFTER /api in your axios calls. For example:\n"
        "  api.get('/tasks')  — NOT api.get('/api/tasks')\n"
        "  api.post('/auth/register', data)  — NOT api.post('/api/auth/register', data)\n\n"
        "Available endpoints (paths are already relative to /api):\n"
        + "\n".join(routes)
    )


def _build_frontend_context(
    current_filepath: str,
    generated_code: dict[str, str],
    max_chars: int = 20000,
) -> str:
    """Build a size-limited context string from generated frontend files.

    Prioritizes: api.ts (always full), App.tsx, then pages in same dir, then rest.
    """
    current_dir = "/".join(current_filepath.split("/")[:-1])

    # Categorize by relevance
    api_files: list[tuple[str, str]] = []
    app_files: list[tuple[str, str]] = []
    same_dir: list[tuple[str, str]] = []
    other_files: list[tuple[str, str]] = []

    for fp, code in generated_code.items():
        if fp == current_filepath or not fp.startswith("frontend/"):
            continue
        basename = fp.split("/")[-1]
        fp_dir = "/".join(fp.split("/")[:-1])

        if "api.ts" in basename:
            api_files.append((fp, code))
        elif basename == "App.tsx":
            app_files.append((fp, code))
        elif fp_dir == current_dir:
            same_dir.append((fp, code))
        else:
            other_files.append((fp, code))

    parts: list[str] = []
    total = 0

    for group in [api_files, app_files, same_dir, other_files]:
        for fp, code in group:
            if total >= max_chars:
                break
            remaining = max_chars - total
            if len(code) > remaining:
                snippet = code[:remaining] + "\n// ... (truncated)"
            else:
                snippet = code
            parts.append(f"// === {fp} ===\n{snippet}")
            total += len(snippet)

    return "\n\n".join(parts) if parts else "(none yet)"


def _clean_code(raw: str, filepath: str) -> str:
    """Remove markdown fences from LLM output."""
    code = raw.strip()
    for lang in ("typescript", "tsx", "jsx", "javascript", "json", "css", "html"):
        if code.startswith(f"```{lang}"):
            code = code[len(f"```{lang}"):].strip()
            break
    else:
        if code.startswith("```"):
            code = code[3:].strip()
    if code.endswith("```"):
        code = code[:-3].strip()
    return code
