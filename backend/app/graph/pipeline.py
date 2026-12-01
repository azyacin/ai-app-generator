"""LangGraph pipeline — Multi-Agent orchestration with sprint-based development."""

from __future__ import annotations

import json
import os
import re

from langgraph.graph import END, StateGraph
from rich.console import Console

from app.agents.architect import run_architect
from app.agents.backend_dev import fix_backend_dev, run_backend_dev
from app.agents.devops_agent import devops_init, devops_commit, devops_finalize
from app.agents.doc_agent import run_doc_agent
from app.agents.frontend_dev import fix_frontend_dev, run_frontend_dev
from app.tools.frontend_safeguard import run_frontend_safeguard
# Product Manager merged into Architect — no separate PM agent
from app.agents.reviewer import run_reviewer
from app.agents.sprint_planner import run_sprint_planner
from app.agents.test_agent import run_test_agent
from app.tools.api_coherence import check_api_coherence
from app.tools.consistency_checker import run_consistency_checker
from app.config import DEFAULT_OUTPUT_DIR, MAX_QA_ITERATIONS
from app.models.state import ProjectState
from app.services.observability import traced
from app.services.tracing import trace_logger

console = Console()


# ---------------------------------------------------------------------------
# Initial setup (runs once, before sprints)
# ---------------------------------------------------------------------------

def _initial_setup(state: ProjectState) -> ProjectState:
    """Create the repo directory and initialize state for sprint loop."""
    architecture = state.get("architecture", {})
    app_name = architecture.get("app_name", "web-app")
    repo_path = os.path.join(os.path.abspath(DEFAULT_OUTPUT_DIR), app_name)

    # Create base directory structure
    dirs = [
        "backend/app/routes",
        "backend/app/models",
        "backend/app/services",
        "frontend/src/components",
        "frontend/src/pages",
        "frontend/src/services",
    ]
    for module in architecture.get("modules", []):
        for fpath in module.get("files", []):
            dirname = os.path.dirname(fpath)
            if dirname:
                dirs.append(dirname)

    for d in sorted(set(dirs)):
        os.makedirs(os.path.join(repo_path, d), exist_ok=True)

    return {
        **state,
        "repo_path": repo_path,
        "generated_code": {},
        "errors": [],
        "iteration_count": 0,
    }


# ---------------------------------------------------------------------------
# Sprint file setup (runs at the start of each sprint)
# ---------------------------------------------------------------------------

def _setup_sprint_files(state: ProjectState) -> ProjectState:
    """Build file list for the CURRENT sprint only."""
    architecture = state.get("architecture", {})
    sprints = state.get("sprints", [])
    current_idx = state.get("current_sprint_index", 0)
    generated_code = dict(state.get("generated_code", {}))

    if not sprints or current_idx >= len(sprints):
        trace_logger.reason("Setup", "No sprint to set up")
        return {**state, "files_to_generate": [], "errors": [], "iteration_count": 0}

    sprint = sprints[current_idx]
    sprint_modules = set(sprint.get("module_names", []))
    sprint_pages = set(sprint.get("page_names", []))

    trace_logger.plan(
        "Setup",
        f"Sprint {current_idx + 1}/{len(sprints)}: '{sprint.get('name', '?')}' — "
        f"modules: {sprint_modules}, pages: {sprint_pages}",
    )
    # Send current sprint index to frontend in real-time
    trace_logger.send_data("current_sprint_index", current_idx)

    # Priority order for file generation
    priority_order = [
        "database.py", "config.py", "models/", "schemas",
        "routes/", "services/", "main.py",
        "api.ts", "pages/", "components/", "App.tsx",
    ]

    seen: set[str] = set()
    sprint_files: list[tuple[str, str]] = []

    # Collect files from modules assigned to this sprint
    for module in architecture.get("modules", []):
        name = module.get("name", "unknown")
        if name not in sprint_modules:
            continue

        desc = module.get("description", "")
        endpoints = module.get("endpoints", [])
        ep_desc = ", ".join(f"{e.get('method')} {e.get('path')}" for e in endpoints) if endpoints else "none"

        for fpath in module.get("files", []):
            if fpath.endswith("/") or fpath in seen:
                continue
            seen.add(fpath)
            sprint_files.append((fpath, f"Module '{name}': {desc}. Endpoints: {ep_desc}"))

    # Collect pages assigned to this sprint
    for page in architecture.get("pages", []):
        page_name = page.get("name", "Page")
        if page_name not in sprint_pages:
            continue
        page_file = f"frontend/src/pages/{page_name}.tsx"
        if page_file not in seen:
            seen.add(page_file)
            sprint_files.append((page_file, f"Page: {page.get('description', page_name)}"))

    # Integration files: always include main.py, App.tsx, api.ts
    # These need to be updated every sprint to include new routes/pages
    has_backend = any(f.startswith("backend/") for f in seen)
    has_frontend = bool(sprint_pages) or any(f.startswith("frontend/") for f, _ in sprint_files)

    if has_backend and "backend/app/main.py" not in seen:
        # Build description listing ALL modules done so far + this sprint
        all_done_modules = set()
        for i in range(current_idx + 1):
            all_done_modules.update(sprints[i].get("module_names", []))

        all_endpoints = []
        for module in architecture.get("modules", []):
            if module.get("name") in all_done_modules:
                all_endpoints.extend(module.get("endpoints", []))

        if "backend/app/main.py" in generated_code:
            desc = f"UPDATE main.py: add routers for new modules {sprint_modules}. All endpoints so far: {json.dumps(all_endpoints)}"
        else:
            desc = f"FastAPI main app. Include routers for: {json.dumps(all_endpoints)}"
        seen.add("backend/app/main.py")
        sprint_files.append(("backend/app/main.py", desc))

    if has_frontend:
        # api.ts: include API functions for all endpoints done so far
        all_done_modules = set()
        for i in range(current_idx + 1):
            all_done_modules.update(sprints[i].get("module_names", []))

        all_endpoints = []
        for module in architecture.get("modules", []):
            if module.get("name") in all_done_modules:
                all_endpoints.extend(module.get("endpoints", []))

        if "frontend/src/services/api.ts" not in seen:
            if "frontend/src/services/api.ts" in generated_code:
                desc = f"UPDATE api.ts: add API functions for new endpoints. All endpoints: {json.dumps(all_endpoints)}"
            else:
                desc = f"Axios API service. Endpoints: {json.dumps(all_endpoints)}"
            seen.add("frontend/src/services/api.ts")
            sprint_files.append(("frontend/src/services/api.ts", desc))

        # App.tsx: include routes for all pages done so far
        all_done_pages = set()
        for i in range(current_idx + 1):
            all_done_pages.update(sprints[i].get("page_names", []))

        all_pages = [p for p in architecture.get("pages", []) if p.get("name") in all_done_pages]

        if "frontend/src/App.tsx" not in seen:
            if "frontend/src/App.tsx" in generated_code:
                desc = f"UPDATE App.tsx: add routes for new pages {sprint_pages}. All pages: {json.dumps(all_pages)}"
            else:
                desc = f"Main App with routes: {json.dumps(all_pages)}"
            seen.add("frontend/src/App.tsx")
            sprint_files.append(("frontend/src/App.tsx", desc))

    # Sort by priority
    def sort_key(item: tuple[str, str]) -> int:
        path = item[0]
        for i, pattern in enumerate(priority_order):
            if pattern in path:
                return i
        return len(priority_order)

    sprint_files.sort(key=sort_key)

    trace_logger.plan(
        "Setup",
        f"Sprint {current_idx + 1} file list: {len(sprint_files)} files",
        data={"files": [f[0] for f in sprint_files]},
    )

    return {
        **state,
        "files_to_generate": sprint_files,
        "errors": [],
        "iteration_count": 0,
        "generated_code": generated_code,
    }


# ---------------------------------------------------------------------------
# Import resolvers (unchanged logic)
# ---------------------------------------------------------------------------

def _resolve_missing_imports(state: ProjectState) -> ProjectState:
    """Scan generated TS/TSX files for local imports that reference missing files.

    If App.tsx imports './components/Navbar' but that file doesn't exist,
    generate it automatically via LLM.
    """
    generated_code = dict(state.get("generated_code", {}))
    architecture = state.get("architecture", {})

    existing_frontend = set()
    for fp in generated_code:
        if fp.startswith("frontend/"):
            existing_frontend.add(fp)
            for ext in (".tsx", ".ts", ".jsx", ".js"):
                if fp.endswith(ext):
                    existing_frontend.add(fp[: -len(ext)])

    import_pattern = re.compile(
        r'''(?:import\s+.*?\s+from\s+['"](\.\.?/[^'"]+)['"]|import\s+['"](\.\.?/[^'"]+)['"])'''
    )

    missing_files: dict[str, str] = {}

    for filepath, code in list(generated_code.items()):
        if not filepath.startswith("frontend/") or not filepath.endswith((".ts", ".tsx")):
            continue

        file_dir = os.path.dirname(filepath)

        for match in import_pattern.finditer(code):
            import_path = match.group(1) or match.group(2)
            resolved = os.path.normpath(os.path.join(file_dir, import_path))

            found = False
            for ext in ("", ".tsx", ".ts", ".jsx", ".js", "/index.tsx", "/index.ts"):
                if resolved + ext in existing_frontend or resolved in existing_frontend:
                    found = True
                    break

            if not found:
                component_name = os.path.basename(import_path)
                if component_name[0].isupper():
                    resolved_with_ext = resolved + ".tsx"
                else:
                    resolved_with_ext = resolved + ".ts"

                missing_files[resolved_with_ext] = (
                    f"Component imported by {filepath} as '{import_path}'. "
                    f"Create this file to match the import."
                )

    if not missing_files:
        trace_logger.reason("Import Resolver", "No missing imports detected")
        return {**state, "generated_code": generated_code}

    trace_logger.plan(
        "Import Resolver",
        f"Generating {len(missing_files)} missing imported file(s): {list(missing_files.keys())}",
    )

    from langchain_core.messages import HumanMessage, SystemMessage
    from app.agents.llm import get_code_llm
    from app.agents.frontend_dev import _clean_code

    llm = get_code_llm()
    pages = architecture.get("pages", [])
    entities = architecture.get("entities", [])

    for filepath, description in missing_files.items():
        trace_logger.act("Import Resolver", f"Generating missing file: {filepath}")

        importers_code = "\n\n".join(
            f"// === {fp} ===\n{code}"
            for fp, code in generated_code.items()
            if fp.startswith("frontend/") and fp.endswith((".ts", ".tsx"))
        )

        messages = [
            SystemMessage(content=(
                "You are a senior React/TypeScript developer.\n"
                "Generate a React component file that satisfies the imports referencing it.\n"
                "Look at the importing files to understand what props and exports are expected.\n\n"
                "RULES:\n"
                "- Return ONLY the source code — no markdown, no ``` fences\n"
                "- Use TypeScript with proper types\n"
                "- Use Tailwind CSS for styling\n"
                "- Export the component as default export\n"
                "- Match the expected interface from the importing files\n"
            )),
            HumanMessage(content=(
                f"Generate: {filepath}\n"
                f"Description: {description}\n\n"
                f"Entities: {json.dumps(entities, indent=2)}\n"
                f"Pages: {json.dumps(pages, indent=2)}\n\n"
                f"Project files that import or relate to this component:\n{importers_code}\n\n"
                f"Return ONLY the source code for {filepath}."
            )),
        ]

        response = llm.invoke(messages)
        code = _clean_code(response.content, filepath)
        generated_code[filepath] = code

        existing_frontend.add(filepath)
        for ext in (".tsx", ".ts"):
            if filepath.endswith(ext):
                existing_frontend.add(filepath[: -len(ext)])

        trace_logger.reason("Import Resolver", f"Generated {filepath} ({len(code)} chars)")

    return {**state, "generated_code": generated_code}


def _build_api_contract(state: ProjectState) -> ProjectState:
    """Extract a structured API contract from backend code.

    Parses main.py and route files to produce a list of endpoints:
    [{"method": "POST", "path": "/auth/register", "body": "username, password", "response": "User"}]

    This contract is passed to the frontend dev so it knows EXACTLY what to call.
    """
    trace_logger.act("API Contract", "Extracting API contract from backend code")
    generated_code = state.get("generated_code", {})
    main_code = generated_code.get("backend/app/main.py", "")
    if not main_code:
        trace_logger.reason("API Contract", "No main.py found — empty API contract")
        return {**state, "api_contract": []}

    # Map module → prefix (same dual-pattern logic)
    module_to_var: dict[str, str] = {}
    module_to_prefix: dict[str, str] = {}

    for match in re.finditer(
        r'from\s+app\.routes\.(\w+)\s+import\s+router\s+as\s+(\w+)', main_code
    ):
        module_to_var[match.group(1)] = match.group(2)
    for match in re.finditer(
        r'from\s+app\.routes\s+import\s+(\w+)', main_code
    ):
        mod = match.group(1)
        if mod not in module_to_var:
            module_to_var[mod] = f"{mod}.router"

    for match in re.finditer(
        r'include_router\(\s*([a-zA-Z_.]+).*?prefix\s*=\s*["\']([^"\']+)["\']',
        main_code, re.DOTALL
    ):
        var_ref = match.group(1)
        prefix = match.group(2)
        for mod, var in module_to_var.items():
            if var == var_ref or var_ref == f"{mod}.router" or var_ref == mod:
                module_to_prefix[mod] = prefix
                break

    # Extract endpoints from each route file
    endpoints: list[dict[str, str]] = []
    for module in module_to_var:
        prefix = module_to_prefix.get(module, "")
        route_file = f"backend/app/routes/{module}.py"
        code = generated_code.get(route_file, "")
        if not code:
            continue

        # Find each @router.method("/path") and the function below it
        for match in re.finditer(
            r'@router\.(get|post|put|patch|delete)\(\s*["\'](/[^"\']*)["\']'
            r'.*?\ndef\s+\w+\(([^)]*)\)',
            code, re.DOTALL
        ):
            method = match.group(1).upper()
            path = match.group(2)
            full_path = prefix + path
            params = match.group(3)

            # Extract Pydantic body param (e.g., "data: UserCreate")
            body_params = []
            for p in params.split(","):
                p = p.strip()
                if ":" in p and "Depends" not in p and "db" not in p.lower() and "request" not in p.lower():
                    name_type = p.split(":")
                    if len(name_type) == 2:
                        ptype = name_type[1].strip()
                        if ptype[0].isupper() and ptype not in ("Session", "str", "int", "float"):
                            body_params.append(ptype)

            # Strip /api prefix for frontend (axios baseURL already has /api)
            frontend_path = full_path[4:] if full_path.startswith("/api") else full_path

            endpoints.append({
                "method": method,
                "path": frontend_path,
                "full_path": full_path,
                "body": body_params[0] if body_params else "",
                "module": module,
            })

    if endpoints:
        trace_logger.reason(
            "API Contract",
            f"API contract: {len(endpoints)} endpoint(s) extracted",
        )

    return {**state, "api_contract": endpoints}


def _resolve_python_imports(state: ProjectState) -> ProjectState:
    """Fix Python import issues automatically without LLM.

    Handles three common cases:
    1. Misplaced stdlib names imported from wrong packages (e.g. Optional from pydantic)
    2. 'from app.models import User' when User is in app.models.user
       -> Rewrites to 'from app.models.user import User'
    3. Generates __init__.py with re-exports so package imports work
    """
    import ast as _ast

    generated_code = dict(state.get("generated_code", {}))
    fixes_applied = 0

    # Phase -1: Replace passlib/bcrypt with hashlib (passlib is unmaintained and crashes)
    for filepath in list(generated_code.keys()):
        if not filepath.startswith("backend/") or not filepath.endswith(".py"):
            continue

        code = generated_code[filepath]
        if "passlib" not in code and "bcrypt" not in code.split("import")[0] if "import" in code else True:
            continue

        original = code
        has_passlib = "passlib" in code
        has_bcrypt_import = bool(re.search(r'(?:from\s+bcrypt|import\s+bcrypt)', code))

        if not has_passlib and not has_bcrypt_import:
            continue

        # Remove passlib/bcrypt imports
        code = re.sub(r'from\s+passlib\.context\s+import\s+CryptContext\s*\n', '', code)
        code = re.sub(r'from\s+passlib\.\w+\s+import\s+[^\n]+\n', '', code)
        code = re.sub(r'import\s+passlib[^\n]*\n', '', code)
        code = re.sub(r'from\s+bcrypt\s+import\s+[^\n]+\n', '', code)
        code = re.sub(r'import\s+bcrypt[^\n]*\n', '', code)

        # Remove CryptContext declaration
        code = re.sub(r'pwd_context\s*=\s*CryptContext\([^)]*\)\s*\n', '', code)

        # Add hashlib-based implementation if hash/verify functions are used
        needs_hash = "hash_password" in code or "get_password_hash" in code or "pwd_context.hash" in code
        needs_verify = "verify_password" in code or "pwd_context.verify" in code

        if needs_hash or needs_verify:
            # Add imports at top
            if "import hashlib" not in code:
                code = "import hashlib\nimport secrets\n" + code

            # Add helper functions after imports (find last import line)
            last_import = 0
            for m in re.finditer(r'^(?:from|import)\s+.+$', code, re.MULTILINE):
                last_import = m.end()

            helpers = ""
            if needs_hash:
                helpers += (
                    "\n\ndef hash_password(password: str) -> str:"
                    "\n    salt = secrets.token_hex(16)"
                    "\n    hashed = hashlib.sha256((password + salt).encode()).hexdigest()"
                    "\n    return f\"{salt}:{hashed}\"\n"
                )
            if needs_verify:
                helpers += (
                    "\n\ndef verify_password(password: str, stored: str) -> bool:"
                    "\n    if ':' not in stored:"
                    "\n        return False"
                    "\n    salt, hashed = stored.split(':', 1)"
                    "\n    return hashlib.sha256((password + salt).encode()).hexdigest() == hashed\n"
                )

            if last_import:
                code = code[:last_import] + helpers + code[last_import:]

        # Replace pwd_context.hash() calls
        code = re.sub(r'pwd_context\.hash\(([^)]+)\)', r'hash_password(\1)', code)
        code = re.sub(r'get_password_hash\(([^)]+)\)', r'hash_password(\1)', code)

        # Replace pwd_context.verify() calls
        code = re.sub(r'pwd_context\.verify\(([^,]+),\s*([^)]+)\)', r'verify_password(\1, \2)', code)

        # Remove old wrapper functions that now just delegate (would cause infinite recursion)
        # e.g. "def verify_password(...): return pwd_context.verify(...)" became
        #      "def verify_password(...): return verify_password(...)" → infinite recursion
        code = re.sub(
            r'def\s+verify_password\([^)]*\)\s*->[^:]*:\s*\n\s+return\s+verify_password\([^)]*\)\s*\n',
            '', code
        )
        code = re.sub(
            r'def\s+hash_password\([^)]*\)\s*->[^:]*:\s*\n\s+return\s+hash_password\([^)]*\)\s*\n',
            '', code
        )
        # Also handle without return type hint
        code = re.sub(
            r'def\s+verify_password\([^)]*\):\s*\n\s+return\s+verify_password\([^)]*\)\s*\n',
            '', code
        )
        code = re.sub(
            r'def\s+hash_password\([^)]*\):\s*\n\s+return\s+hash_password\([^)]*\)\s*\n',
            '', code
        )
        # Also remove get_password_hash wrapper
        code = re.sub(
            r'def\s+get_password_hash\([^)]*\)[^:]*:\s*\n\s+return\s+hash_password\([^)]*\)\s*\n',
            '', code
        )

        if code != original:
            generated_code[filepath] = code
            fixes_applied += 1
            trace_logger.act(
                "Import Fixer",
                f"Replaced passlib/bcrypt with hashlib in {filepath}",
            )

    # Phase 0: Fix misplaced stdlib/typing names
    _TYPING_NAMES = {
        "Optional", "List", "Dict", "Set", "Tuple", "Union", "Any",
        "Sequence", "Mapping", "Callable", "Iterator", "Generator",
        "Type", "ClassVar", "Final", "Literal", "Annotated",
        "TypeVar", "Generic", "Protocol", "runtime_checkable",
    }

    for filepath in list(generated_code.keys()):
        if not filepath.startswith("backend/") or not filepath.endswith(".py"):
            continue

        code = generated_code[filepath]
        new_code = code

        for match in re.finditer(
            r'^(from\s+(\S+)\s+import\s+)([^#\n]+)', code, re.MULTILINE
        ):
            source_module = match.group(2)
            names_str = match.group(3)

            if source_module == "typing":
                continue

            names = [n.strip() for n in names_str.split(",")]
            names = [n for n in names if n]

            typing_names = [n for n in names if n.split(" as ")[0].strip() in _TYPING_NAMES]
            legit_names = [n for n in names if n.split(" as ")[0].strip() not in _TYPING_NAMES]

            if not typing_names:
                continue

            old_line = match.group(0)
            new_lines = []
            if legit_names:
                new_lines.append(f"from {source_module} import {', '.join(legit_names)}")
            new_lines.append(f"from typing import {', '.join(typing_names)}")

            new_code = new_code.replace(old_line, "\n".join(new_lines), 1)
            trace_logger.act(
                "Import Fixer",
                f"Moved {typing_names} from '{source_module}' to 'typing' in {filepath}",
            )

        # Merge multiple "from typing import" lines into one
        if new_code != code:
            typing_imports: list[str] = []
            lines = new_code.split("\n")
            other_lines: list[str | None] = []
            first_typing_idx = None
            for line in lines:
                m = re.match(r'^from\s+typing\s+import\s+(.+)$', line)
                if m:
                    if first_typing_idx is None:
                        first_typing_idx = len(other_lines)
                        other_lines.append(None)  # placeholder
                    for name in m.group(1).split(","):
                        name = name.strip()
                        if name and name not in typing_imports:
                            typing_imports.append(name)
                else:
                    other_lines.append(line)

            if typing_imports and first_typing_idx is not None:
                other_lines[first_typing_idx] = f"from typing import {', '.join(typing_imports)}"
                new_code = "\n".join(l for l in other_lines if l is not None)

            generated_code[filepath] = new_code

    # ── Phase A: Fix SQLAlchemy relationship() string mismatches ──
    sqlalchemy_classes: dict[str, str] = {}  # class_name -> filepath

    for filepath, code in generated_code.items():
        if not filepath.startswith("backend/") or not filepath.endswith(".py"):
            continue
        try:
            tree = _ast.parse(code)
            for node in _ast.walk(tree):
                if isinstance(node, _ast.ClassDef):
                    for base in node.bases:
                        base_name = None
                        if isinstance(base, _ast.Name):
                            base_name = base.id
                        elif isinstance(base, _ast.Attribute):
                            base_name = base.attr
                        if base_name == "Base":
                            sqlalchemy_classes[node.name] = filepath
        except SyntaxError:
            pass

    if sqlalchemy_classes:
        class_names = set(sqlalchemy_classes.keys())
        class_names_lower = {name.lower(): name for name in class_names}

        rel_pattern = re.compile(r'relationship\(\s*["\']([^"\']+)["\']')

        for filepath in list(generated_code.keys()):
            if not filepath.startswith("backend/") or not filepath.endswith(".py"):
                continue
            code = generated_code[filepath]
            new_code = code

            for match in rel_pattern.finditer(code):
                ref_name = match.group(1)
                if ref_name in class_names:
                    continue  # already correct

                # Try fuzzy match
                actual = None
                ref_lower = ref_name.lower()

                # Case-insensitive exact match
                if ref_lower in class_names_lower:
                    actual = class_names_lower[ref_lower]
                else:
                    # Try stripping/adding "Model" suffix
                    for candidate in class_names:
                        if candidate.lower().replace("model", "") == ref_lower.replace("model", ""):
                            actual = candidate
                            break
                    # Try singular/plural
                    if not actual:
                        for candidate in class_names:
                            if (ref_lower.rstrip("s") == candidate.lower()
                                    or ref_lower == candidate.lower() + "s"):
                                actual = candidate
                                break

                if actual:
                    old_str = match.group(0)
                    new_str = old_str.replace(ref_name, actual)
                    new_code = new_code.replace(old_str, new_str, 1)
                    fixes_applied += 1
                    trace_logger.act(
                        "Import Fixer",
                        f"Fixed relationship(\"{ref_name}\") -> relationship(\"{actual}\") in {filepath}",
                    )

            if new_code != code:
                generated_code[filepath] = new_code

    # Build module map
    module_names: dict[str, set[str]] = {}

    for filepath, code in generated_code.items():
        if not filepath.startswith("backend/") or not filepath.endswith(".py"):
            continue

        module = filepath.replace("backend/", "").replace("/", ".").replace(".py", "")
        defined = set()

        try:
            tree = _ast.parse(code)
            for node in _ast.iter_child_nodes(tree):
                if isinstance(node, (_ast.ClassDef, _ast.FunctionDef, _ast.AsyncFunctionDef)):
                    defined.add(node.name)
                elif isinstance(node, _ast.Assign):
                    for target in node.targets:
                        if isinstance(target, _ast.Name):
                            defined.add(target.id)
        except SyntaxError:
            pass

        module_names[module] = defined

    # Fix broken app.* imports

    for filepath in list(generated_code.keys()):
        if not filepath.startswith("backend/") or not filepath.endswith(".py"):
            continue

        code = generated_code[filepath]
        new_code = code

        for match in re.finditer(
            r'from\s+(app\.[a-zA-Z_.]+)\s+import\s+([^#\n]+)', code
        ):
            import_module = match.group(1)
            names_str = match.group(2).strip().rstrip("\\")
            names = [n.strip().split(" as ")[0].strip() for n in names_str.split(",")]
            names = [n for n in names if n and n != "*"]

            available = module_names.get(import_module, set())
            missing_names = [n for n in names if n not in available]

            if not missing_names:
                continue

            for name in missing_names:
                found_in = None
                for mod_path, mod_names in module_names.items():
                    if mod_path.startswith(import_module + ".") and name in mod_names:
                        found_in = mod_path
                        break

                if found_in:
                    old_import = match.group(0)

                    if len(names) == 1:
                        new_import = f"from {found_in} import {names_str}"
                        new_code = new_code.replace(old_import, new_import, 1)
                        fixes_applied += 1
                        trace_logger.act(
                            "Import Fixer",
                            f"Fixed: {old_import.strip()} -> {new_import.strip()} in {filepath}",
                        )
                    else:
                        existing_names = [n for n in names if n in available]
                        moved_names = [n for n in names if n not in available]

                        new_lines = []
                        if existing_names:
                            new_lines.append(f"from {import_module} import {', '.join(existing_names)}")

                        moved_by_module: dict[str, list[str]] = {}
                        for mn in moved_names:
                            for mod_path, mod_names in module_names.items():
                                if mod_path.startswith(import_module + ".") and mn in mod_names:
                                    moved_by_module.setdefault(mod_path, []).append(mn)
                                    break

                        for mod, mod_moved_names in moved_by_module.items():
                            new_lines.append(f"from {mod} import {', '.join(mod_moved_names)}")

                        if new_lines:
                            new_code = new_code.replace(old_import, "\n".join(new_lines), 1)
                            fixes_applied += 1

        if new_code != code:
            generated_code[filepath] = new_code

    # ── Phase C: Generate/fix __init__.py re-exports — export ALL model classes ──
    packages: dict[str, list[tuple[str, set[str]]]] = {}
    for mod_path, names in module_names.items():
        parts = mod_path.split(".")
        if len(parts) >= 3:
            pkg = ".".join(parts[:-1])
            packages.setdefault(pkg, []).append((mod_path, names))

    for pkg, submodules in packages.items():
        init_filepath = "backend/" + pkg.replace(".", "/") + "/__init__.py"
        current_init = generated_code.get(init_filepath, "")

        # Build the COMPLETE set of re-exports needed
        needed_exports: dict[str, list[str]] = {}
        for submod, names in submodules:
            public_names = [n for n in names if n[0].isupper() or not n.startswith("_")]
            if public_names:
                needed_exports[submod] = sorted(public_names)

        if not needed_exports:
            continue

        # Parse what's already exported
        already_exported = set()
        for m in re.finditer(r'from\s+\S+\s+import\s+([^#\n]+)', current_init):
            for name in m.group(1).split(","):
                already_exported.add(name.strip())

        # Check if anything is missing
        all_needed = set()
        for names_list in needed_exports.values():
            all_needed.update(names_list)

        missing = all_needed - already_exported
        if not missing and current_init.strip():
            continue  # already complete

        # Regenerate completely to avoid duplicates
        re_exports = []
        for submod in sorted(needed_exports.keys()):
            names_list = needed_exports[submod]
            re_exports.append(f"from {submod} import {', '.join(names_list)}")

        generated_code[init_filepath] = "\n".join(re_exports) + "\n"
        trace_logger.act(
            "Import Fixer",
            f"Generated {init_filepath} with ALL re-exports from {len(submodules)} submodule(s)",
        )
        fixes_applied += 1

    # ── Phase B: Ensure all model modules imported in main.py BEFORE create_all ──
    main_key = "backend/app/main.py"
    if main_key in generated_code and sqlalchemy_classes:
        main_code = generated_code[main_key]

        # Collect all model module dotted paths
        model_modules = set()
        for class_name, filepath in sqlalchemy_classes.items():
            mod = filepath.replace("backend/", "").replace("/", ".").replace(".py", "")
            model_modules.add(mod)

        # Check which are already imported
        already_imported = set()
        for mod in model_modules:
            escaped = re.escape(mod)
            if re.search(rf'(?:from\s+{escaped}\s+import|import\s+{escaped})', main_code):
                already_imported.add(mod)

        missing_mods = model_modules - already_imported

        if missing_mods:
            import_lines = "\n".join(f"import {mod}" for mod in sorted(missing_mods))

            # Insert BEFORE Base.metadata.create_all line
            create_all_match = re.search(r'^.*Base\.metadata\.create_all.*$', main_code, re.MULTILINE)
            if create_all_match:
                insert_pos = create_all_match.start()
                main_code = (
                    main_code[:insert_pos]
                    + f"# Import all models so SQLAlchemy registers them before create_all\n"
                    + import_lines + "\n"
                    + main_code[insert_pos:]
                )
            else:
                # No create_all found — add imports after last existing import block
                last_import_end = 0
                for m in re.finditer(r'^(?:from|import)\s+.+$', main_code, re.MULTILINE):
                    last_import_end = m.end()
                if last_import_end:
                    main_code = (
                        main_code[:last_import_end]
                        + "\n" + import_lines + "\n"
                        + main_code[last_import_end:]
                    )

            generated_code[main_key] = main_code
            fixes_applied += 1
            trace_logger.act(
                "Import Fixer",
                f"Injected {len(missing_mods)} model import(s) in main.py before create_all: {sorted(missing_mods)}",
            )

    # ── Phase D: Fix app = FastAPI() name conflict ──
    # The package is named "app", so a variable named "app" shadows it.
    # Rename to "application" to avoid the conflict.
    main_key = "backend/app/main.py"
    if main_key in generated_code:
        main_code = generated_code[main_key]
        if re.search(r'\bapp\s*=\s*FastAPI\s*\(', main_code):
            main_code = re.sub(r'\bapp\s*=\s*FastAPI\s*\(', 'application = FastAPI(', main_code)
            # Replace ALL app.xxx method/attribute calls generically
            # Match "app." followed by a word char (method/attribute), but NOT "app.models",
            # "app.routes", "app.database" etc. which are package imports
            _package_submodules = {
                'models', 'routes', 'services', 'database', 'config',
                'schemas', 'main', 'utils', 'core', 'auth', 'deps',
            }

            def _replace_app_ref(m: re.Match) -> str:
                attr = m.group(1)
                if attr in _package_submodules:
                    return m.group(0)  # keep package import as-is
                return f"application.{attr}"

            main_code = re.sub(r'\bapp\.(\w+)', _replace_app_ref, main_code)
            generated_code[main_key] = main_code
            fixes_applied += 1
            trace_logger.act(
                "Import Fixer",
                "Renamed 'app = FastAPI()' to 'application = FastAPI()' to avoid package name conflict",
            )

    if fixes_applied:
        trace_logger.reason("Import Fixer", f"Applied {fixes_applied} automatic fix(es)")
    else:
        trace_logger.reason("Import Fixer", "No Python import fixes needed")

    return {**state, "generated_code": generated_code}


# ---------------------------------------------------------------------------
# Fix loop helpers
# ---------------------------------------------------------------------------

def _fix_code(state: ProjectState) -> ProjectState:
    """Fix code — each fix agent only receives errors for its domain."""
    trace_logger.act("QA Fix", "Sending errors to developers for fixing")
    state = fix_backend_dev(state)
    state = fix_frontend_dev(state)
    return state


def _post_fix_recheck(state: ProjectState) -> ProjectState:
    """Re-run all deterministic fixers after LLM fix to catch reintroduced issues.

    LLM fixes often reintroduce problems like:
    - `from pydantic import Optional` (should be from typing)
    - `app = FastAPI()` (should be application)
    - Missing model imports in main.py
    - Broken cross-file references
    """
    trace_logger.act("QA Fix", "Re-running deterministic fixers after code fix")

    # Re-run frontend safeguard (useParams guards, array init, etc.)
    state = run_frontend_safeguard(state)

    # Re-run consistency checker (cross-file references)
    state = run_consistency_checker(state)

    return state


def _should_retry(state: ProjectState) -> str:
    """After reviewer: retry fix or advance to next sprint."""
    errors = state.get("errors", [])
    iteration_count = state.get("iteration_count", 0)

    if not errors:
        # Compilation passed — move to next sprint (tests run at the end)
        return "next_sprint"

    if iteration_count >= MAX_QA_ITERATIONS:
        trace_logger.reason(
            "QA Fix",
            f"Max iterations ({MAX_QA_ITERATIONS}) reached with {len(errors)} remaining error(s) — moving on",
        )
        return "next_sprint"

    trace_logger.plan("QA Fix", f"Fix iteration {iteration_count + 1} for {len(errors)} error(s)")
    return "fix"


def _check_test_results(state: ProjectState) -> str:
    """After test agent: if test failures → fix, else → finalize."""
    test_errors = state.get("test_errors", [])
    iteration_count = state.get("iteration_count", 0)

    if not test_errors:
        return "finalize"

    if iteration_count >= MAX_QA_ITERATIONS:
        trace_logger.reason(
            "Test Fix",
            f"Max iterations ({MAX_QA_ITERATIONS}) reached with {len(test_errors)} test failure(s) — finalizing",
        )
        return "finalize"

    trace_logger.plan(
        "Test Fix",
        f"Test failures detected — sending {len(test_errors)} error(s) to developers for fixing",
    )
    return "fix"


def _inject_test_errors(state: ProjectState) -> ProjectState:
    """Move test_errors into errors so the fix agents can process them."""
    test_errors = state.get("test_errors", [])
    return {**state, "errors": test_errors, "test_errors": []}


def _increment_iteration(state: ProjectState) -> ProjectState:
    return {**state, "iteration_count": state.get("iteration_count", 0) + 1}


# ---------------------------------------------------------------------------
# Sprint advancement
# ---------------------------------------------------------------------------

def _next_sprint(state: ProjectState) -> ProjectState:
    """Advance to the next sprint."""
    current_idx = state.get("current_sprint_index", 0)
    sprints = state.get("sprints", [])
    next_idx = current_idx + 1

    if next_idx < len(sprints):
        trace_logger.plan(
            "Sprint",
            f"Sprint {current_idx + 1} complete — advancing to sprint {next_idx + 1}/{len(sprints)}",
        )
    else:
        trace_logger.plan("Sprint", f"All {len(sprints)} sprint(s) complete!")

    return {**state, "current_sprint_index": next_idx}


def _has_more_sprints(state: ProjectState) -> str:
    """Check if there are more sprints to run, or run tests on complete app."""
    current_idx = state.get("current_sprint_index", 0)
    sprints = state.get("sprints", [])

    if current_idx < len(sprints):
        return "continue"
    # All sprints done — run tests on the complete application
    trace_logger.plan("Sprint", "All sprints complete — running tests on full application")
    return "test"


def _reset_iteration_for_tests(state: ProjectState) -> ProjectState:
    """Reset iteration count before test phase so test fixes get a fresh budget."""
    return {**state, "iteration_count": 0}


# ---------------------------------------------------------------------------
# Finalize
# ---------------------------------------------------------------------------

def _finalize(state: ProjectState) -> ProjectState:
    """Write final generated code to disk with all scaffold files."""
    from app.services.project_writer import write_project

    repo_path = state.get("repo_path", "")
    generated_code = state.get("generated_code", {})

    if repo_path and generated_code:
        write_project(repo_path, generated_code, state.get("architecture", {}))
        trace_logger.reason(
            "Pipeline",
            f"Project written to {repo_path} ({len(generated_code)} code files + scaffold)",
        )

    return state


# ---------------------------------------------------------------------------
# Graph definition
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Build the multi-agent pipeline graph with sprint loop + test agent + DevOps.

    Flow:
    architect → sprint_planner → initial_setup → devops_init →
      [sprint_loop]:
        setup_sprint_files → backend_dev → build_api_contract →
        frontend_dev → frontend_safeguard →
        resolve_imports → api_coherence → consistency_checker → reviewer →
          (fix_code loop if compilation errors) →
        next_sprint → devops_commit → has_more_sprints? →
          yes → back to setup_sprint_files
          no  → reset_for_tests → test_agent →
                  (fix loop if test failures) →
                finalize → doc_agent → devops_finalize → END
    """
    wf = StateGraph(ProjectState)

    # Planning phase (runs once) — Architect includes product analysis
    wf.add_node("architect", traced("architect", "agent")(run_architect))
    wf.add_node("sprint_planner", traced("sprint_planner", "agent")(run_sprint_planner))
    wf.add_node("initial_setup", traced("initial_setup", "tool")(_initial_setup))

    # DevOps: git init + GitHub repo creation
    wf.add_node("devops_init", traced("devops_init", "agent")(devops_init))

    # Sprint development phase (loops per sprint)
    wf.add_node("setup_sprint_files", traced("setup_sprint_files", "tool")(_setup_sprint_files))
    wf.add_node("backend_dev", traced("backend_dev", "agent")(run_backend_dev))
    # resolve_python_imports removed — rules integrated into backend_dev prompt
    wf.add_node("frontend_dev", traced("frontend_dev", "agent")(run_frontend_dev))
    wf.add_node("build_api_contract", traced("build_api_contract", "tool")(_build_api_contract))
    wf.add_node("frontend_safeguard", traced("frontend_safeguard", "tool")(run_frontend_safeguard))
    wf.add_node("resolve_imports", traced("resolve_imports", "tool")(_resolve_missing_imports))
    wf.add_node("api_coherence", traced("api_coherence", "tool")(check_api_coherence))
    wf.add_node("consistency_checker", traced("consistency_checker", "tool")(run_consistency_checker))
    wf.add_node("reviewer", traced("reviewer", "agent")(run_reviewer))

    # DevOps: commit after each sprint
    wf.add_node("devops_commit", traced("devops_commit", "agent")(devops_commit))

    # Test agent (runs once after all sprints)
    wf.add_node("reset_for_tests", traced("reset_for_tests", "tool")(_reset_iteration_for_tests))
    wf.add_node("test_agent", traced("test_agent", "agent")(run_test_agent))
    wf.add_node("inject_test_errors", traced("inject_test_errors", "tool")(_inject_test_errors))

    # Fix loop (compilation errors — during sprints)
    wf.add_node("increment_iteration", traced("increment_iteration", "tool")(_increment_iteration))
    wf.add_node("fix_code", traced("fix_code", "agent")(_fix_code))
    wf.add_node("post_fix_recheck", traced("post_fix_recheck", "tool")(_post_fix_recheck))

    # Fix loop (test failures — separate loop, goes back to test_agent directly)
    wf.add_node("test_fix_code", traced("test_fix_code", "agent")(_fix_code))
    wf.add_node("test_post_fix_recheck", traced("test_post_fix_recheck", "tool")(_post_fix_recheck))
    wf.add_node("test_increment", traced("test_increment", "tool")(_increment_iteration))

    # Sprint advancement
    wf.add_node("next_sprint", traced("next_sprint", "tool")(_next_sprint))

    # Finalize + Documentation + DevOps finalize
    wf.add_node("finalize", traced("finalize", "tool")(_finalize))
    wf.add_node("doc_agent", traced("doc_agent", "agent")(run_doc_agent))
    wf.add_node("devops_finalize", traced("devops_finalize", "agent")(devops_finalize))

    # --- Edges ---

    # Planning phase (Architect = entry point, combines PM + architecture)
    wf.set_entry_point("architect")
    wf.add_edge("architect", "sprint_planner")
    wf.add_edge("sprint_planner", "initial_setup")
    wf.add_edge("initial_setup", "devops_init")
    wf.add_edge("devops_init", "setup_sprint_files")

    # Sprint development
    wf.add_edge("setup_sprint_files", "backend_dev")
    wf.add_edge("backend_dev", "build_api_contract")
    wf.add_edge("build_api_contract", "frontend_dev")
    wf.add_edge("frontend_dev", "frontend_safeguard")
    wf.add_edge("frontend_safeguard", "resolve_imports")
    wf.add_edge("resolve_imports", "api_coherence")
    wf.add_edge("api_coherence", "consistency_checker")
    wf.add_edge("consistency_checker", "reviewer")

    # After reviewer: fix compilation errors or advance to next sprint
    wf.add_conditional_edges(
        "reviewer",
        _should_retry,
        {
            "fix": "increment_iteration",
            "next_sprint": "next_sprint",
        },
    )
    wf.add_edge("increment_iteration", "fix_code")
    # After fix, re-run deterministic fixers before reviewer
    wf.add_edge("fix_code", "post_fix_recheck")
    wf.add_edge("post_fix_recheck", "reviewer")

    # After next_sprint: DevOps commits the sprint, then checks for more
    wf.add_edge("next_sprint", "devops_commit")
    wf.add_conditional_edges(
        "devops_commit",
        _has_more_sprints,
        {
            "continue": "setup_sprint_files",
            "test": "reset_for_tests",
        },
    )
    wf.add_edge("reset_for_tests", "test_agent")

    # After test agent: fix test failures or finalize
    wf.add_conditional_edges(
        "test_agent",
        _check_test_results,
        {
            "fix": "inject_test_errors",
            "finalize": "finalize",
        },
    )
    wf.add_edge("inject_test_errors", "test_fix_code")
    wf.add_edge("test_fix_code", "test_post_fix_recheck")
    wf.add_edge("test_post_fix_recheck", "test_increment")
    wf.add_edge("test_increment", "test_agent")

    # After finalize: generate docs, then DevOps pushes to GitHub + CI/CD + Docker
    wf.add_edge("finalize", "doc_agent")
    wf.add_edge("doc_agent", "devops_finalize")
    wf.add_edge("devops_finalize", END)

    return wf


def compile_graph():
    return build_graph().compile()
