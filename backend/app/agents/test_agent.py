"""Test Agent — Generates pytest unit tests for business logic, runs them,
and reports failures back to the pipeline for developer agents to fix."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.llm import get_code_llm, get_main_llm
from app.models.state import ProjectState
from app.services.observability import traced
from app.services.tracing import trace_logger


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

ANALYSIS_PROMPT = """You are a senior QA engineer. Analyze the following Python source files
and identify which ones contain business logic that SHOULD be unit tested.

Business logic includes:
- Data validation with custom rules
- Authentication / authorization logic (password hashing, token generation, login checks)
- CRUD operations that contain conditional logic (not trivial db.add / db.commit)
- Data transformation or calculation functions
- Any function with if/else branches that could produce different outcomes

Do NOT include:
- Database model class definitions (just column declarations)
- database.py / config.py / __init__.py
- Files that only define Pydantic schemas with no logic
- Simple passthrough CRUD (just add, commit, return)

Return ONLY a valid JSON array of the file paths worth testing.
Example: ["backend/app/routes/auth.py", "backend/app/services/tasks.py"]
If nothing is worth testing, return: []
"""

TEST_GEN_PROMPT = """You are a senior Python test engineer writing pytest tests.

Write unit tests for the source file shown below. Use the FastAPI TestClient
to test API endpoints.

RULES:
- Return ONLY Python source code — no markdown, no ``` fences, no explanations
- CRITICAL: The FastAPI instance is named `application` (NOT `app`) in main.py to avoid
  conflict with the `app` package. ALWAYS import it as:
  `from app.main import application`
- Start the file with these exact imports and setup:

```
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.main import application

# Override database with an in-memory test database (no file on disk)
SQLALCHEMY_DATABASE_URL = "sqlite:///:memory:"
engine_test = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={{"check_same_thread": False}})
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine_test)

def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()

application.dependency_overrides[get_db] = override_get_db
Base.metadata.create_all(bind=engine_test)

client = TestClient(application)
```

- Test both SUCCESS and ERROR cases
- Use descriptive test names: test_register_user_success, test_register_duplicate_email, etc.
- Each test must be fully independent
- IMPORTANT: If you import functions directly from a module (not via API), you MUST add
  the import at the top of the file (e.g., `from app.core.security import hash_password`)
- Use the EXACT API paths from the routes (check the prefix in main.py)
- IMPORTANT: Read the ACTUAL code carefully. If authentication is a simple placeholder
  (e.g., `return db.query(User).first()` or no auth at all), do NOT assume there's a
  register/login flow. Test the endpoints AS THEY ARE, not as they should be.
  - If routes have no auth: call endpoints directly without tokens
  - If routes have a simple get_current_user that returns the first user: create a user
    directly in the DB before calling the endpoint, do NOT call /api/auth/register
  - If routes have full JWT/token auth: then use the register+login flow
- Clean up test database between tests using a fixture if needed:
```
@pytest.fixture(autouse=True)
def clean_db():
    Base.metadata.drop_all(bind=engine_test)
    Base.metadata.create_all(bind=engine_test)
    yield
    Base.metadata.drop_all(bind=engine_test)
```
- Write 3-6 focused tests per file
- IMPORTANT: Return ONLY the raw Python code, no markdown
"""


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_test_agent(state: ProjectState) -> ProjectState:
    """Generate pytest tests (only if not already generated), run them, and report failures."""
    generated_code = dict(state.get("generated_code", {}))
    repo_path = state.get("repo_path", "")

    if not repo_path or not generated_code:
        return {**state, "test_errors": []}

    # ── Check if tests already exist (re-run after fix, skip generation) ──
    existing_tests = {
        fp: code for fp, code in generated_code.items()
        if fp.startswith("backend/tests/test_") and fp.endswith(".py")
    }

    if existing_tests:
        # Tests already generated — just re-run them
        trace_logger.plan("Test Run", f"Re-running {len(existing_tests)} existing test file(s) (skipping generation)")
        test_files = existing_tests
    else:
        # First run — generate tests
        trace_logger.plan("Test Gen", "Analyzing code for testable business logic")

        backend_files = {
            fp: code for fp, code in generated_code.items()
            if fp.startswith("backend/") and fp.endswith(".py")
            and "__init__" not in fp and "database" not in fp
        }

        if not backend_files:
            trace_logger.reason("Test Gen", "No backend files to test")
            return {**state, "test_errors": []}

        files_to_test = _identify_testable_files(backend_files)

        if not files_to_test:
            trace_logger.reason("Test Gen", "No business logic found worth testing")
            return {**state, "test_errors": []}

        trace_logger.act(
            "Test Gen",
            f"Will generate tests for {len(files_to_test)} file(s): {files_to_test}",
        )

        # Generate test files
        test_files = {}

        for filepath in files_to_test:
            source_code = generated_code.get(filepath, "")
            if not source_code:
                continue

            test_code = _generate_tests(filepath, source_code, generated_code)
            if test_code:
                parts = filepath.replace("backend/app/", "").replace("/", "_").replace(".py", "")
                test_filepath = f"backend/tests/test_{parts}.py"
                if test_filepath in test_files:
                    trace_logger.reason("Test Gen", f"Skipping duplicate {test_filepath}")
                    continue
                test_files[test_filepath] = test_code
                generated_code[test_filepath] = test_code
                trace_logger.act("Test Gen", f"Generated {test_filepath}")

        if not test_files:
            trace_logger.reason("Test Gen", "No test files generated")
            return {**state, "generated_code": generated_code, "test_errors": []}

    # ── Step 2b: Fix missing imports in generated tests ──
    for test_fp in list(test_files.keys()):
        test_files[test_fp] = _fix_test_imports(test_files[test_fp], generated_code)
        generated_code[test_fp] = test_files[test_fp]

    # ── Step 3: Write test files to disk ──
    backend_dir = os.path.join(repo_path, "backend")
    tests_dir = os.path.join(backend_dir, "tests")
    os.makedirs(tests_dir, exist_ok=True)

    # Write conftest.py (empty, needed for pytest discovery)
    conftest_path = os.path.join(tests_dir, "conftest.py")
    if not os.path.exists(conftest_path):
        with open(conftest_path, "w") as f:
            f.write("")

    # Write __init__.py for tests package
    init_path = os.path.join(tests_dir, "__init__.py")
    if not os.path.exists(init_path):
        with open(init_path, "w") as f:
            f.write("")

    for test_fp, test_code in test_files.items():
        full_path = os.path.join(repo_path, test_fp)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w") as f:
            f.write(test_code)

    # ── Step 4: Run pytest ──
    trace_logger.act("Test Run", f"Running pytest on {len(test_files)} test file(s)")
    test_results = _run_pytest(backend_dir, list(test_files.keys()))

    # Clean up any leftover test.db (in case LLM-generated tests used file-based DB)
    test_db_path = os.path.join(backend_dir, "test.db")
    if os.path.exists(test_db_path):
        os.remove(test_db_path)

    if not test_results["failures"]:
        trace_logger.reason(
            "Test Run",
            f"All tests passed! ({test_results['passed']} passed)",
        )
        return {**state, "generated_code": generated_code, "test_errors": []}

    # ── Step 5: Format failures as errors for fix agents ──
    trace_logger.reason(
        "Test Run",
        f"{len(test_results['failures'])} test(s) FAILED, "
        f"{test_results['passed']} passed",
    )

    test_errors = _format_test_failures(test_results["failures"], generated_code)

    return {**state, "generated_code": generated_code, "test_errors": test_errors}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _identify_testable_files(backend_files: dict[str, str]) -> list[str]:
    """Ask LLM which files contain business logic worth testing."""
    llm = get_main_llm()

    file_summaries = []
    for fp, code in backend_files.items():
        # Truncate large files
        snippet = code[:3000] if len(code) > 3000 else code
        file_summaries.append(f"# === {fp} ===\n{snippet}")

    messages = [
        SystemMessage(content=ANALYSIS_PROMPT),
        HumanMessage(content="\n\n".join(file_summaries)),
    ]

    response = llm.invoke(messages)

    try:
        raw = response.content.strip()
        if "```" in raw:
            raw = raw.split("```json", 1)[-1].split("```", 1)[0] if "```json" in raw else raw.split("```", 1)[1].split("```", 1)[0]
        result = json.loads(raw.strip())
        if isinstance(result, list):
            return [f for f in result if f in backend_files]
        return []
    except (json.JSONDecodeError, TypeError):
        trace_logger.reason("Test Gen", "Could not parse LLM response for testable files")
        return []


def _generate_tests(
    filepath: str,
    source_code: str,
    generated_code: dict[str, str],
) -> str | None:
    """Generate pytest test file for a given source file."""
    llm = get_code_llm()

    # Include main.py so the LLM knows the API prefixes
    main_code = generated_code.get("backend/app/main.py", "")
    database_code = generated_code.get("backend/app/database.py", "")

    # Include related files so the LLM understands auth flow and models
    related_context = _gather_related_context(filepath, generated_code)

    messages = [
        SystemMessage(content=TEST_GEN_PROMPT),
        HumanMessage(content=(
            f"Generate pytest tests for this file: {filepath}\n\n"
            f"SOURCE CODE TO TEST:\n{source_code}\n\n"
            f"main.py (for API prefixes):\n{main_code}\n\n"
            f"database.py (for DB setup):\n{database_code}\n\n"
            f"{related_context}"
            f"Return ONLY Python code."
        )),
    ]

    response = llm.invoke(messages)
    code = _clean_code(response.content)

    if not code or len(code) < 50:
        return None
    return code


def _gather_related_context(filepath: str, generated_code: dict[str, str]) -> str:
    """Gather related files the LLM needs to understand for generating good tests.

    For routes/tasks.py → include models/task.py, models/user.py, auth files
    For services/auth.py → include models/user.py, security files
    """
    context_parts = []
    included = set()

    # Always include model files (needed to understand DB schema)
    for fp, code in generated_code.items():
        if fp.startswith("backend/app/models/") and fp.endswith(".py") and "__init__" not in fp:
            context_parts.append(f"# === {fp} ===\n{code[:2000]}")
            included.add(fp)

    # Include auth/security files so LLM knows the auth mechanism
    for fp, code in generated_code.items():
        if fp in included:
            continue
        if any(kw in fp for kw in ["auth", "security", "core/"]):
            if fp.startswith("backend/") and fp.endswith(".py") and "__init__" not in fp:
                context_parts.append(f"# === {fp} ===\n{code[:2000]}")
                included.add(fp)

    # If testing a service, include its corresponding route (and vice versa)
    if "services/" in filepath:
        route_fp = filepath.replace("services/", "routes/")
        if route_fp in generated_code and route_fp not in included:
            context_parts.append(f"# === {route_fp} ===\n{generated_code[route_fp][:2000]}")
    elif "routes/" in filepath:
        service_fp = filepath.replace("routes/", "services/")
        if service_fp in generated_code and service_fp not in included:
            context_parts.append(f"# === {service_fp} ===\n{generated_code[service_fp][:2000]}")

    if context_parts:
        return "RELATED FILES (for context — understand auth flow, models, etc.):\n" + "\n\n".join(context_parts) + "\n\n"
    return ""


def _clean_code(raw: str) -> str:
    """Remove markdown fences if present."""
    code = raw.strip()
    if code.startswith("```python"):
        code = code[len("```python"):].strip()
    elif code.startswith("```"):
        code = code[3:].strip()
    if code.endswith("```"):
        code = code[:-3].strip()
    return code


@traced("run_pytest", "tool", fail_if=lambda r: "pytest failed" if (r or {}).get("failures") else None)
def _run_pytest(backend_dir: str, test_files: list[str]) -> dict:
    """Run pytest and collect results."""
    # Build test file paths relative to backend_dir
    test_paths = []
    for tf in test_files:
        # test_files are like "backend/tests/test_auth.py"
        relative = tf.replace("backend/", "", 1)
        test_paths.append(relative)

    try:
        result = subprocess.run(
            [
                sys.executable, "-m", "pytest",
                *test_paths,
                "-v",
                "--tb=long",
                "--no-header",
            ],
            cwd=backend_dir,
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "PYTHONPATH": backend_dir},
        )

        output = result.stdout + "\n" + result.stderr
        failures = _parse_pytest_output(output)
        passed = _count_passed(output)

        return {"failures": failures, "passed": passed, "raw_output": output}

    except subprocess.TimeoutExpired:
        return {
            "failures": [{"test": "ALL", "error": "pytest timed out after 60s"}],
            "passed": 0,
            "raw_output": "TIMEOUT",
        }
    except Exception as e:
        return {
            "failures": [{"test": "ALL", "error": f"Failed to run pytest: {e}"}],
            "passed": 0,
            "raw_output": str(e),
        }


def _parse_pytest_output(output: str) -> list[dict]:
    """Parse pytest verbose output to extract failures."""
    failures = []

    # Match FAILED lines: tests/test_auth.py::test_register_user FAILED
    for match in re.finditer(r'(tests/\S+::\S+)\s+FAILED', output):
        test_id = match.group(1)
        failures.append({"test": test_id, "error": ""})

    # Try to get the error details from the short traceback
    # Pattern: FAILED tests/test_auth.py::test_name - AssertionError: ...
    for match in re.finditer(r'FAILED\s+(tests/\S+::\S+)\s*-\s*(.+)', output):
        test_id = match.group(1)
        error_msg = match.group(2).strip()
        # Update the failure entry with the error message
        for f in failures:
            if f["test"] == test_id:
                f["error"] = error_msg
                break
        else:
            failures.append({"test": test_id, "error": error_msg})

    # Catch ERROR in collection (import errors, syntax errors in test files)
    # Pattern: ERROR tests/test_projects.py - AttributeError: ...
    for match in re.finditer(r'ERROR\s+(tests/\S+?)(?:\s*-\s*(.+))?$', output, re.MULTILINE):
        error_msg = match.group(2).strip() if match.group(2) else "Collection error"
        failures.append({"test": match.group(1), "error": error_msg})

    # Also catch: E   AttributeError: ... lines after ERROR collecting
    for match in re.finditer(r'ERROR collecting (tests/\S+)', output):
        test_file = match.group(1)
        # Find the E   line after it
        pos = match.end()
        e_match = re.search(r'E\s+(\w+Error:.+)', output[pos:pos + 500])
        error_msg = e_match.group(1) if e_match else "Collection error"
        # Avoid duplicates
        if not any(f["test"] == test_file for f in failures):
            failures.append({"test": test_file, "error": error_msg})

    # If we found no structured failures but pytest returned non-zero,
    # capture the last 15 lines as the error
    if not failures and ("FAILED" in output.upper() or "ERROR" in output.upper()):
        lines = output.strip().split("\n")
        error_block = "\n".join(lines[-15:])
        failures.append({"test": "unknown", "error": error_block})

    return failures


def _count_passed(output: str) -> int:
    """Count passed tests from pytest output."""
    match = re.search(r'(\d+)\s+passed', output)
    return int(match.group(1)) if match else 0


def _format_test_failures(
    failures: list[dict],
    generated_code: dict[str, str],
) -> list[str]:
    """Format test failures as error strings for fix agents.

    Includes:
    - The FULL error message (not truncated)
    - The relevant test code so the fix agent understands what the test expects
    - Direction on whether to fix source code or the test
    """
    formatted = []

    for failure in failures[:8]:  # max 8 failures (up from 5)
        test_id = failure.get("test", "unknown")
        error_msg = failure.get("error", "Test failed")

        # Map test → source file
        source_file = _test_to_source(test_id, generated_code)

        # Get test file path from test_id
        test_file_match = re.match(r'(tests/\S+\.py)', test_id)
        test_file = f"backend/{test_file_match.group(1)}" if test_file_match else ""

        # Include relevant test code snippet for context
        test_code_snippet = ""
        if test_file and test_file in generated_code:
            # Extract the specific test function
            test_func_name = test_id.split("::")[-1] if "::" in test_id else ""
            if test_func_name:
                test_code = generated_code[test_file]
                # Find the test function in the code
                func_match = re.search(
                    rf'(def {re.escape(test_func_name)}\(.*?\n(?:(?!^def ).*\n)*)',
                    test_code,
                    re.MULTILINE,
                )
                if func_match:
                    test_code_snippet = f"\n\nTEST CODE:\n{func_match.group(0).strip()}"

        # Detect if the error is likely a test bug (not a source bug)
        is_test_bug = _is_likely_test_bug(error_msg, test_id)

        if is_test_bug:
            target = test_file if test_file else source_file
            entry = (
                f"[{target}] Test FAILED: {test_id} — {error_msg}{test_code_snippet}"
                f" || FIX: The test itself has a bug (missing import, wrong assertion, "
                f"assumes auth flow that doesn't exist). Fix the TEST file {target}, not the source code."
            )
        else:
            entry = (
                f"[{source_file}] Test FAILED: {test_id} — {error_msg}{test_code_snippet}"
                f" || FIX: Fix the code in {source_file} so that the test passes."
            )
        formatted.append(entry)

    return formatted


def _is_likely_test_bug(error_msg: str, test_id: str) -> bool:
    """Detect if a test failure is caused by a bug in the test itself."""
    test_bug_indicators = [
        "NameError: name",           # Missing import in test
        "ImportError",               # Bad import in test
        "ModuleNotFoundError",       # Missing module in test
        "KeyError: 'access_token'",  # Test assumes auth that doesn't exist
        "KeyError: 'token'",         # Same
        "TypeError: 'NoneType'",     # Test calls .json() on failed response without checking
        "json.decoder.JSONDecodeError",  # Test tries to parse non-JSON response
    ]
    return any(indicator.lower() in error_msg.lower() for indicator in test_bug_indicators)


def _fix_test_imports(test_code: str, generated_code: dict[str, str]) -> str:
    """Fix missing imports in LLM-generated test files.

    Common problems:
    - Test calls hash_password() without importing it
    - Test calls authenticate_user() without importing it
    - Test uses model classes (User, Task) without importing them
    """
    lines = test_code.split("\n")

    # Collect all function/class names used in the test
    used_names: set[str] = set()
    # Look for bare function calls: name(...)
    for line in lines:
        for match in re.finditer(r'\b([a-z_]\w+)\s*\(', line):
            used_names.add(match.group(1))
        # Look for class instantiations: Name(...)
        for match in re.finditer(r'\b([A-Z]\w+)\s*\(', line):
            used_names.add(match.group(1))

    # Collect already-imported names
    imported_names: set[str] = set()
    for line in lines:
        # from X import a, b, c
        m = re.match(r'from\s+\S+\s+import\s+(.+)', line)
        if m:
            for name in m.group(1).split(","):
                imported_names.add(name.strip().split(" as ")[0].strip())
        # import X
        m = re.match(r'import\s+(\w+)', line)
        if m:
            imported_names.add(m.group(1))
    # Also count function definitions as "imported"
    for line in lines:
        m = re.match(r'def\s+(\w+)', line)
        if m:
            imported_names.add(m.group(1))

    # Find functions/classes that are used but not imported
    missing = used_names - imported_names
    # Remove common builtins/pytest names
    builtins = {"print", "len", "str", "int", "dict", "list", "set", "type",
                "range", "any", "all", "isinstance", "hasattr", "getattr",
                "setattr", "open", "format", "super", "property", "staticmethod",
                "classmethod", "filter", "map", "sorted", "enumerate", "zip",
                "assert_called", "Session", "Column", "Integer", "String",
                "TestClient", "TestingSessionLocal", "Base", "client"}
    missing -= builtins

    if not missing:
        return test_code

    # Search for these names in generated backend files to build imports
    new_imports: list[str] = []
    for name in sorted(missing):
        for fp, code in generated_code.items():
            if not fp.startswith("backend/app/") or not fp.endswith(".py"):
                continue
            if "__init__" in fp:
                continue
            # Check if this file defines the function/class
            if re.search(rf'^(?:def|class)\s+{re.escape(name)}\b', code, re.MULTILINE):
                # Convert file path to module: backend/app/core/security.py → app.core.security
                module = fp.replace("backend/", "").replace("/", ".").replace(".py", "")
                import_line = f"from {module} import {name}"
                if import_line not in test_code:
                    new_imports.append(import_line)
                break

    if not new_imports:
        return test_code

    # Insert new imports after the last existing import line
    last_import_idx = 0
    for i, line in enumerate(lines):
        if re.match(r'^(?:from |import )', line):
            last_import_idx = i

    for imp in new_imports:
        last_import_idx += 1
        lines.insert(last_import_idx, imp)

    trace_logger.reason("Test Gen", f"Auto-added imports to test: {new_imports}")
    return "\n".join(lines)


def _test_to_source(test_id: str, generated_code: dict[str, str]) -> str:
    """Map a test file back to the source file it tests.

    tests/test_routes_auth.py::test_register → backend/app/routes/auth.py
    tests/test_services_tasks.py::test_create  → backend/app/services/tasks.py
    """
    # Extract the part after "test_": tests/test_routes_auth.py → routes_auth
    match = re.match(r'tests/test_(.+?)\.py', test_id)
    if not match:
        return "backend/unknown"

    parts = match.group(1)  # e.g., "routes_auth" or "services_tasks"

    # Reconstruct: routes_auth → backend/app/routes/auth.py
    source_path = f"backend/app/{parts.replace('_', '/', 1)}.py"
    if source_path in generated_code:
        return source_path

    # Try replacing all underscores (for deeper paths)
    source_path_full = f"backend/app/{parts.replace('_', '/')}.py"
    if source_path_full in generated_code:
        return source_path_full

    # Fallback: search by last segment
    last_segment = parts.split("_")[-1]
    for fp in generated_code:
        if fp.startswith("backend/") and fp.endswith(f"/{last_segment}.py"):
            return fp

    return f"backend/app/{parts.replace('_', '/', 1)}.py"
