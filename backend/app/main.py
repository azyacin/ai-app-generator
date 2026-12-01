"""FastAPI application — Multi-Agent System for Web App Generation."""

import asyncio
import json
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.services import observability
from app.services.session import (
    create_session,
    get_session,
    list_sessions,
    update_session,
)
from app.services.tracing import trace_logger
from app.config import get_llm_config, update_llm_config, AVAILABLE_MODELS

@asynccontextmanager
async def lifespan(_app: FastAPI):
    observability.init_from_config()
    try:
        yield
    finally:
        observability.close()


app = FastAPI(
    title="Multi-Agent Web App Generator",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def get_config():
    """Return current LLM configuration and available models."""
    return {
        "config": get_llm_config(),
        "available_models": AVAILABLE_MODELS,
    }


@app.put("/api/config")
def put_config(body: dict):
    """Update LLM configuration (code_model, main_model, temperature)."""
    update_llm_config(
        code_model=body.get("code_model"),
        main_model=body.get("main_model"),
        temperature=body.get("temperature"),
    )
    return {"config": get_llm_config()}


@app.get("/api/sessions")
def get_sessions():
    return list_sessions()


@app.get("/api/sessions/{session_id}/state")
def get_session_state(session_id: str):
    """Return full session state (architecture, sprints, backlog) — minus generated_code."""
    state = get_session(session_id)
    if not state:
        return JSONResponse(status_code=404, content={"detail": "Session not found"})

    return {
        "session_id": session_id,
        "specs": state.get("specs", ""),
        "product_backlog": state.get("product_backlog", {}),
        "architecture": state.get("architecture", {}),
        "sprints": state.get("sprints", []),
        "current_sprint_index": state.get("current_sprint_index", 0),
        "mode": state.get("mode", ""),
        "errors": state.get("errors", []),
        "test_errors": state.get("test_errors", []),
        "api_contract": state.get("api_contract", []),
        "files_count": len(state.get("generated_code", {})),
        "github_url": state.get("github_url", ""),
    }


@app.get("/api/sessions/{session_id}/files")
def get_session_files(session_id: str):
    import os

    state = get_session(session_id)
    if not state:
        return JSONResponse(status_code=404, content={"detail": "Session not found"})

    repo_path = state.get("repo_path", "")
    if not repo_path or not os.path.exists(repo_path):
        return []

    files = []
    for root, dirs, filenames in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in (".git", "venv", "node_modules", "__pycache__")]
        for fname in sorted(filenames):
            rel_path = os.path.relpath(os.path.join(root, fname), repo_path)
            files.append(rel_path)
    return sorted(files)


@app.get("/api/sessions/{session_id}/files/{file_path:path}")
def read_session_file(session_id: str, file_path: str):
    import os

    state = get_session(session_id)
    if not state:
        return JSONResponse(status_code=404, content={"detail": "Session not found"})

    repo_path = state.get("repo_path", "")
    full_path = os.path.abspath(os.path.join(repo_path, file_path))
    if not full_path.startswith(os.path.abspath(repo_path)):
        return JSONResponse(status_code=403, content={"detail": "Access denied"})
    if not os.path.exists(full_path):
        return JSONResponse(status_code=404, content={"detail": "File not found"})

    try:
        with open(full_path, encoding="utf-8") as f:
            content = f.read()
        return {"path": file_path, "content": content}
    except UnicodeDecodeError:
        return {"path": file_path, "content": "(binary file)"}


@app.get("/api/sessions/{session_id}/download")
def download_session(session_id: str):
    import os

    state = get_session(session_id)
    if not state:
        return JSONResponse(status_code=404, content={"detail": "Session not found"})

    repo_path = state.get("repo_path", "")
    zip_path = repo_path + ".zip"

    if not os.path.exists(zip_path):
        from app.services.project_writer import create_zip
        create_zip(repo_path, zip_path)

    if os.path.exists(zip_path):
        return FileResponse(zip_path, filename=os.path.basename(zip_path), media_type="application/zip")
    return JSONResponse(status_code=404, content={"detail": "ZIP not found"})


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()

    # Queue for sending messages from sync agent code to async WS
    message_queue: asyncio.Queue = asyncio.Queue()

    def ws_callback(event: dict):
        """Called by trace_logger from sync code — puts events in the async queue."""
        try:
            message_queue.put_nowait(event)
        except Exception:
            pass

    async def flush_queue():
        """Send all queued messages to the WebSocket."""
        while not message_queue.empty():
            try:
                event = message_queue.get_nowait()
                await websocket.send_json(event)
            except Exception:
                break

    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)

            if msg.get("type") != "user_message":
                continue

            user_specs = msg.get("content", "").strip()
            if not user_specs:
                await websocket.send_json({
                    "type": "error",
                    "message": "Please describe the application you want to build.",
                })
                continue

            # Create session and run pipeline
            session_id = create_session(user_specs)
            trace_logger.reset()
            trace_logger.set_ws_callback(ws_callback)

            await websocket.send_json({
                "type": "chat_message",
                "role": "assistant",
                "content": f"I received your specifications. Starting generation (session: {session_id})...",
            })

            # Run pipeline in a thread to avoid blocking the event loop
            from app.graph.runner import run_pipeline_async

            loop = asyncio.get_event_loop()

            # Start the pipeline in a background thread
            pipeline_task = loop.run_in_executor(None, run_pipeline_async, session_id, user_specs)

            # While pipeline runs, flush WS messages periodically
            while not pipeline_task.done():
                await flush_queue()
                await asyncio.sleep(0.3)

            # Get result
            try:
                final_state = pipeline_task.result()
            except Exception as e:
                await flush_queue()
                await websocket.send_json({
                    "type": "error",
                    "message": f"Pipeline error: {str(e)}",
                })
                traceback.print_exc()
                trace_logger.clear_ws_callback()
                continue

            # Flush remaining messages
            await flush_queue()

            trace_logger.clear_ws_callback()

            # Send completion
            errors = final_state.get("errors", [])
            files_count = len(final_state.get("generated_code", {}))

            if errors:
                await websocket.send_json({
                    "type": "chat_message",
                    "role": "assistant",
                    "content": f"Generation completed with {len(errors)} warning(s). {files_count} files generated.",
                })
            else:
                await websocket.send_json({
                    "type": "chat_message",
                    "role": "assistant",
                    "content": f"Your application has been generated successfully! {files_count} files created.",
                })

            await websocket.send_json({
                "type": "generation_complete",
                "session_id": session_id,
                "files_count": files_count,
                "repo_path": final_state.get("repo_path", ""),
                "github_url": final_state.get("github_url", ""),
            })

    except WebSocketDisconnect:
        trace_logger.clear_ws_callback()
    except Exception:
        trace_logger.clear_ws_callback()
        traceback.print_exc()
