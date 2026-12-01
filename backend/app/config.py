"""Configuration for the multi-agent system."""

import os

from dotenv import load_dotenv

load_dotenv()

# --- OpenRouter Configuration (single provider for all models) ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# --- AgentTrace (optional observability; both must be set to enable, values come from the environment) ---
AGENTTRACE_URL = os.getenv("AGENTTRACE_URL", "")
AGENTTRACE_TOKEN = os.getenv("AGENTTRACE_TOKEN", "")

# --- LLM Parameters (mutable at runtime via API) ---
LLM_MAX_TOKENS = 16384

# --- QA Loop ---
MAX_QA_ITERATIONS = 3

# --- Generated project ---
DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "output")


# --- Runtime-mutable LLM config ---
# This dict is mutated by the /api/config endpoint and read by llm.py

_llm_config = {
    "code_model": os.getenv("CODE_MODEL", "deepseek/deepseek-chat-v3-0324"),
    "main_model": os.getenv("MAIN_MODEL", "deepseek/deepseek-chat-v3-0324"),
    "temperature": float(os.getenv("LLM_TEMPERATURE", "0.1")),
}

# Available open-source models on OpenRouter (curated list)
AVAILABLE_MODELS = [
    # DeepSeek
    {"id": "deepseek/deepseek-chat-v3-0324", "name": "DeepSeek V3 (0324)", "category": "code", "pricing": "$0.50/$1.50"},
    {"id": "deepseek/deepseek-r1", "name": "DeepSeek R1", "category": "reasoning", "pricing": "$0.50/$3.00"},
    # Qwen
    {"id": "qwen/qwen3-235b-a22b", "name": "Qwen3 235B", "category": "general", "pricing": "$0.20/$0.60"},
    {"id": "qwen/qwen3-32b", "name": "Qwen3 32B", "category": "general", "pricing": "$0.08/$0.18"},
    {"id": "qwen/qwen-2.5-coder-32b-instruct", "name": "Qwen 2.5 Coder 32B", "category": "code", "pricing": "$0.08/$0.18"},
    # Llama
    {"id": "meta-llama/llama-3.3-70b-instruct", "name": "Llama 3.3 70B", "category": "general", "pricing": "$0.10/$0.13"},
    {"id": "meta-llama/llama-4-maverick", "name": "Llama 4 Maverick", "category": "general", "pricing": "$0.20/$0.60"},
    # Mistral
    {"id": "mistralai/mistral-small-3.1-24b-instruct", "name": "Mistral Small 3.1 24B", "category": "general", "pricing": "$0.10/$0.30"},
    {"id": "mistralai/codestral-2501", "name": "Codestral", "category": "code", "pricing": "$0.30/$0.90"},
    # Google open-weight
    {"id": "google/gemma-3-27b-it", "name": "Gemma 3 27B", "category": "general", "pricing": "$0.10/$0.20"},
]


def get_llm_config() -> dict:
    """Return current LLM config."""
    return dict(_llm_config)


def update_llm_config(code_model: str | None = None, main_model: str | None = None, temperature: float | None = None):
    """Update LLM config at runtime."""
    if code_model is not None:
        _llm_config["code_model"] = code_model
    if main_model is not None:
        _llm_config["main_model"] = main_model
    if temperature is not None:
        _llm_config["temperature"] = max(0.0, min(2.0, temperature))
