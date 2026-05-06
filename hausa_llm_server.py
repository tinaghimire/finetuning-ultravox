#!/usr/bin/env python3
"""
Hausa Ultravox LLM Server - Standalone version for Vast.ai

This is a standalone WebSocket server adapted from hausa-main-realtime.py
for running on Vast.ai with 2x A100 GPUs.

Features:
- POST /v1/summary for text-only call summarization (OpenAI-style messages body)
- WebSocket streaming at /v1/realtime
- Direct audio input via vLLM multimodal
- Tool calling via <tool> tag parsing
- System prompt support
- Stage management for multi-turn conversations
- Whisper transcription (parallel on CPU)
- TRUE token-by-token streaming via AsyncLLMEngine

Usage:
    python hausa_llm_server.py [--port 8000] [--host 0.0.0.0]

Console logging uses colored tags when stdout is a TTY (disable with NO_COLOR=1).
Environment: LOG_FULL_PROMPT=1 (default) logs the rendered prompt after the
tokenizer chat template; LOG_PROMPT_MAX_CHARS (default 20000, 0=no limit);
LOG_PROMPT_TURNS=1 also dumps structured turns JSON; FORCE_COLOR=1 forces ANSI colors.
"""

import asyncio
import base64
import json
import argparse
import os
import re
import uuid
import io
import sys
import time
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Dict, List, Optional
import numpy as np
import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.websockets import WebSocketState
import uvicorn

def _load_dotenv_if_present() -> None:
    """
    Best-effort `.env` loader with no third-party dependency.

    Only sets variables that are NOT already present in the process environment.
    Supports simple `KEY=VALUE` lines with optional surrounding quotes and ignores comments.
    """
    candidates = []
    try:
        candidates.append(os.path.join(os.getcwd(), ".env"))
    except Exception:
        pass
    try:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    except Exception:
        pass

    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip("'").strip('"')
                    if not key or key in os.environ:
                        continue
                    os.environ[key] = value
        except Exception:
            # Non-fatal: `.env` is optional.
            pass


_load_dotenv_if_present()

# Model configuration (overridable via environment)
#
# Terminology:
# - MODEL_NAME: client-facing id (usually a Hugging Face repo id).
# - MODEL_LOAD_PATH: what we actually pass to Transformers/vLLM (local path or MODEL_NAME).
_EARLY_MODEL_WARNINGS: List[str] = []
MODEL_NAME = os.environ.get("MODEL_NAME", "fixie-ai/ultravox-v0_6-llama-3_3-70b")
# Client-facing model id for APIs that expect MULTIMODAL_LLM_MODEL; must match client requests.
MULTIMODAL_LLM_MODEL = os.environ.get("MULTIMODAL_LLM_MODEL", MODEL_NAME)
MODEL_PATH = os.environ.get("MODEL_PATH", "").strip()
SUBSET_PATH = os.environ.get("SUBSET_PATH", "").strip()


def _resolve_model_load_path(model_name: str) -> str:
    """
    Resolve the model source for Transformers/vLLM.

    Priority:
    1) Explicit MODEL_PATH (local path)
    2) Explicit SUBSET_PATH (local path to a checkpoint dir)
    2) Repo-local subset checkpoint at subset/checkpoint-13500 (if present)
    3) Container cache subset checkpoint at /app/model_cache/subset/checkpoint-13500 (if present)
    4) Fall back to model_name (e.g. Hugging Face repo id)
    """
    def _as_existing_dir(p: str) -> Optional[str]:
        if not p:
            return None
        abs_path = os.path.abspath(p)
        return abs_path if os.path.isdir(abs_path) else None

    if MODEL_PATH:
        existing = _as_existing_dir(MODEL_PATH)
        if existing:
            return existing
        _EARLY_MODEL_WARNINGS.append(f"MODEL_PATH is set but not a directory: {MODEL_PATH!r} (ignoring)")

    if SUBSET_PATH:
        existing = _as_existing_dir(SUBSET_PATH)
        if existing:
            return existing

        # If SUBSET_PATH looks like a subfolder name (e.g. "checkpoint-13500"),
        # treat it as a subfolder inside the MODEL_NAME Hugging Face repo.
        if os.sep not in SUBSET_PATH and "/" in model_name:
            try:
                from huggingface_hub import snapshot_download

                cache_dir = os.environ.get("HF_HOME") or None
                snap = snapshot_download(repo_id=model_name, cache_dir=cache_dir)
                candidate = os.path.join(snap, SUBSET_PATH)
                if os.path.isdir(candidate):
                    return candidate
                _EARLY_MODEL_WARNINGS.append(
                    f"SUBSET_PATH={SUBSET_PATH!r} not found in HF snapshot for {model_name!r} "
                    f"(looked for {candidate!r}); falling back to MODEL_NAME"
                )
            except Exception as exc:
                _EARLY_MODEL_WARNINGS.append(
                    f"SUBSET_PATH={SUBSET_PATH!r} is not a local dir and HF download failed ({exc}); "
                    f"falling back to MODEL_NAME"
                )
        else:
            _EARLY_MODEL_WARNINGS.append(f"SUBSET_PATH is set but not a directory: {SUBSET_PATH!r} (ignoring)")

    repo_root = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(repo_root, "subset", "checkpoint-13500"),
        os.path.join("/app/model_cache", "subset", "checkpoint-13500"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return model_name


MODEL_LOAD_PATH = _resolve_model_load_path(MODEL_NAME)
N_GPU = int(os.environ.get("N_GPU", "4"))
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3")
# Llama 3.3 70B supports 128K context - use 16K for good balance of context vs memory/latency
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "16384"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.90"))
# Hard cap on sequential tool calls within a SINGLE user turn. Prevents the model
# from entering a recovery / duplicate-tool-call loop (e.g. re-calling checkBalance
# over and over after an unrelated tool returns an error).
MAX_TOOL_CALLS_PER_TURN = int(os.environ.get("MAX_TOOL_CALLS_PER_TURN", "6"))
# Cap on how many sequential tool calls still justify re-feeding the user audio
# on follow-up inferences. Re-feeding the original audio keeps multi-intent
# chaining working (e.g. "check balance AND give me offers"), but continuing
# to re-feed it forever biases the model to re-call the FIRST tool (because
# it keeps hearing "check my balance"), which manifests as duplicate tool
# calls after all intents have been satisfied. With the default of 1, audio
# is re-fed for the follow-up after tool #1 (so tool #2 can chain), then the
# follow-up after tool #2 becomes text-only so the model must respond from
# history. Bump to 2 to support 3-tool chains, etc.
MAX_AUDIO_REFEED_FOLLOWUPS = int(os.environ.get("MAX_AUDIO_REFEED_FOLLOWUPS", "1"))
DEFAULT_ASSISTANT_GREETING = "Hello and welcome to MTN Nigeria! My name is Zigi. How may I help you today?"
VALIDATION_FAILURE_FALLBACK_TEXT = "Sorry, can't process your request currently."

# Console logging: set LOG_FULL_PROMPT=0 to disable dumping the rendered prompt.
# LOG_PROMPT_MAX_CHARS=0 means no truncation (default 20000). NO_COLOR=1 disables ANSI.


def _env_flag(name: str, default: str = "0") -> bool:
    """
    Return True if the environment variable is set to a truthy string.

    Truthy values (case-insensitive): ``1``, ``true``, ``yes``, ``on``.

    Args:
        name: Environment variable name.
        default: Default string when the variable is unset.

    Returns:
        bool: Whether the flag is considered enabled.
    """
    raw = os.environ.get(name, default)
    if raw is None:
        return False
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _use_ansi_colors() -> bool:
    """
    Return whether ANSI color escape codes should be written to stdout.

    Respects https://no-color.org/ via ``NO_COLOR``. Honors ``FORCE_COLOR``
    to enable colors even when stdout is not a TTY (e.g. some CI logs).

    Returns:
        bool: True if colors should be used.
    """
    if os.environ.get("NO_COLOR", "").strip():
        return False
    if _env_flag("FORCE_COLOR", "0"):
        return True
    try:
        return sys.stdout.isatty()
    except Exception:
        return False


class _Ansi:
    """Minimal ANSI SGR codes for readable server logs."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GRAY = "\033[90m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"


_TAG_LABELS = {
    "startup": "STARTUP",
    "history": "HISTORY",
    "timing": "TIMING",
    "tool": "TOOL",
    "tool_parse": "TOOL_PARSE",
    "validate": "VALIDATE",
    "type_coerce": "TYPE_COERCE",
    "context": "CONTEXT",
    "transcribe": "TRANSCRIBE",
    "stage": "STAGE",
    "ws": "WS",
    "prompt": "PROMPT",
    "warn": "WARN",
    "error": "ERROR",
    "inference": "INFERENCE",
    "tool_guard": "TOOL_GUARD",
    "gen": "GEN",
    "audio": "AUDIO",
    "summary": "SUMMARY",
    "config": "CONFIG",
}

_TAG_COLORS = {
    "startup": _Ansi.GREEN,
    "history": _Ansi.CYAN,
    "timing": _Ansi.YELLOW + _Ansi.BOLD,
    "tool": _Ansi.MAGENTA,
    "tool_parse": _Ansi.MAGENTA,
    "validate": _Ansi.MAGENTA,
    "type_coerce": _Ansi.MAGENTA,
    "context": _Ansi.BLUE,
    "transcribe": _Ansi.BLUE,
    "stage": _Ansi.WHITE + _Ansi.BOLD,
    "ws": _Ansi.GRAY,
    "prompt": _Ansi.MAGENTA + _Ansi.BOLD,
    "warn": _Ansi.YELLOW,
    "error": _Ansi.RED + _Ansi.BOLD,
    "inference": _Ansi.RED,
    "tool_guard": _Ansi.YELLOW + _Ansi.BOLD,
    "gen": _Ansi.GRAY,
    "audio": _Ansi.CYAN,
    "summary": _Ansi.CYAN,
    "config": _Ansi.GREEN,
}


def slog(category: str, message: str) -> None:
    """
    Print one timestamped log line with a colored category tag.

    Categories map to ``_TAG_LABELS`` / ``_TAG_COLORS``. Unknown categories
    still print with a generic uppercase tag.

    Args:
        category: Logical channel name (e.g. ``"history"``, ``"timing"``).
        message: Human-readable message body (no trailing newline required).
    """
    label = _TAG_LABELS.get(category, category.upper()[:12])
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    if _use_ansi_colors():
        color = _TAG_COLORS.get(category, _Ansi.WHITE)
        print(
            f"{_Ansi.DIM}{ts} UTC{_Ansi.RESET} "
            f"{color}{_Ansi.BOLD}[{label}]{_Ansi.RESET} {message}"
        )
    else:
        print(f"{ts} UTC [{label}] {message}")


def log_final_prompt(
    label: str,
    prompt: str,
    *,
    request_id: Optional[str] = None,
    turns_debug: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """
    Log the final string prompt passed to vLLM (after ``apply_chat_template``).

    Controlled by ``LOG_FULL_PROMPT`` (default ``1`` / on). Set ``LOG_FULL_PROMPT=0``
    to disable. Long prompts are truncated to ``LOG_PROMPT_MAX_CHARS`` characters
    (default ``20000``); set ``LOG_PROMPT_MAX_CHARS=0`` for no limit.

    When ``LOG_PROMPT_TURNS=1``, also logs ``turns_debug`` as JSON (truncated to the
    same max length) for structural debugging.

    Args:
        label: Short path label (e.g. ``"audio+history"``, ``"text+history"``).
        prompt: Rendered prompt string from the tokenizer chat template.
        request_id: Optional id to correlate with ``[TIMING]`` lines.
        turns_debug: Optional structured messages before template rendering.
    """
    if not _env_flag("LOG_FULL_PROMPT", "1"):
        return
    raw_max = os.environ.get("LOG_PROMPT_MAX_CHARS", "0")
    try:
        max_c = int(raw_max)
    except ValueError:
        max_c = 20000

    total_len = len(prompt)
    if max_c == 0:
        body = prompt
        truncated = False
    else:
        body = prompt[:max_c]
        truncated = total_len > max_c

    meta_parts = [f"path={label}", f"chars={total_len}"]
    if request_id:
        meta_parts.append(f"request_id={request_id}")
    if truncated:
        meta_parts.append(f"showing_first={max_c}")
    meta = " ".join(meta_parts)

    slog("prompt", f"{'═' * 12} final prompt {meta} {'═' * 12}")
    if _use_ansi_colors():
        for line in body.split("\n"):
            print(f"{_Ansi.DIM}{line}{_Ansi.RESET}")
    else:
        print(body)

    if turns_debug and _env_flag("LOG_PROMPT_TURNS", "0"):
        try:
            turns_json = json.dumps(turns_debug, ensure_ascii=False, indent=2)
            cap = max_c if max_c > 0 else len(turns_json)
            slog("prompt", "turns_json (truncated):\n" + turns_json[:cap])
        except (TypeError, ValueError):
            slog("warn", "Could not serialize turns_debug for prompt log")


def make_tool_call_signature(tool_call: Dict[str, Any]) -> str:
    """
    Build a deterministic string signature for a tool call so we can
    detect duplicate sequential calls within the same user turn.

    The signature is ``"<name>::<json_args_sorted>"``. Argument ordering
    is normalized via ``sort_keys=True`` so that logically-identical
    argument dicts produce the same signature.

    Args:
        tool_call: A dict with keys ``"name"`` (str) and ``"arguments"``
            (dict). ``None``/missing values are treated as empty.

    Returns:
        str: Canonical signature for duplicate detection.
    """
    if not isinstance(tool_call, dict):
        return "::"
    name = tool_call.get("name") or ""
    args = tool_call.get("arguments") or {}
    try:
        canonical_args = json.dumps(args, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        canonical_args = str(args)
    return f"{name}::{canonical_args}"


def extract_context_from_tool_result(tool_name: str, result: str, context_summary: dict) -> None:
    """
    Extract important facts from tool results to inject into the system prompt via context_summary.
    Modifies context_summary in-place.
    """
    try:
        data = json.loads(result) if isinstance(result, str) else result
    except (json.JSONDecodeError, TypeError):
        data = {"raw": result}
    
    if tool_name == "getAccountBalance":
        if "balance" in data:
            context_summary["balance"] = data["balance"]
        if "currency" in data:
            context_summary["currency"] = data.get("currency", "NGN")
        if "lastUpdated" in data:
            context_summary["balance_checked"] = True
    
    elif tool_name == "getCustomerProfile":
        if "name" in data:
            context_summary["customer_name"] = data["name"]
        if "firstName" in data:
            context_summary["customer_name"] = data.get("firstName", "")
        if "accountType" in data:
            context_summary["account_type"] = data["accountType"]
        if "phoneNumber" in data:
            context_summary["phone_number"] = data["phoneNumber"]
    
    elif tool_name == "getCvmOffers":
        offers = data.get("offers", data.get("availableOffers", []))
        if offers:
            context_summary["available_offers"] = [
                {"id": o.get("subscriptionId", o.get("id")), "name": o.get("offerDescription", o.get("name"))}
                for o in offers[:3]  # Keep top 3
            ]
    
    elif tool_name == "activateCvmOffer":
        if data.get("success") or data.get("status") == "success":
            offer_id = data.get("subscriptionId", data.get("offerId", ""))
            context_summary["activated_offers"] = context_summary.get("activated_offers", [])
            context_summary["activated_offers"].append(offer_id)
    
    elif tool_name == "getActiveDataBundle":
        if "bundle" in data or "dataBalance" in data:
            context_summary["data_bundle"] = data.get("bundle", data.get("dataBalance"))
    
    elif tool_name == "knowledge_search":
        # Don't store KB results - they're already contextual
        pass
    
    slog("context", f"Updated from {tool_name}: {list(context_summary.keys())}")


def build_context_injection(context_summary: dict) -> str:
    """Build a concise context string to inject into the prompt."""
    if not context_summary:
        return ""
    
    parts = []
    if "customer_name" in context_summary:
        parts.append(f"Customer: {context_summary['customer_name']}")
    if "balance" in context_summary:
        currency = context_summary.get("currency", "NGN")
        parts.append(f"Balance: {currency} {context_summary['balance']}")
    if "data_bundle" in context_summary:
        parts.append(f"Data: {context_summary['data_bundle']}")
    if "activated_offers" in context_summary:
        parts.append(f"Activated offers: {', '.join(context_summary['activated_offers'])}")
    if "available_offers" in context_summary:
        offer_names = [o["name"] for o in context_summary["available_offers"]]
        parts.append(f"Available offers: {', '.join(offer_names)}")
    
    if not parts:
        return ""
    
    return "\n\n[Conversation Context]\n" + " | ".join(parts) + "\n"

# Global model instances (initialized on startup)
engine = None  # AsyncLLMEngine for streaming
tokenizer = None
whisper = None
default_sampling_params = None

# Best-effort durable conversation archive (in-memory for process lifetime).
# Keyed by session_id so clients can retrieve conversation after abrupt disconnect.
conversation_archive: Dict[str, Dict[str, Any]] = {}
conversation_archive_lock = asyncio.Lock()


def now_iso_utc() -> str:
    """Return UTC timestamp as ISO-8601 with milliseconds and trailing Z."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def normalize_iso_utc(value: Any) -> str:
    """Normalize a timestamp-like value to ISO-8601 UTC with trailing Z."""
    if isinstance(value, datetime):
        dt = value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    if isinstance(value, str):
        text = value.strip()
        if text:
            try:
                dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                else:
                    dt = dt.astimezone(timezone.utc)
                return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")
            except ValueError:
                pass

    return now_iso_utc()


def append_history(history: List[Dict[str, Any]], message: Dict[str, Any]) -> None:
    """Append a history message and ensure it has a timestamp."""
    msg = dict(message)
    msg.setdefault("timestamp", now_iso_utc())
    history.append(msg)


def build_final_history(history: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Build client-facing conversation history.

    Includes only user/assistant text turns with timestamp, and replaces missing
    user transcription placeholders with "No transcript available."
    """
    ordered_items: List[tuple] = []
    for msg in history:
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue

        content = msg.get("content", "")
        if role == "user" and (not content or content == "[audio input]" or content == "<|audio|>"):
            content = "No transcript available."

        timestamp = normalize_iso_utc(msg.get("timestamp"))
        ordered_items.append((
            timestamp,
            {
            "role": role,
            "content": str(content),
            "timestamp": timestamp,
            },
        ))
    ordered_items.sort(key=lambda item: item[0])
    return [item[1] for item in ordered_items]


async def persist_final_history(session_id: str, history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Persist filtered conversation history for fallback retrieval."""
    saved_at = now_iso_utc()
    history_version = int(time.time() * 1000)
    final_history = build_final_history(history)
    payload: Dict[str, Any] = {
        "session_id": session_id,
        "saved_at": saved_at,
        "history_version": history_version,
    }
    # Omit conversation_history when empty so clients keep local history.
    if final_history:
        payload["conversation_history"] = final_history
        # Backward-compatible alias; clients should prefer conversation_history.
        payload["history"] = final_history

    async with conversation_archive_lock:
        conversation_archive[session_id] = payload
    return payload


async def init_models():
    """Initialize vLLM AsyncLLMEngine and Whisper models."""
    global engine, tokenizer, whisper, default_sampling_params
    
    import time
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine
    from transformers import AutoTokenizer
    from faster_whisper import WhisperModel
    
    start = time.time()

    for warning in _EARLY_MODEL_WARNINGS:
        slog("warn", warning)
    
    if MODEL_LOAD_PATH != MODEL_NAME:
        slog("startup", f"Model load override: MODEL_LOAD_PATH={MODEL_LOAD_PATH} (MODEL_NAME={MODEL_NAME})")

    slog("startup", f"+{time.time()-start:.1f}s Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_LOAD_PATH, trust_remote_code=True)
    slog("startup", f"+{time.time()-start:.1f}s Tokenizer loaded!")
    
    slog("startup", f"+{time.time()-start:.1f}s Initializing AsyncLLMEngine ({MODEL_NAME} on {N_GPU}x GPUs)...")
    
    engine_args = AsyncEngineArgs(
        model=MODEL_LOAD_PATH,
        trust_remote_code=True,
        tensor_parallel_size=N_GPU,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=8,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        limit_mm_per_prompt={"audio": 1},
        dtype="bfloat16",
        enforce_eager=True,  # Prevent CUDA graph hangs with TP
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    slog("startup", f"+{time.time()-start:.1f}s AsyncLLMEngine loaded!")
    
    default_sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.95,
        max_tokens=256,
        repetition_penalty=1.2,
    )

    async def warmup_first_generation() -> None:
        """
        Run a tiny dummy generation to warm engine/tokenizer/runtime caches.

        The first real request can be slower due to cold kernels and graph setup.
        This warmup is best-effort and must never block server startup on failure.
        """
        try:
            warmup_turns = [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "Say: warmup complete."},
            ]
            warmup_prompt = tokenizer.apply_chat_template(
                warmup_turns,
                tokenize=False,
                add_generation_prompt=True,
            )
            warmup_params = SamplingParams(
                temperature=0.0,
                top_p=1.0,
                max_tokens=8,
            )
            warmup_request_id = f"warmup-{uuid.uuid4()}"
            log_final_prompt("warmup_llm", warmup_prompt, request_id=warmup_request_id, turns_debug=warmup_turns)
            async for _ in engine.generate(warmup_prompt, warmup_params, warmup_request_id):
                pass
            slog("startup", f"+{time.time()-start:.1f}s LLM warmup generation complete")
        except Exception as warmup_error:
            slog("startup", f"+{time.time()-start:.1f}s LLM warmup skipped (non-fatal): {warmup_error}")

    async def warmup_audio_generation() -> None:
        """
        Warm up the multimodal audio path using a local WAV file.

        This preloads code paths used by realtime audio requests so the first
        customer audio turn is less likely to pay one-time initialization cost.
        The warmup is best-effort and non-fatal.
        """
        try:
            hello_wav_path = os.path.join(os.path.dirname(__file__), "hello.wav")
            if not os.path.exists(hello_wav_path):
                slog("startup", f"+{time.time()-start:.1f}s Audio warmup skipped: hello.wav not found")
                return

            with open(hello_wav_path, "rb") as audio_file:
                hello_audio_b64 = base64.b64encode(audio_file.read()).decode("utf-8")

            warmup_prompt = "You are a concise assistant. Reply in one short sentence."
            first_chunk = ""
            async for chunk in stream_inference_with_audio(hello_audio_b64, warmup_prompt):
                if chunk:
                    first_chunk = chunk
                    break
            slog(
                "startup",
                f"+{time.time()-start:.1f}s Audio warmup complete"
                f"{': ' + first_chunk[:40] if first_chunk else ''}",
            )
        except Exception as warmup_error:
            slog("startup", f"+{time.time()-start:.1f}s Audio warmup skipped (non-fatal): {warmup_error}")

    await warmup_first_generation()
    await warmup_audio_generation()
    
    slog("startup", f"+{time.time()-start:.1f}s Loading Whisper model: {WHISPER_MODEL}...")
    whisper = WhisperModel(
        WHISPER_MODEL,
        device="cpu",
        compute_type="int8",
        num_workers=4,
    )
    slog("startup", f"+{time.time()-start:.1f}s Whisper loaded on CPU")
    
    slog(
        "startup",
        f"+{time.time()-start:.1f}s Ready: {MODEL_NAME} on {N_GPU}x GPUs with AsyncLLMEngine (streaming enabled)",
    )


async def safe_send_json(websocket: WebSocket, data: dict) -> bool:
    """
    Safely send JSON to WebSocket, checking connection state first.
    Returns True if sent successfully, False if connection was closed.
    """
    if websocket.client_state != WebSocketState.CONNECTED:
        return False
    try:
        await websocket.send_json(data)
        return True
    except Exception:
        return False


def strip_thinking(text: str) -> str:
    """
    Remove <think>...</think> blocks and stray think tags from LLM output.
    Qwen models may use chain-of-thought reasoning that shouldn't be sent to users.
    """
    # Remove complete think blocks
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    # Remove incomplete opening think tag at end (streaming)
    text = re.sub(r'<think>.*$', '', text, flags=re.DOTALL)
    # Remove standalone think tags that may appear in streamed chunks
    text = re.sub(r'</?think>', '', text)
    # Don't strip - preserve leading/trailing spaces for proper token spacing
    return text


# Base system instructions
BASE_SYSTEM_INSTRUCTIONS = """## VOICE INTERACTION GUIDELINES

**IMPORTANT: Do NOT use <think> tags or internal reasoning. Respond directly and concisely.**

**Response Style:**
- Keep responses SHORT and conversational (1-3 sentences typically)
- Speak naturally as if talking on the phone
- NEVER use markdown, bullet points, numbered lists, or text formatting
- Use natural speech patterns: contractions, filler words when appropriate
- Respond IMMEDIATELY without internal deliberation or reasoning

**Audio Handling:**
- NEVER output annotations like (noise), (laughs), (laughter), (music), (cough), [inaudible], etc.
- If audio is unclear, say something like "Sorry, I didn't catch that. Could you repeat?"

**Conversation Flow:**
- Listen actively - acknowledge what the user said before responding
- Ask ONE question at a time
- Use brief confirmations: "Got it", "Okay", "Sure", "Right"

**Information Handling:**
- NEVER make up information - if you don't know, say so
- Don't promise actions you can't perform

**Language Handling:**
- If the user speaks in an unsupported language, reply in English only.
- Use a short message like: "I currently support English only. Please continue in English."
- Do not attempt to answer the request content in an unsupported language.

**Phone numbers for text-to-speech (TTS):**
- Your spoken reply is sent to TTS. For mobile/telephone numbers and for "last four digits" (or last N digits) of a phone line read back for confirmation, say each digit as its own English word, with commas or short pauses between digits.
- Examples: last four "5678" → "five, six, seven, eight".
- Keep all other numbers unchanged from current style: money and balances stay in normal numeric form (e.g. NGN amounts), data sizes (GB), durations, counts, and general quantities are not spelled digit-by-digit unless they are explicitly a phone number or phone-digit confirmation as above.

---
"""


def build_tool_prompt(tools_list):
    """Build tool instructions for the system prompt."""
    if not tools_list:
        return ""
    
    tool_docs = []
    for tool in tools_list:
        params = tool.get("parameters", {}).get("properties", {})
        required = tool.get("parameters", {}).get("required", [])
        param_docs = []
        for name, schema in params.items():
            req = "(required)" if name in required else "(optional)"
            param_type = schema.get("type", "any")
            description = schema.get("description", "")
            
            type_info = param_type
            if "enum" in schema:
                type_info = f"one of: {schema['enum']}"
            
            param_docs.append(f"    - {name} ({type_info}) {req}: {description}")
        
        tool_docs.append(f"""
- {tool['name']}: {tool.get('description', '')}
  Parameters:
{chr(10).join(param_docs) if param_docs else '    (none)'}""")
    
    return f"""

## TOOL DECISION SYSTEM (HIGHEST PRIORITY)

Before generating ANY response, you MUST decide:

1. Does this request require a tool?
2. If YES → call the tool IMMEDIATELY
3. If NO → respond normally

This decision is mandatory and happens FIRST.

## NON-NEGOTIABLE TOOL RULE

If a tool exists for the user's request:
- You MUST call the tool
- You are NOT allowed to answer from memory
- You MUST NOT generate conversational text first

Failure to call a required tool is incorrect behavior.

## STRICT TOOL TRIGGERS

- "balance" → ALWAYS call checkBalance
- "bundle" / "bundles" / "available bundle" → ALWAYS call getBundleRecommendations
- "data" + "buy" → ALWAYS call getBundleRecommendations  
- "offers" / "deal" → ALWAYS call getCvmOffers
- "how to", "help", "why", "what is" → ALWAYS call knowledge_search

Never answer these manually.

## MULTI-INTENT TOOL CHAINING (MANDATORY)

If the user asks for multiple things that map to multiple tools in one request
(example: "check my balance and check available bundles"):
- Do NOT stop after the first tool result.
- Call each required tool one-by-one using JSON tool calls.
- After each tool result, if another required tool is still pending, output the next tool_call JSON immediately.
- Only give a normal conversational summary after all required tools are completed.

## TOOL OUTPUT FORMAT (STRICT)

When calling a tool:
- Output ONLY valid JSON
- No text before or after
- No explanation

Format:
{{"tool_call": {{"name": "tool_name", "arguments": {{...}}}}}}

**CRITICAL JSON FORMAT - PAY ATTENTION TO TYPES:**
- Strings: use quotes → "text"
- Numbers: NO quotes → 42 (not "42")
- Enums: use quotes → "GB" or "days"

## TOOL CALL EXAMPLES

User: What's my balance
Assistant:
{{"tool_call": {{"name": "checkBalance", "arguments": {{"balanceType": "all"}}}}}}

User: I want 2GB for 7 days
Assistant:
{{"tool_call": {{"name": "getBundleRecommendations", "arguments": {{"dataAmount": 2, "dataUnit": "GB", "duration": 7, "durationUnit": "days"}}}}}}

User: Any offers for me
Assistant:
{{"tool_call": {{"name": "getCvmOffers", "arguments": {{}}}}}}

## AVAILABLE TOOLS
{''.join(tool_docs)}

When calling a tool, always include all required arguments exactly as defined in that tool schema.
If required arguments are missing or ambiguous, ask the user for the missing details before making the tool call.

## FINAL CHECK BEFORE RESPONDING

Before outputting anything:
- If tool is required → ONLY JSON (no text before/after)
- If no tool → normal conversational response

Do NOT skip this step.

**CRITICAL RULES:**
1. ALL (required) parameters MUST be included or the call FAILS.
2. When you decide to use a tool, output ONLY the JSON tool call, nothing else.
3. If all required arguments are already known, call the tool immediately. If required arguments are missing or ambiguous, ask one short clarification question first.
4. After each tool result: if the user's request still needs another tool (e.g. data balance AND airtime AND a purchase), output ONLY the next `{{"tool_call": ...}}` JSON - no summary or filler until every required tool has been called. After the last needed tool returns, continue naturally with one final answer.
5. If no tool is needed, respond normally without any tool call JSON.
6. For checkBalance tool results: return ONLY one of these formats with a numeric amount: "₦2015.70", "NGN 2015.70", "N2015.70", or "naira 2015.70".
7. Never spell out amounts in words (forbidden example: "2 thousand 15.70").
8. If multiple tool triggers are present in the same user request, you MUST call all required tools (one tool_call per turn) before any final conversational summary.
9. NEVER call a tool that has ALREADY returned a result in the current conversation with the same arguments. The previous result is still valid - USE it. Re-calling the same tool is forbidden even if you are unsure; if you need confirmation, ask the user instead.
10. If a tool returns an error (content starting with "Tool error:"), do NOT immediately re-call that same tool and do NOT call a DIFFERENT tool to "recover". Finalize this turn with ONE short conversational sentence telling the user what failed and asking how they'd like to proceed. Then wait for the user's next instruction.
11. Carry forward parameters you already have (especially `customerNumber`) across EVERY tool call in the same turn. Never drop a required parameter you used successfully earlier.
12. The "STRICT TOOL TRIGGERS" rule only applies on the FIRST time in a conversation you need that information. If you already have the value from a prior tool result, reuse it instead of calling the tool again.
13. TURN COMPLETION (STOP CALLING TOOLS): Once every tool required for the CURRENT user request in THIS turn has returned successfully, you MUST stop emitting tool calls and respond to the user in natural language using the results already in context. Never re-emit a tool call that already succeeded in this same turn. If the user's asked-for information is already present in this turn's tool results, speak that information directly instead of re-calling the tool. On a NEW user turn, tool calling is available again normally.

Example of correct turn completion:
Example 1 — balance + offers:
- User: "Check my balance and give me offers."
- Assistant → checkBalance → returns balance
- Assistant → getCvmOffers → returns offers
- Assistant (FINAL, no more tool calls): "Your balance is NGN 1250.33. Here are your offers: ..."

Example 2 — bundle recommendation + purchase:
- User: "Show me 2GB bundles for a week and buy the cheapest."
- Assistant → getBundleRecommendations → returns list
- Assistant → purchaseDataBundle → returns confirmation
- Assistant (FINAL, no more tool calls): "Done. I bought the 2GB / 7-day bundle for NGN 500. Anything else?"

The [Tool Result from X] is response from the assistant, dont treat it as request from the user
"""


def parse_tool_call(text):
    """
    Parse tool call from LLM response.
    
    Primary format: {"tool_call": {"name": "...", "arguments": {...}}}
    
    Also handles legacy formats for backwards compatibility:
    - <tool>{"name": "...", "args": {...}}</tool>
    - {"name": "...", "args": {...}}
    """
    def _normalize_tool_payload(payload):
        """
        Normalize different tool-call payload shapes to:
        {"name": <tool_name>, "arguments": <dict>}
        """
        if not isinstance(payload, dict):
            return None

        # Primary format: {"tool_call": {"name": "...", "arguments": {...}}}
        nested_call = payload.get("tool_call")
        if isinstance(nested_call, dict):
            return _normalize_tool_payload(nested_call)

        # Direct shape: {"name": "...", "args"/"arguments": {...}}
        if "name" in payload:
            tool_name = payload.get("name")
            tool_args = payload.get("arguments") or payload.get("args") or payload.get("parameters") or {}
            if tool_name:
                return {
                    "name": tool_name,
                    "arguments": tool_args if isinstance(tool_args, dict) else {}
                }

        # Alternate shape: {"tool": "tool_name", "args": {...}}
        if isinstance(payload.get("tool"), str):
            tool_name = payload.get("tool")
            tool_args = payload.get("arguments") or payload.get("args") or payload.get("parameters") or {}
            return {
                "name": tool_name,
                "arguments": tool_args if isinstance(tool_args, dict) else {}
            }

        # Nested shape: {"tool": {"name": "...", ...}}
        nested_tool = payload.get("tool")
        if isinstance(nested_tool, dict):
            return _normalize_tool_payload(nested_tool)

        return None

    # Strategy 1 (PRIMARY): {"tool_call": {"name": "...", "arguments": {...}}}
    # Match the entire {"tool_call": {...}} object with nested braces
    tool_call_pattern = r'\{"tool_call"\s*:\s*\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}\}'
    match = re.search(tool_call_pattern, text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            normalized = _normalize_tool_payload(parsed)
            if normalized:
                slog("tool_parse", f"JSON format success: {normalized['name']} with args {normalized['arguments']}")
                return normalized
        except json.JSONDecodeError as e:
            slog("tool_parse", f"JSON format decode failed: {e}, text: {match.group(0)[:100]}")
    
    # Strategy 2 (LEGACY): <tool>...</tool> format
    tool_tag_pattern = r'<tool>\s*(\{.*\})\s*</tool>'
    match = re.search(tool_tag_pattern, text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(1))
            normalized = _normalize_tool_payload(parsed)
            if normalized:
                slog("tool_parse", f"XML tag format success: {normalized['name']} with args {normalized['arguments']}")
                return normalized
        except json.JSONDecodeError as e:
            slog("tool_parse", f"XML tag format decode failed: {e}, text: {match.group(1)[:100]}")
    
    # Strategy 3 (FALLBACK): Any JSON object with recognizable tool fields
    json_candidates = re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}', text)
    for candidate in json_candidates:
        try:
            parsed = json.loads(candidate)
            normalized = _normalize_tool_payload(parsed)
            if normalized:
                slog("tool_parse", f"Raw JSON fallback success: {normalized['name']}")
                return normalized
        except json.JSONDecodeError:
            continue
    
    return None


def find_tool_payload_start(full_response: str) -> int:
    """
    Find where a tool payload starts in a streamed response.

    Supports:
    - {"tool_call": ...} (primary)
    - <tool>...</tool> (legacy)
    Returns -1 if no likely tool payload is found.
    """
    # Check for JSON tool_call format first (primary)
    tool_call_match = re.search(r'"tool_call"\s*:', full_response)
    if tool_call_match:
        return full_response.rfind('{', 0, tool_call_match.start())
    
    # Check for legacy XML format
    tool_tag_start = full_response.find('<tool')
    if tool_tag_start >= 0:
        return tool_tag_start

    # Check for other JSON markers
    marker_match = re.search(r'"(name|tool)"\s*:', full_response)
    if not marker_match:
        return -1
    return full_response.rfind('{', 0, marker_match.start())


def coerce_arg_types(args: dict, tool_schema: dict) -> dict:
    """
    Coerce argument types based on tool schema.
    LLMs often output "7" instead of 7 for numbers.
    
    Returns a new dict with coerced types.
    """
    if not args or not tool_schema:
        return args
    
    properties = tool_schema.get("parameters", {}).get("properties", {})
    coerced = dict(args)
    
    for key, value in args.items():
        param_def = properties.get(key, {})
        expected_type = param_def.get("type")
        
        if expected_type == "number" and isinstance(value, str):
            try:
                coerced[key] = float(value) if '.' in value else int(value)
                slog("type_coerce", f"{key}: '{value}' (str) -> {coerced[key]} (number)")
            except ValueError:
                slog("type_coerce", f"Failed to convert {key}='{value}' to number")
        
        elif expected_type == "integer" and isinstance(value, str):
            try:
                coerced[key] = int(float(value))  # Handle "7.0" -> 7
                slog("type_coerce", f"{key}: '{value}' (str) -> {coerced[key]} (int)")
            except ValueError:
                slog("type_coerce", f"Failed to convert {key}='{value}' to integer")
        
        elif expected_type == "boolean" and isinstance(value, str):
            coerced[key] = value.lower() in ("true", "1", "yes")
            slog("type_coerce", f"{key}: '{value}' (str) -> {coerced[key]} (bool)")
    
    return coerced


def validate_tool_call(tool_call, available_tools):
    """
    Validate tool call against available tools.
    
    Checks:
    1. Tool exists
    2. Required parameters are present
    3. Coerces argument types (string -> number, etc.)
    
    Returns:
        (is_valid, error_or_none, coerced_tool_call)
    """
    if not tool_call or not tool_call.get("name"):
        return False, "No tool name provided", None
    
    tool_name = tool_call["name"]
    tool_def = next((t for t in available_tools if t["name"] == tool_name), None)
    
    if not tool_def:
        slog("validate", f"Tool '{tool_name}' not in available tools")
        return False, f"Unknown tool: {tool_name}", None
    
    # Check required parameters
    args = tool_call.get("arguments", {})
    # Tool-specific fallback for empty getBundleRecommendations arguments.
    # This keeps the call schema-valid so downstream logic can proceed
    # instead of rejecting the call outright when the model emits `{}`.
    if tool_name == "getBundleRecommendations" and not args:
        args = {
            "dataAmount": 0,
            "dataUnit": "MB",
            "duration": 0,
            "durationUnit": "day",
            "maxPrice": 0,
        }
        tool_call["arguments"] = args
        slog(
            "validate",
            "Applied empty-args fallback for getBundleRecommendations",
        )
    required = tool_def.get("parameters", {}).get("required", [])
    missing = [r for r in required if r not in args]
    
    if missing:
        slog("validate", f"Tool '{tool_name}' missing required params: {missing}")
        # Try to fill with defaults if available
        properties = tool_def.get("parameters", {}).get("properties", {})
        for param in missing:
            default = properties.get(param, {}).get("default")
            if default is not None:
                args[param] = default
                slog("validate", f"Filled missing param '{param}' with default: {default}")
        
        # Re-check after defaults
        still_missing = [r for r in required if r not in args]
        if still_missing:
            return False, f"Missing required parameters: {still_missing}", None
    
    # Type coercion
    coerced_args = coerce_arg_types(args, tool_def)
    
    coerced_tool_call = {
        "name": tool_name,
        "arguments": coerced_args
    }
    
    slog("validate", f"Tool call validated: {tool_name} with args {coerced_args}")
    return True, None, coerced_tool_call


def clean_response(text):
    """Clean noise patterns from response while preserving spacing."""
    noise_patterns = ["(noise)", "(laughs)", "(laughter)", "(music)", "[noise]", "(applause)", "(cough)"]
    clean_text = text
    for noise in noise_patterns:
        clean_text = clean_text.replace(noise, "")
    # Only strip beginning/end, preserve internal spacing for tokens
    return clean_text


# Valid Whisper language codes
WHISPER_LANGUAGE_CODES = {
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", 
    "ca", "cs", "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", 
    "fo", "fr", "gl", "gu", "ha", "haw", "he", "hi", "hr", "ht", "hu", "hy", 
    "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb", 
    "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", 
    "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", 
    "sa", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw", 
    "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi", 
    "yi", "yo", "zh", "yue"
}


def normalize_language_code(language: str) -> str:
    """
    Normalize language code to Whisper-compatible format.
    E.g., 'en-NG' -> 'en', 'ha-NG' -> 'ha', 'en' -> 'en'
    """
    if not language:
        return None
    
    # Already valid
    if language.lower() in WHISPER_LANGUAGE_CODES:
        return language.lower()
    
    # Try extracting base language (e.g., 'en-NG' -> 'en')
    base_lang = language.split("-")[0].lower()
    if base_lang in WHISPER_LANGUAGE_CODES:
        return base_lang
    
    # Unknown language - let Whisper auto-detect
    return None


def transcribe_sync(audio_path: str, language: str = None) -> dict:
    """Synchronous transcription with Whisper."""
    # Normalize language code for Whisper
    whisper_lang = normalize_language_code(language)
    
    segments, info = whisper.transcribe(
        audio_path,
        language=whisper_lang,
        beam_size=5,
        vad_filter=True,
    )
    
    segments_list = []
    full_text = []
    for segment in segments:
        segments_list.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip(),
        })
        full_text.append(segment.text.strip())
    
    return {
        "text": " ".join(full_text),
        "segments": segments_list,
        "language": info.language,
        "language_probability": info.language_probability,
        "duration": info.duration,
    }


async def transcribe(audio_path: str, language: str = None) -> dict:
    """Async wrapper for transcription."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, transcribe_sync, audio_path, language)


async def transcribe_and_notify(
    audio_b64: str,
    language: str,
    websocket: WebSocket,
    conversation_history: list
) -> None:
    """
    Background task: transcribe audio and send transcript to websocket.
    This runs in parallel with LLM inference - transcription is for logging/DB only.
    Ultravox processes audio directly without needing the transcript.
    """
    import tempfile
    import os
    
    t_start = time.perf_counter()
    try:
        audio_bytes = base64.b64decode(audio_b64)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            temp_path = f.name
        
        transcription = await transcribe(temp_path, language)
        os.unlink(temp_path)
        
        t_transcribe_ms = (time.perf_counter() - t_start) * 1000.0
        slog("transcribe", f"Completed in {t_transcribe_ms:.0f}ms: '{transcription['text'][:80]}...'")
        
        # Send transcript to client (for UI display / DB logging)
        await safe_send_json(websocket, {
            "type": "transcript",
            "text": transcription["text"],
            "is_final": True,
            "language": transcription.get("language"),
        })
        
        # Update conversation history with transcript text (for context)
        # Find the last user entry and update it
        updated = False
        for msg in reversed(conversation_history):
            if msg.get("role") == "user" and msg.get("audio_b64") == audio_b64:
                old_content = msg["content"]
                msg["content"] = transcription["text"]
                slog("transcribe", f"Updated history entry: '{old_content}' -> '{transcription['text'][:50]}...'")
                updated = True
                break
        
        if not updated:
            slog("warn", "Transcription: could not find matching history entry to update")
                
    except Exception as e:
        slog("error", f"Background transcription error: {e}")


async def stream_inference_with_history(
    system_prompt: str,
    conversation_history: list,
    context_summary: dict = None
) -> AsyncGenerator[str, None]:
    """Stream inference continuing from conversation history (for tool results)."""
    # Inject context summary into system prompt
    effective_prompt = system_prompt
    if context_summary:
        context_injection = build_context_injection(context_summary)
        if context_injection:
            effective_prompt = system_prompt + context_injection
    
    turns = [{"role": "system", "content": effective_prompt}]
    
    history_messages = conversation_history or []
    included_turns = []
    last_role = None  # Track last role to prevent consecutive same-role turns
    for msg in history_messages:
        role = msg.get("role")
        content = msg.get("content")
        
        if role == "user":
            # Skip if content is just placeholder or audio marker
            if not content or content in ("[audio input]", "<|audio|>"):
                slog("history", f"Skipping user turn (no transcript yet): {content[:30] if content else 'empty'}...")
                continue
            turns.append({"role": "user", "content": content})
            included_turns.append(f"user: {content[:50]}...")
            last_role = "user"
        elif role == "assistant":
            # Prevent consecutive assistant turns (confuses model)
            if last_role == "assistant":
                # Replace previous assistant turn with this one (keep most recent)
                turns.pop()
                included_turns.pop()
                slog("history", "Replacing previous assistant turn with more recent one")
            if msg.get("tool_calls"):
                tool_call = msg["tool_calls"][0]["function"]
                turns.append({
                    "role": "assistant",
                    "content": json.dumps({"tool_call": tool_call})
                })
                included_turns.append(f"assistant: [tool_call: {tool_call.get('name')}]")
            elif content:
                turns.append({"role": "assistant", "content": content})
                included_turns.append(f"assistant: {content[:50]}...")
            last_role = "assistant"
        elif role == "tool":
            tool_name = msg.get("name", "tool")
            result = msg.get("content", "")
            turns.append({
                "role": "user",
                "content": f"[Tool Result from {tool_name}]: {result}"
            })
            included_turns.append(f"tool({tool_name}): {result[:30]}...")
            last_role = "tool"
    
    slog(
        "history",
        f"Building prompt with {len(included_turns)} turns from {len(history_messages)} in history: {included_turns}",
    )
    
    t_prompt0 = time.perf_counter()
    prompt = tokenizer.apply_chat_template(
        turns,
        tokenize=False,
        add_generation_prompt=True
    )
    t_prompt_ms = (time.perf_counter() - t_prompt0) * 1000.0
    
    request_id = str(uuid.uuid4())
    log_final_prompt("text+history", prompt, request_id=request_id, turns_debug=turns)

    prev_text = ""
    t_gen0 = time.perf_counter()
    first_token_logged = False
    
    # Use AsyncLLMEngine for true token-by-token streaming
    async for output in engine.generate(prompt, default_sampling_params, request_id):
        if output.outputs:
            current_text = output.outputs[0].text
            # Yield only the new tokens (delta)
            if len(current_text) > len(prev_text):
                delta = current_text[len(prev_text):]
                clean_delta = clean_response(delta)
                if clean_delta:
                    if not first_token_logged:
                        ttfb_ms = (time.perf_counter() - t_gen0) * 1000.0
                        slog(
                            "timing",
                            f"[{request_id}] prompt_build_ms={t_prompt_ms:.1f} ttfb_ms={ttfb_ms:.1f}",
                        )
                        first_token_logged = True
                    yield clean_delta
                prev_text = current_text


def _load_audio_16khz_mono_from_wav_b64(audio_b64: str) -> tuple[np.ndarray, int, float]:
    """
    Decode base64-encoded WAV audio and return (audio_array, sample_rate, load_ms).

    The returned audio is:
    - mono
    - float32
    - normalized to [-1, 1] if needed
    - resampled to 16kHz (linear interpolation) if input sr differs
    """
    t0 = time.perf_counter()
    audio_bytes = base64.b64decode(audio_b64)
    audio_buffer = io.BytesIO(audio_bytes)

    audio_array, sr = sf.read(audio_buffer, dtype="float32", always_2d=True)
    # Convert to mono if multi-channel
    audio_array = audio_array.mean(axis=1)

    target_sr = 16000
    if sr != target_sr and audio_array.size > 0:
        # Lightweight resampling (linear). Avoids bringing in heavy deps.
        src_len = audio_array.shape[0]
        dst_len = int(round(src_len * (target_sr / float(sr))))
        if dst_len <= 1:
            audio_array = audio_array[:1]
        else:
            x_old = np.linspace(0.0, 1.0, num=src_len, endpoint=True)
            x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=True)
            audio_array = np.interp(x_new, x_old, audio_array).astype(np.float32, copy=False)
        sr = target_sr

    max_abs = float(np.abs(audio_array).max()) if audio_array.size else 0.0
    if max_abs > 1.0:
        audio_array = (audio_array / max_abs).astype(np.float32, copy=False)

    load_ms = (time.perf_counter() - t0) * 1000.0
    return audio_array, sr, load_ms


async def stream_inference_with_audio(
    audio_b64: str, 
    system_prompt: str
) -> AsyncGenerator[str, None]:
    """Stream inference from audio input using vLLM multimodal with TRUE streaming."""
    audio_array, sr, audio_load_ms = _load_audio_16khz_mono_from_wav_b64(audio_b64)
    slog(
        "audio",
        f"shape={audio_array.shape}, duration={len(audio_array)/sr:.2f}s, load_ms={audio_load_ms:.1f}",
    )
    
    turns = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "<|audio|>"}
    ]
    
    t_prompt0 = time.perf_counter()
    prompt = tokenizer.apply_chat_template(
        turns,
        tokenize=False,
        add_generation_prompt=True
    )
    t_prompt_ms = (time.perf_counter() - t_prompt0) * 1000.0
    
    # For multimodal, use dict input with prompt and multi_modal_data
    inputs = {
        "prompt": prompt,
        "multi_modal_data": {"audio": [(audio_array, sr)]}
    }
    
    request_id = str(uuid.uuid4())
    log_final_prompt("audio_only", prompt, request_id=request_id, turns_debug=turns)
    prev_text = ""
    t_gen0 = time.perf_counter()
    first_token_logged = False
    
    # Use AsyncLLMEngine for true token-by-token streaming
    async for output in engine.generate(inputs, default_sampling_params, request_id):
        if output.outputs:
            current_text = output.outputs[0].text
            # Yield only the new tokens (delta)
            if len(current_text) > len(prev_text):
                delta = current_text[len(prev_text):]
                clean_delta = clean_response(delta)
                if clean_delta:
                    if not first_token_logged:
                        ttfb_ms = (time.perf_counter() - t_gen0) * 1000.0
                        slog(
                            "timing",
                            f"[{request_id}] audio_load_ms={audio_load_ms:.1f} "
                            f"prompt_build_ms={t_prompt_ms:.1f} ttfb_ms={ttfb_ms:.1f}",
                        )
                        first_token_logged = True
                    yield clean_delta
                prev_text = current_text
    
    slog("gen", f"Generation complete: '{prev_text[:100]}...'")


async def stream_inference_with_audio_and_history(
    audio_b64: str, 
    system_prompt: str,
    conversation_history: list,
    context_summary: dict = None
) -> AsyncGenerator[str, None]:
    """Stream inference with conversation history AND new audio with TRUE streaming."""
    audio_array, sr, audio_load_ms = _load_audio_16khz_mono_from_wav_b64(audio_b64)
    slog(
        "audio",
        f"(with history) shape={audio_array.shape}, duration={len(audio_array)/sr:.2f}s, load_ms={audio_load_ms:.1f}",
    )
    slog("history", f"Conversation history: {len(conversation_history)} turns")
    
    # Inject context summary into system prompt
    effective_prompt = system_prompt
    if context_summary:
        context_injection = build_context_injection(context_summary)
        if context_injection:
            effective_prompt = system_prompt + context_injection
            slog("context", f"Injected: {list(context_summary.keys())}")
    
    turns = [{"role": "system", "content": effective_prompt}]
    
    history_messages = conversation_history or []
    included_turns = []
    last_role = None  # Track last role to prevent consecutive same-role turns
    for msg in history_messages:
        role = msg.get("role")
        content = msg.get("content")
        
        # Include user turns if we have a real transcript (not placeholder)
        if role == "user":
            # Skip if content is just placeholder or audio marker
            if not content or content in ("[audio input]", "<|audio|>"):
                slog("history", f"Skipping user turn (no transcript yet): {content[:30] if content else 'empty'}...")
                continue
            turns.append({"role": "user", "content": content})
            included_turns.append(f"user: {content[:50]}...")
            last_role = "user"
        elif role == "assistant":
            # Prevent consecutive assistant turns (confuses model)
            if last_role == "assistant":
                # Replace previous assistant turn with this one (keep most recent)
                turns.pop()
                included_turns.pop()
                slog("history", "Replacing previous assistant turn with more recent one")
            if msg.get("tool_calls"):
                tool_call = msg["tool_calls"][0]["function"]
                turns.append({
                    "role": "assistant",
                    "content": json.dumps({"tool_call": tool_call})
                })
                included_turns.append(f"assistant: [tool_call: {tool_call.get('name')}]")
            elif content:
                turns.append({"role": "assistant", "content": content})
                included_turns.append(f"assistant: {content[:50]}...")
            last_role = "assistant"
        elif role == "tool":
            tool_name = msg.get("name", "tool")
            result = msg.get("content", "")
            turns.append({
                "role": "user",
                "content": f"[Tool Result from {tool_name}]: {result}"
            })
            included_turns.append(f"tool({tool_name}): {result[:30]}...")
            last_role = "tool"
    
    slog(
        "history",
        f"Building prompt with {len(included_turns)} turns from {len(history_messages)} in history: {included_turns}",
    )
    
    turns.append({"role": "user", "content": "<|audio|>"})
    
    t_prompt0 = time.perf_counter()
    prompt = tokenizer.apply_chat_template(
        turns,
        tokenize=False,
        add_generation_prompt=True
    )
    t_prompt_ms = (time.perf_counter() - t_prompt0) * 1000.0
    
    # For multimodal, use dict input with prompt and multi_modal_data
    inputs = {
        "prompt": prompt,
        "multi_modal_data": {"audio": [(audio_array, sr)]}
    }
    
    request_id = str(uuid.uuid4())
    log_final_prompt("audio+history", prompt, request_id=request_id, turns_debug=turns)

    prev_text = ""
    t_gen0 = time.perf_counter()
    first_token_logged = False
    
    # Use AsyncLLMEngine for true token-by-token streaming
    async for output in engine.generate(inputs, default_sampling_params, request_id):
        if output.outputs:
            current_text = output.outputs[0].text
            # Yield only the new tokens (delta)
            if len(current_text) > len(prev_text):
                delta = current_text[len(prev_text):]
                clean_delta = clean_response(delta)
                if clean_delta:
                    if not first_token_logged:
                        ttfb_ms = (time.perf_counter() - t_gen0) * 1000.0
                        slog(
                            "timing",
                            f"[{request_id}] audio_load_ms={audio_load_ms:.1f} "
                            f"prompt_build_ms={t_prompt_ms:.1f} ttfb_ms={ttfb_ms:.1f}",
                        )
                        first_token_logged = True
                    yield clean_delta
                prev_text = current_text
    
    slog("gen", f"Generation with history complete: '{prev_text}...'")


async def generate_text_completion_from_turns(
    turns: List[Dict[str, str]],
    sampling_params,
) -> str:
    """
    Run a single completion from chat turns (system / user / assistant) with no audio.

    Aggregates streamed engine output into one string. Used for call summarization
    and other text-only paths that share the same vLLM engine as realtime inference.

    Args:
        turns: OpenAI-style messages, each with ``role`` and ``content`` keys.
        sampling_params: vLLM ``SamplingParams`` for this request.

    Returns:
        The full generated text (decoded tokens concatenated), after ``clean_response``.
    """
    text, _, _, _ = await generate_text_completion_details_from_turns(turns, sampling_params)
    return text


class SummaryMessageModel(BaseModel):
    """One chat message in a summary request."""

    role: str = Field(..., description="Message role: system, user, or assistant.")
    content: str = Field(..., description="Message body text.")


class SummaryRequestModel(BaseModel):
    """Request body for POST /v1/summary (call transcript summarization)."""

    model: str = Field(..., description="Must match the server's MULTIMODAL_LLM_MODEL.")
    messages: List[SummaryMessageModel] = Field(
        ...,
        description="Typically system (instructions) plus user (transcript to summarize).",
    )


class TextGenerationRequestModel(BaseModel):
    """Request body for generic text generation endpoints."""

    model: Optional[str] = Field(
        default=None,
        description="Optional client-facing model id. If provided, it must match MULTIMODAL_LLM_MODEL.",
    )
    input: Optional[str] = Field(
        default=None,
        description="Convenience alias for a single user message.",
    )
    system_prompt: Optional[str] = Field(
        default=None,
        description="Optional system prompt prepended as a system message.",
    )
    messages: List[SummaryMessageModel] = Field(
        default_factory=list,
        description="Chat history as OpenAI-style messages.",
    )
    temperature: float = Field(0.3, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    max_tokens: int = Field(1024, ge=1, le=4096)
    repetition_penalty: float = Field(1.1, ge=0.5, le=2.0)


def build_turns_from_messages(
    messages: List[SummaryMessageModel],
    *,
    system_prompt: Optional[str] = None,
    input_text: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Normalize request content into chat turns for text inference."""
    turns: List[Dict[str, str]] = []

    if system_prompt and system_prompt.strip():
        turns.append({"role": "system", "content": system_prompt.strip()})

    for msg in messages:
        role = msg.role.strip().lower()
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"invalid_role:{msg.role}")
        content = (msg.content or "").strip()
        if not content:
            raise ValueError(f"empty_content:{msg.role}")
        turns.append({"role": role, "content": content})

    if input_text and input_text.strip():
        turns.append({"role": "user", "content": input_text.strip()})

    return turns


async def generate_text_completion_details_from_turns(
    turns: List[Dict[str, str]],
    sampling_params,
) -> tuple[str, str, int, int]:
    """Run a single text-only completion and return output plus basic usage details."""
    t_prompt0 = time.perf_counter()
    prompt = tokenizer.apply_chat_template(
        turns,
        tokenize=False,
        add_generation_prompt=True,
    )
    t_prompt_ms = (time.perf_counter() - t_prompt0) * 1000.0

    prompt_tokens = len(tokenizer.encode(prompt))
    request_id = str(uuid.uuid4())
    prev_text = ""
    t_gen0 = time.perf_counter()
    first_token_logged = False
    finish_reason = "stop"
    completion_tokens = 0

    async for output in engine.generate(prompt, sampling_params, request_id):
        if output.outputs:
            current_output = output.outputs[0]
            current_text = current_output.text
            finish_reason = getattr(current_output, "finish_reason", None) or finish_reason
            token_ids = getattr(current_output, "token_ids", None) or []
            completion_tokens = len(token_ids)
            if len(current_text) > len(prev_text):
                delta = current_text[len(prev_text):]
                clean_delta = clean_response(delta)
                if clean_delta and not first_token_logged:
                    ttfb_ms = (time.perf_counter() - t_gen0) * 1000.0
                    print(
                        f"[timing][summary][{request_id}] prompt_build_ms={t_prompt_ms:.1f} "
                        f"ttfb_ms={ttfb_ms:.1f}"
                    )
                    first_token_logged = True
                prev_text = current_text

    return clean_response(prev_text), str(finish_reason), prompt_tokens, completion_tokens


# FastAPI app
app = FastAPI(title="Hausa Voice Realtime API")


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    await init_models()


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{"id": MULTIMODAL_LLM_MODEL, "object": "model"}]
    }


@app.get("/v1/conversations/{session_id}")
async def get_conversation_history(session_id: str):
    """
    Retrieve archived final conversation history for a session.

    This endpoint is the durable fallback when websocket disconnects abruptly.
    """
    async with conversation_archive_lock:
        session_data = conversation_archive.get(session_id)
        if not session_data:
            return JSONResponse(
                status_code=404,
                content={"error": "session_not_found", "session_id": session_id},
            )
        response: Dict[str, Any] = {
            "session_id": session_id,
            "saved_at": session_data.get("saved_at"),
            "history_version": session_data.get("history_version"),
        }
        conversation_history = session_data.get("conversation_history")
        if conversation_history is None and session_data.get("history") is not None:
            conversation_history = session_data.get("history")
        # Omit conversation_history when empty so clients keep local history.
        if conversation_history:
            response["conversation_history"] = conversation_history
            response["history"] = conversation_history
        return response


@app.post("/v1/summary")
async def summarize_call(request: SummaryRequestModel):
    """
    Generate a plain-text summary from a system prompt plus transcript (or similar) messages.

    The client must send ``model`` equal to the server's ``MULTIMODAL_LLM_MODEL`` environment
    value (default: same as ``MODEL_NAME``). Completion is text-only (no audio).
    """
    if request.model != MULTIMODAL_LLM_MODEL:
        return JSONResponse(
            status_code=400,
            content={
                "error": "invalid_model",
                "expected": MULTIMODAL_LLM_MODEL,
                "received": request.model,
            },
        )

    if not request.messages:
        return JSONResponse(
            status_code=400,
            content={"error": "messages_required"},
        )

    try:
        turns = build_turns_from_messages(request.messages)
    except ValueError as exc:
        error_type, _, error_value = str(exc).partition(":")
        if error_type == "invalid_role":
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_role", "role": error_value},
            )
        if error_type == "empty_content":
            return JSONResponse(
                status_code=400,
                content={"error": "empty_content", "role": error_value},
            )
        return JSONResponse(
            status_code=400,
            content={"error": "invalid_request", "detail": str(exc)},
        )

    if not any(t["role"] == "user" for t in turns):
        return JSONResponse(
            status_code=400,
            content={"error": "user_message_required"},
        )

    try:
        from vllm import SamplingParams

        summary_params = SamplingParams(
            temperature=0.3,
            top_p=0.9,
            max_tokens=1024,
            repetition_penalty=1.1,
        )
        text = await generate_text_completion_from_turns(turns, summary_params)
        text = strip_thinking(text).strip()
    except Exception as e:
        slog("inference", f"Summary inference error: {e}")
        import traceback

        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error": "inference_failed", "detail": str(e)},
        )

    return {"choices": [{"message": {"content": text}}]}


@app.post("/v1/text/generate")
async def generate_text(request: TextGenerationRequestModel):
    """Generate plain text from chat-style input."""
    if request.model and request.model != MULTIMODAL_LLM_MODEL:
        return JSONResponse(
            status_code=400,
            content={
                "error": "invalid_model",
                "expected": MULTIMODAL_LLM_MODEL,
                "received": request.model,
            },
        )

    try:
        turns = build_turns_from_messages(
            request.messages,
            system_prompt=request.system_prompt,
            input_text=request.input,
        )
    except ValueError as exc:
        error_type, _, error_value = str(exc).partition(":")
        if error_type == "invalid_role":
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_role", "role": error_value},
            )
        if error_type == "empty_content":
            return JSONResponse(
                status_code=400,
                content={"error": "empty_content", "role": error_value},
            )
        return JSONResponse(
            status_code=400,
            content={"error": "invalid_request", "detail": str(exc)},
        )

    if not turns:
        return JSONResponse(
            status_code=400,
            content={"error": "messages_required"},
        )

    if not any(turn["role"] == "user" for turn in turns):
        return JSONResponse(
            status_code=400,
            content={"error": "user_message_required"},
        )

    try:
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
            repetition_penalty=request.repetition_penalty,
        )
        text, finish_reason, prompt_tokens, completion_tokens = await generate_text_completion_details_from_turns(
            turns,
            sampling_params,
        )
        text = strip_thinking(text).strip()
    except Exception as e:
        print(f"Text inference error: {e}")
        import traceback

        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error": "inference_failed", "detail": str(e)},
        )

    return {
        "id": f"txtcmpl-{uuid.uuid4().hex[:12]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": request.model or MULTIMODAL_LLM_MODEL,
        "text": text,
        "finish_reason": finish_reason,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


@app.post("/v1/chat/completions")
async def create_chat_completion(request: TextGenerationRequestModel):
    """OpenAI-style chat completions endpoint backed by the text-only inference path."""
    response = await generate_text(request)
    if isinstance(response, JSONResponse):
        return response

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": response["model"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response["text"]},
                "finish_reason": response["finish_reason"],
            }
        ],
        "usage": response["usage"],
    }


@app.websocket("/v1/realtime")
async def realtime_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time audio inference with tool calling support.
    
    Protocol:
    1. Client connects
    2. Client sends JSON messages:
       - {"type": "config", "sample_rate": 16000, "system_prompt": "...", "tools": [...]}
       - {"type": "audio", "data": "<base64 audio>", "format": "wav|pcm"}
       - {"type": "tool_result", "tool_call_id": "...", "result": "..."}
       - {"type": "process"} - signals end of audio stream
    3. Server streams back:
       - {"type": "transcript", "text": "...", "is_final": true}
       - {"type": "response", "text": "...", "is_final": false}
       - {"type": "tool_call", "id": "...", "function": {"name": "...", "arguments": {...}}}
       - {"type": "error", "message": "..."}
    """
    await websocket.accept()
    
    audio_buffer = []
    sample_rate = 16000
    channels = 1
    transcription_language = None
    tools = []
    pending_tool_calls = {}
    conversation_history = []
    append_history(conversation_history, {
        "role": "assistant",
        "content": DEFAULT_ASSISTANT_GREETING,
    })
    session_id = str(uuid.uuid4())
    context_summary = {}  # Persistent facts extracted from tool results

    # Cache the most recent user audio clip (base64 wav) for the current tool-call chain.
    # Re-fed to the Ultravox multimodal model on every `tool_result` follow-up inference so
    # the model keeps the user's ORIGINAL spoken intent in view (e.g. "check balance AND
    # buy data") instead of only seeing the single just-returned tool result. This is what
    # enables sequential/multi-intent tool calling and follow-up questions after a tool call.
    # Reset when a stage reset clears history; overwritten on each new user `process`.
    current_turn_audio_b64: Optional[str] = None

    # Per-user-turn counter of tool calls already emitted. Used to gate audio
    # re-feeding on follow-up inferences: once we exceed MAX_AUDIO_REFEED_FOLLOWUPS
    # re-feeds, follow-ups switch to text-only so the model stops re-hearing the
    # original intent and looping on the first tool call. Reset at every new
    # `msg_type == "process"` and on stage resets.
    tool_calls_this_turn: int = 0

    default_prompt = """You are a helpful voice assistant.
Respond naturally to what the user says.
If you cannot understand the audio, ask the user to repeat themselves."""
    
    system_prompt = BASE_SYSTEM_INSTRUCTIONS + default_prompt
    
    current_stage = {
        "id": 0,
        "system_prompt": system_prompt,
        "tools": [],
        "voice": None,
        "language": None,
    }
    
    def apply_new_stage(stage_config):
        """Apply a new stage configuration."""
        nonlocal system_prompt, tools, transcription_language, current_stage, current_turn_audio_b64, tool_calls_this_turn
        
        current_stage["id"] += 1
        slog("stage", f"Transitioning to stage {current_stage['id']}")
        
        if "systemPrompt" in stage_config:
            agent_prompt = stage_config["systemPrompt"]
            system_prompt = BASE_SYSTEM_INSTRUCTIONS + agent_prompt + build_tool_prompt(tools)
            current_stage["system_prompt"] = system_prompt
            current_stage["agent_prompt"] = agent_prompt
            slog("stage", f"Stage {current_stage['id']}: Updated system prompt")
        
        if "selectedTools" in stage_config or "tools" in stage_config:
            new_tools = stage_config.get("selectedTools", stage_config.get("tools", []))
            tools = new_tools
            agent_prompt = current_stage.get("agent_prompt", default_prompt)
            system_prompt = BASE_SYSTEM_INSTRUCTIONS + agent_prompt + build_tool_prompt(tools)
            current_stage["tools"] = tools
            slog("stage", f"Stage {current_stage['id']}: Updated tools ({len(tools)} tools)")
        
        if "languageHint" in stage_config:
            transcription_language = stage_config["languageHint"]
            current_stage["language"] = transcription_language
            slog("stage", f"Stage {current_stage['id']}: Updated language to {transcription_language}")
        
        if "voice" in stage_config:
            current_stage["voice"] = stage_config["voice"]
            slog("stage", f"Stage {current_stage['id']}: Voice changed to {stage_config['voice']}")
        
        if "initialMessages" in stage_config:
            conversation_history.clear()
            # Stage reset invalidates the pending user audio - the prior utterance no longer
            # applies to the new stage context. Also reset the per-turn tool-call
            # counter so audio re-feed gating starts fresh for the next user turn.
            current_turn_audio_b64 = None
            tool_calls_this_turn = 0
            for msg in stage_config["initialMessages"]:
                append_history(conversation_history, {
                    "role": msg.get("role", "user").lower().replace("message_role_", ""),
                    "content": msg.get("text", ""),
                    "timestamp": msg.get("timestamp"),
                })
            slog("stage", f"Stage {current_stage['id']}: Reset history with {len(stage_config['initialMessages'])} messages")
        
        return current_stage
    
    try:
        while True:
            raw_message = await websocket.receive_text()
            message = json.loads(raw_message)
            msg_type = message.get("type")
            
            if msg_type == "config":
                sample_rate = message.get("sample_rate", 16000)
                channels = message.get("channels", 1)
                agent_prompt = message.get("system_prompt", default_prompt)
                transcription_language = message.get("language")
                tools = message.get("tools", [])
                
                current_stage["agent_prompt"] = agent_prompt
                system_prompt = BASE_SYSTEM_INSTRUCTIONS + agent_prompt + build_tool_prompt(tools)
                
                slog("config", f"Received: {len(tools)} tools, language={transcription_language}")
                if tools:
                    slog("config", f"Tools registered: {[t.get('name') for t in tools]}")
                
                session_id = message.get("session_id") or message.get("call_id") or session_id
                incoming_history_raw = message.get("conversation_history")
                if incoming_history_raw is None and message.get("history") is not None:
                    incoming_history_raw = message.get("history")

                normalized_incoming_history: List[Dict[str, str]] = []
                if isinstance(incoming_history_raw, list):
                    for item in incoming_history_raw:
                        if not isinstance(item, dict):
                            continue
                        role = str(item.get("role", "")).strip().lower()
                        if role not in ("user", "assistant"):
                            continue
                        normalized_incoming_history.append({
                            "role": role,
                            "content": str(item.get("content", "")),
                            "timestamp": normalize_iso_utc(item.get("timestamp")),
                        })
                normalized_incoming_history.sort(key=lambda entry: entry["timestamp"])
                if normalized_incoming_history:
                    conversation_history.clear()
                    for entry in normalized_incoming_history:
                        append_history(conversation_history, entry)

                archived_payload = None
                async with conversation_archive_lock:
                    archived_payload = conversation_archive.get(session_id)

                config_ack_payload = {
                    "type": "config_ack",
                    "tools_registered": len(tools),
                    "session_id": session_id,
                }
                if normalized_incoming_history:
                    config_ack_payload["saved_at"] = now_iso_utc()
                    config_ack_payload["history_version"] = int(time.time() * 1000)
                    config_ack_payload["conversation_history"] = normalized_incoming_history
                    # Backward-compatible alias.
                    config_ack_payload["history"] = normalized_incoming_history
                elif archived_payload:
                    config_ack_payload["saved_at"] = archived_payload.get("saved_at")
                    config_ack_payload["history_version"] = archived_payload.get("history_version")
                    if archived_payload.get("conversation_history"):
                        config_ack_payload["conversation_history"] = archived_payload["conversation_history"]
                        # Backward-compatible alias.
                        config_ack_payload["history"] = archived_payload["conversation_history"]

                await websocket.send_json(config_ack_payload)
            
            elif msg_type == "tool_result":
                tool_call_id = message.get("tool_call_id")
                result = message.get("result", "")
                tool_error = message.get("error") or message.get("detail") or message.get("message")
                # Also support nested failure payloads, e.g.:
                # {"type":"tool_result","result":{"error":"HTTP 404 ..."}}
                if not tool_error and isinstance(result, dict):
                    tool_error = (
                        result.get("error")
                        or result.get("detail")
                        or result.get("message")
                    )
                ok = message.get("ok")
                if ok is None:
                    ok = not bool(tool_error)
                if result is None:
                    result = ""
                result_text = json.dumps(result, ensure_ascii=False) if isinstance(result, dict) else str(result)
                response_type = message.get("response_type", "")
                stage_config = message.get("stage_config")

                if not tool_call_id:
                    await safe_send_json(websocket, {
                        "type": "error",
                        "message": "tool_result missing tool_call_id"
                    })
                    continue
                if tool_call_id not in pending_tool_calls:
                    await safe_send_json(websocket, {
                        "type": "error",
                        "message": f"Unexpected tool_result: unknown tool_call_id {tool_call_id}"
                    })
                    continue

                tool_name = pending_tool_calls.get(tool_call_id)
                if ok:
                    await safe_send_json(websocket, {
                        "type": "tool_ok",
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_name,
                    })
                else:
                    await safe_send_json(websocket, {
                        "type": "tool_error",
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_name,
                        "message": str(tool_error or result_text or "unknown_error"),
                    })
                
                if response_type == "new-stage" and stage_config:
                    slog("stage", "Stage change triggered by tool result")
                    new_stage = apply_new_stage(stage_config)
                    
                    await websocket.send_json({
                        "type": "stage_changed",
                        "stage_id": new_stage["id"],
                        "voice": new_stage.get("voice"),
                        "tools_count": len(tools),
                    })
                    
                    if ok:
                        tool_result_text = stage_config.get("toolResultText", result_text or "OK")
                    else:
                        tool_result_text = stage_config.get(
                            "toolResultText",
                            f"Tool error: {tool_error or result_text or 'unknown_error'}"
                        )
                    
                    if tool_call_id in pending_tool_calls:
                        tool_name = pending_tool_calls[tool_call_id]
                        append_history(conversation_history, {
                            "role": "tool",
                            "name": tool_name,
                            "content": tool_result_text
                        })
                        del pending_tool_calls[tool_call_id]
                        
                        # Extract important context from tool result
                        extract_context_from_tool_result(tool_name, tool_result_text, context_summary)
                    
                    await websocket.send_json({"type": "processing", "status": "new_stage"})
                    
                    # Generate response after stage change.
                    # Re-feed the user's original audio via Ultravox only while we
                    # are still within MAX_AUDIO_REFEED_FOLLOWUPS for this user turn.
                    # Re-feeding enables sequential tool chaining ("balance AND offers"),
                    # but continuing to re-feed after all intents are satisfied biases
                    # the model to re-call the FIRST tool because it keeps hearing the
                    # same original intent. After the cap we switch to text-only so
                    # the model responds from conversation history.
                    full_response = ""
                    sent_text = ""
                    tool_call_found = None

                    use_audio = (
                        bool(current_turn_audio_b64)
                        and tool_calls_this_turn <= MAX_AUDIO_REFEED_FOLLOWUPS
                    )
                    followup_generator = (
                        stream_inference_with_audio_and_history(
                            current_turn_audio_b64,
                            system_prompt,
                            conversation_history,
                            context_summary,
                        )
                        if use_audio
                        else stream_inference_with_history(
                            system_prompt, conversation_history, context_summary
                        )
                    )

                    validation_error = None
                    validation_error = None
                    async for chunk in followup_generator:
                        clean_chunk = strip_thinking(chunk)
                        if not clean_chunk:
                            continue
                        
                        full_response += clean_chunk
                        
                        # Check for tool call on accumulated text
                        if '<tool' in full_response or '"name"' in full_response or '"tool"' in full_response or '"tool_call"' in full_response:
                            tool_call = parse_tool_call(full_response)
                            if tool_call:
                                is_valid, error, coerced_tool_call = validate_tool_call(tool_call, tools)
                                if is_valid:
                                    tool_call_found = coerced_tool_call
                                    slog("tool", f"Found valid tool call after stage change: {coerced_tool_call}")
                                    break
                                validation_error = error
                                slog("tool", f"Invalid tool call after stage change: {error}")
                                break
                        
                        # Stream text to client, holding back potential tool payload
                        tool_start = find_tool_payload_start(full_response)
                        safe_to_send = full_response[:tool_start] if tool_start >= 0 else full_response
                        
                        if len(safe_to_send) > len(sent_text):
                            delta = safe_to_send[len(sent_text):]
                            sent_text = safe_to_send
                            if delta:
                                if not await safe_send_json(websocket, {
                                    "type": "response",
                                    "text": delta,
                                    "is_final": False
                                }):
                                    break
                    
                    if validation_error:
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": VALIDATION_FAILURE_FALLBACK_TEXT
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": VALIDATION_FAILURE_FALLBACK_TEXT,
                            "is_final": True
                        })
                    elif tool_call_found:
                        call_id = str(uuid.uuid4())
                        pending_tool_calls[call_id] = tool_call_found.get("name")
                        # Count this tool call for the per-turn audio re-feed gate.
                        tool_calls_this_turn += 1
                        append_history(conversation_history, {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": call_id,
                                "function": {
                                    "name": tool_call_found.get("name"),
                                    "arguments": tool_call_found.get("arguments", {})
                                }
                            }]
                        })
                        await safe_send_json(websocket, {
                            "type": "tool_call",
                            "id": call_id,
                            "function": {
                                "name": tool_call_found.get("name"),
                                "arguments": tool_call_found.get("arguments", {})
                            }
                        })
                    elif sent_text:
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": sent_text
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": "",
                            "is_final": True
                        })
                    else:
                        fallback_text = (
                            "Sorry, Can not process your request right now. Please try again later."
                            if not ok
                            else "Done."
                        )
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": fallback_text
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": fallback_text,
                            "is_final": True
                        })
                else:
                    # Normal tool result (no stage change)
                    if tool_call_id in pending_tool_calls:
                        tool_name = pending_tool_calls[tool_call_id]
                        append_history(conversation_history, {
                            "role": "tool",
                            "name": tool_name,
                            "content": result_text if ok else f"Tool error: {tool_error or result_text or 'unknown_error'}"
                        })
                        del pending_tool_calls[tool_call_id]
                        
                        # Extract important context from tool result
                        extract_context_from_tool_result(
                            tool_name,
                            result_text if ok else f"Tool error: {tool_error or result_text or 'unknown_error'}",
                            context_summary,
                        )
                    
                    # Generate response after tool result.
                    # Re-feed the user's original audio via Ultravox only while we
                    # are still within MAX_AUDIO_REFEED_FOLLOWUPS for this user turn.
                    # Re-feeding enables sequential tool chaining and follow-up
                    # questions, but continuing to re-feed after all intents are
                    # satisfied causes duplicate-tool-call loops. After the cap we
                    # switch to text-only so the model responds from history.
                    full_response = ""
                    sent_text = ""
                    tool_call_found = None

                    use_audio = (
                        bool(current_turn_audio_b64)
                        and tool_calls_this_turn <= MAX_AUDIO_REFEED_FOLLOWUPS
                    )
                    followup_generator = (
                        stream_inference_with_audio_and_history(
                            current_turn_audio_b64,
                            system_prompt,
                            conversation_history,
                            context_summary,
                        )
                        if use_audio
                        else stream_inference_with_history(
                            system_prompt, conversation_history, context_summary
                        )
                    )

                    async for chunk in followup_generator:
                        clean_chunk = strip_thinking(chunk)
                        if not clean_chunk:
                            continue
                        
                        full_response += clean_chunk
                        
                        # Check for tool call on accumulated text
                        if '<tool' in full_response or '"name"' in full_response or '"tool"' in full_response or '"tool_call"' in full_response:
                            tool_call = parse_tool_call(full_response)
                            if tool_call:
                                is_valid, error, coerced_tool_call = validate_tool_call(tool_call, tools)
                                if is_valid:
                                    tool_call_found = coerced_tool_call
                                    slog("tool", f"Found valid tool call after tool result: {coerced_tool_call}")
                                    break
                                validation_error = error
                                slog("tool", f"Invalid tool call after tool result: {error}")
                                break
                        
                        # Stream text to client, holding back potential tool payload
                        tool_start = find_tool_payload_start(full_response)
                        safe_to_send = full_response[:tool_start] if tool_start >= 0 else full_response
                        
                        if len(safe_to_send) > len(sent_text):
                            delta = safe_to_send[len(sent_text):]
                            sent_text = safe_to_send
                            if delta:
                                if not await safe_send_json(websocket, {
                                    "type": "response",
                                    "text": delta,
                                    "is_final": False
                                }):
                                    break
                    
                    if validation_error:
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": VALIDATION_FAILURE_FALLBACK_TEXT
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": VALIDATION_FAILURE_FALLBACK_TEXT,
                            "is_final": True
                        })
                    elif tool_call_found:
                        call_id = str(uuid.uuid4())
                        pending_tool_calls[call_id] = tool_call_found.get("name")
                        # Count this tool call for the per-turn audio re-feed gate.
                        tool_calls_this_turn += 1
                        append_history(conversation_history, {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": call_id,
                                "function": {
                                    "name": tool_call_found.get("name"),
                                    "arguments": tool_call_found.get("arguments", {})
                                }
                            }]
                        })
                        await safe_send_json(websocket, {
                            "type": "tool_call",
                            "id": call_id,
                            "function": {
                                "name": tool_call_found.get("name"),
                                "arguments": tool_call_found.get("arguments", {})
                            }
                        })
                    elif sent_text:
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": sent_text
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": "",
                            "is_final": True
                        })
                    else:
                        fallback_text = (
                            "Sorry, that action failed. Please try again."
                            if not ok
                            else "Done."
                        )
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": fallback_text
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": fallback_text,
                            "is_final": True
                        })
            
            elif msg_type == "audio":
                audio_data = message.get("data", "")
                audio_format = message.get("format", "wav")
                
                if audio_format == "pcm":
                    audio_bytes = base64.b64decode(audio_data)
                    audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    audio_buffer.append(audio_array)
                else:
                    audio_buffer.append(audio_data)
            
            elif msg_type == "process":
                if not audio_buffer:
                    await websocket.send_json({
                        "type": "error",
                        "message": "No audio received"
                    })
                    continue
                
                await websocket.send_json({"type": "processing", "status": "started"})
                
                # Combine audio buffer
                if isinstance(audio_buffer[0], str):
                    audio_b64 = audio_buffer[0]
                else:
                    combined = np.concatenate(audio_buffer)
                    wav_buffer = io.BytesIO()
                    sf.write(wav_buffer, combined, sample_rate, format='WAV')
                    wav_buffer.seek(0)
                    audio_b64 = base64.b64encode(wav_buffer.read()).decode()

                # Cache this user audio so subsequent `tool_result` follow-up inferences
                # can re-feed it to Ultravox and keep the user's full original intent in
                # view across sequential tool calls.
                current_turn_audio_b64 = audio_b64

                # New user turn: reset the per-turn tool-call counter so audio
                # re-feed gating (MAX_AUDIO_REFEED_FOLLOWUPS) restarts cleanly.
                tool_calls_this_turn = 0

                # Add user message placeholder immediately (will be updated with transcript later)
                append_history(conversation_history, {
                    "role": "user",
                    "content": "[audio input]",  # Placeholder until transcription completes
                    "audio_b64": audio_b64
                })
                
                # Fire-and-forget transcription (runs in parallel with LLM)
                # Transcription is for logging/DB only - Ultravox processes audio directly
                asyncio.create_task(transcribe_and_notify(
                    audio_b64, transcription_language, websocket, conversation_history
                ))
                
                # Generate response
                try:
                    full_response = ""  # Accumulate full response for tool detection
                    sent_text = ""  # Track what we've already sent to client
                    tool_call_found = None
                    validation_error = None
                    
                    # Choose generator based on history
                    generator = (
                        stream_inference_with_audio_and_history(audio_b64, system_prompt, conversation_history, context_summary)
                        if len(conversation_history) > 1
                        else stream_inference_with_audio(audio_b64, system_prompt)
                    )
                    
                    async for chunk in generator:
                        # Strip thinking blocks
                        clean_chunk = strip_thinking(chunk)
                        if not clean_chunk:
                            continue
                        
                        full_response += clean_chunk
                        
                        # Check for tool call on ACCUMULATED text (not just chunk)
                        # Only check if we see potential tool markers
                        if '<tool' in full_response or '"name"' in full_response or '"tool"' in full_response or '"tool_call"' in full_response:
                            tool_call = parse_tool_call(full_response)
                            if tool_call:
                                is_valid, error, coerced_tool_call = validate_tool_call(tool_call, tools)
                                if is_valid:
                                    tool_call_found = coerced_tool_call
                                    slog("tool", f"Found valid tool call in accumulated response: {coerced_tool_call}")
                                    break
                                else:
                                    slog("tool", f"Invalid tool call: {error}")
                                    validation_error = error
                                    break
                        
                        # Stream text to client, but hold back potential tool call text
                        tool_start = find_tool_payload_start(full_response)
                        safe_to_send = full_response[:tool_start] if tool_start >= 0 else full_response
                        
                        # Send only new text (delta)
                        if len(safe_to_send) > len(sent_text):
                            delta = safe_to_send[len(sent_text):]
                            sent_text = safe_to_send
                            if delta:
                                if not await safe_send_json(websocket, {
                                    "type": "response",
                                    "text": delta,
                                    "is_final": False
                                }):
                                    break
                    
                    # Handle completion
                    if validation_error:
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": VALIDATION_FAILURE_FALLBACK_TEXT
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": VALIDATION_FAILURE_FALLBACK_TEXT,
                            "is_final": True
                        })
                    elif tool_call_found:
                        call_id = str(uuid.uuid4())
                        pending_tool_calls[call_id] = tool_call_found.get("name")
                        # Count this tool call for the per-turn audio re-feed gate.
                        tool_calls_this_turn += 1
                        append_history(conversation_history, {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": call_id,
                                "function": {
                                    "name": tool_call_found.get("name"),
                                    "arguments": tool_call_found.get("arguments", {})
                                }
                            }]
                        })
                        await safe_send_json(websocket, {
                            "type": "tool_call",
                            "id": call_id,
                            "function": {
                                "name": tool_call_found.get("name"),
                                "arguments": tool_call_found.get("arguments", {})
                            }
                        })
                    elif sent_text:
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": sent_text
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": "",
                            "is_final": True
                        })
                    
                except Exception as e:
                    slog("inference", f"Inference error: {e}")
                    import traceback
                    traceback.print_exc()
                    # Only send error if WebSocket is still connected
                    if websocket.client_state == WebSocketState.CONNECTED:
                        try:
                            await websocket.send_json({
                                "type": "error",
                                "message": str(e)
                            })
                        except Exception:
                            pass  # WebSocket already closed
                
                audio_buffer.clear()
            
            elif msg_type == "stage_change":
                stage_config = message.get("stage_config", {})
                new_stage = apply_new_stage(stage_config)
                
                await websocket.send_json({
                    "type": "stage_changed",
                    "stage_id": new_stage["id"],
                    "voice": new_stage.get("voice"),
                    "tools_count": len(tools),
                })

            elif msg_type in ("get_history", "close"):
                archived_payload = await persist_final_history(session_id, conversation_history)
                final_history_payload = {
                    "type": "final_history",
                    "session_id": session_id,
                    "saved_at": archived_payload.get("saved_at"),
                    "history_version": archived_payload.get("history_version"),
                }
                if archived_payload.get("conversation_history"):
                    final_history_payload["conversation_history"] = archived_payload["conversation_history"]
                    # Backward-compatible alias.
                    final_history_payload["history"] = archived_payload["conversation_history"]

                await safe_send_json(websocket, final_history_payload)
                if msg_type == "close":
                    await safe_send_json(websocket, {"type": "closing", "session_id": session_id})
                    await websocket.close()
                    break
    
    except WebSocketDisconnect:
        slog("ws", "WebSocket disconnected")
        await persist_final_history(session_id, conversation_history)
    except Exception as e:
        slog("ws", f"WebSocket error: {e}")
        import traceback
        traceback.print_exc()
        await persist_final_history(session_id, conversation_history)
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except:
            pass


async def run_non_streaming_turn(
    generator: AsyncGenerator[str, None],
    tools: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Aggregate model output from a streaming generator into one non-streaming turn.

    This keeps the same tool-call behavior as the streaming endpoint:
    - detect and validate tool calls from accumulated text
    - suppress tool payload text from user-visible response
    - return a single final assistant text when no valid tool call is emitted
    """
    full_response = ""
    tool_call_found = None
    validation_failed = False

    async for chunk in generator:
        clean_chunk = strip_thinking(chunk)
        if not clean_chunk:
            continue

        full_response += clean_chunk

        if '<tool' in full_response or '"name"' in full_response or '"tool"' in full_response or '"tool_call"' in full_response:
            tool_call = parse_tool_call(full_response)
            if tool_call:
                is_valid, error, coerced_tool_call = validate_tool_call(tool_call, tools)
                if is_valid:
                    tool_call_found = coerced_tool_call
                    slog("tool", f"Found valid tool call in non-streaming response: {coerced_tool_call}")
                    break
                slog("tool", f"Invalid tool call in non-streaming response: {error}")
                validation_failed = True
                break

    tool_start = find_tool_payload_start(full_response)
    safe_text = full_response[:tool_start] if tool_start >= 0 else full_response
    if validation_failed:
        safe_text = VALIDATION_FAILURE_FALLBACK_TEXT

    return {
        "tool_call": tool_call_found,
        "text": safe_text,
        "raw_text": full_response,
    }


@app.websocket("/v1/realtime_non_streaming")
async def realtime_non_streaming_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time audio inference with tool calling support.

    This endpoint mirrors `/v1/realtime` behavior and protocol, but assistant
    responses are returned as a single non-streaming final message.
    """
    await websocket.accept()

    audio_buffer = []
    sample_rate = 16000
    channels = 1
    transcription_language = None
    tools = []
    pending_tool_calls = {}
    conversation_history = []
    append_history(conversation_history, {
        "role": "assistant",
        "content": DEFAULT_ASSISTANT_GREETING,
    })
    session_id = str(uuid.uuid4())
    context_summary = {}  # Persistent facts extracted from tool results

    # Cache the most recent user audio clip (base64 wav) for the current tool-call chain.
    # Re-fed to the Ultravox multimodal model on every `tool_result` follow-up inference so
    # the model keeps the user's ORIGINAL spoken intent in view (e.g. "check balance AND
    # buy data") instead of only seeing the just-returned tool result. This is what
    # enables sequential/multi-intent tool calling and follow-up questions after a tool call.
    current_turn_audio_b64: Optional[str] = None

    # Per-user-turn tool-call guards. These PREVENT sequential tool-call loops
    # where the model re-emits the same tool call (often as a mis-guided
    # "recovery" after a DIFFERENT tool returned an error) and also cap the
    # total number of sequential tool calls in one user turn. Both are reset
    # at the start of every new user turn (msg_type == "process").
    tool_call_signatures_this_turn: set = set()
    tool_calls_this_turn: int = 0

    default_prompt = """You are a helpful voice assistant.
Respond naturally to what the user says.
If you cannot understand the audio, ask the user to repeat themselves."""

    system_prompt = BASE_SYSTEM_INSTRUCTIONS + default_prompt

    current_stage = {
        "id": 0,
        "system_prompt": system_prompt,
        "tools": [],
        "voice": None,
        "language": None,
    }

    def apply_new_stage(stage_config):
        """Apply a new stage configuration."""
        nonlocal system_prompt, tools, transcription_language, current_stage, current_turn_audio_b64

        current_stage["id"] += 1
        slog("stage", f"Transitioning to stage {current_stage['id']}")

        if "systemPrompt" in stage_config:
            agent_prompt = stage_config["systemPrompt"]
            system_prompt = BASE_SYSTEM_INSTRUCTIONS + agent_prompt + build_tool_prompt(tools)
            current_stage["system_prompt"] = system_prompt
            current_stage["agent_prompt"] = agent_prompt
            slog("stage", f"Stage {current_stage['id']}: Updated system prompt")

        if "selectedTools" in stage_config or "tools" in stage_config:
            new_tools = stage_config.get("selectedTools", stage_config.get("tools", []))
            tools = new_tools
            agent_prompt = current_stage.get("agent_prompt", default_prompt)
            system_prompt = BASE_SYSTEM_INSTRUCTIONS + agent_prompt + build_tool_prompt(tools)
            current_stage["tools"] = tools
            slog("stage", f"Stage {current_stage['id']}: Updated tools ({len(tools)} tools)")

        if "languageHint" in stage_config:
            transcription_language = stage_config["languageHint"]
            current_stage["language"] = transcription_language
            slog("stage", f"Stage {current_stage['id']}: Updated language to {transcription_language}")

        if "voice" in stage_config:
            current_stage["voice"] = stage_config["voice"]
            slog("stage", f"Stage {current_stage['id']}: Voice changed to {stage_config['voice']}")

        if "initialMessages" in stage_config:
            conversation_history.clear()
            # Stage reset invalidates the pending user audio - the prior utterance no longer
            # applies to the new stage context.
            current_turn_audio_b64 = None
            for msg in stage_config["initialMessages"]:
                append_history(conversation_history, {
                    "role": msg.get("role", "user").lower().replace("message_role_", ""),
                    "content": msg.get("text", ""),
                    "timestamp": msg.get("timestamp"),
                })
            slog("stage", f"Stage {current_stage['id']}: Reset history with {len(stage_config['initialMessages'])} messages")

        return current_stage

    try:
        while True:
            raw_message = await websocket.receive_text()
            message = json.loads(raw_message)
            msg_type = message.get("type")

            if msg_type == "config":
                sample_rate = message.get("sample_rate", 16000)
                channels = message.get("channels", 1)
                agent_prompt = message.get("system_prompt", default_prompt)
                transcription_language = message.get("language")
                tools = message.get("tools", [])

                current_stage["agent_prompt"] = agent_prompt
                system_prompt = BASE_SYSTEM_INSTRUCTIONS + agent_prompt + build_tool_prompt(tools)

                slog("config", f"(non-streaming) Received: {len(tools)} tools, language={transcription_language}")
                if tools:
                    slog("config", f"Tools registered: {[t.get('name') for t in tools]}")

                session_id = message.get("session_id") or message.get("call_id") or session_id
                incoming_history_raw = message.get("conversation_history")
                if incoming_history_raw is None and message.get("history") is not None:
                    incoming_history_raw = message.get("history")

                normalized_incoming_history: List[Dict[str, str]] = []
                if isinstance(incoming_history_raw, list):
                    for item in incoming_history_raw:
                        if not isinstance(item, dict):
                            continue
                        role = str(item.get("role", "")).strip().lower()
                        if role not in ("user", "assistant"):
                            continue
                        normalized_incoming_history.append({
                            "role": role,
                            "content": str(item.get("content", "")),
                            "timestamp": normalize_iso_utc(item.get("timestamp")),
                        })
                normalized_incoming_history.sort(key=lambda entry: entry["timestamp"])
                if normalized_incoming_history:
                    conversation_history.clear()
                    for entry in normalized_incoming_history:
                        append_history(conversation_history, entry)

                archived_payload = None
                async with conversation_archive_lock:
                    archived_payload = conversation_archive.get(session_id)

                config_ack_payload = {
                    "type": "config_ack",
                    "tools_registered": len(tools),
                    "session_id": session_id,
                }
                if normalized_incoming_history:
                    config_ack_payload["saved_at"] = now_iso_utc()
                    config_ack_payload["history_version"] = int(time.time() * 1000)
                    config_ack_payload["conversation_history"] = normalized_incoming_history
                    # Backward-compatible alias.
                    config_ack_payload["history"] = normalized_incoming_history
                elif archived_payload:
                    config_ack_payload["saved_at"] = archived_payload.get("saved_at")
                    config_ack_payload["history_version"] = archived_payload.get("history_version")
                    if archived_payload.get("conversation_history"):
                        config_ack_payload["conversation_history"] = archived_payload["conversation_history"]
                        # Backward-compatible alias.
                        config_ack_payload["history"] = archived_payload["conversation_history"]

                await websocket.send_json(config_ack_payload)

            elif msg_type == "tool_result":
                tool_call_id = message.get("tool_call_id")
                result = message.get("result", "")
                tool_error = message.get("error") or message.get("detail") or message.get("message")
                if not tool_error and isinstance(result, dict):
                    tool_error = (
                        result.get("error")
                        or result.get("detail")
                        or result.get("message")
                    )
                ok = message.get("ok")
                if ok is None:
                    ok = not bool(tool_error)
                if result is None:
                    result = ""
                result_text = json.dumps(result, ensure_ascii=False) if isinstance(result, dict) else str(result)
                response_type = message.get("response_type", "")
                stage_config = message.get("stage_config")

                if not tool_call_id:
                    await safe_send_json(websocket, {
                        "type": "error",
                        "message": "tool_result missing tool_call_id"
                    })
                    continue
                if tool_call_id not in pending_tool_calls:
                    await safe_send_json(websocket, {
                        "type": "error",
                        "message": f"Unexpected tool_result: unknown tool_call_id {tool_call_id}"
                    })
                    continue

                tool_name = pending_tool_calls.get(tool_call_id)
                if ok:
                    await safe_send_json(websocket, {
                        "type": "tool_ok",
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_name,
                    })
                else:
                    await safe_send_json(websocket, {
                        "type": "tool_error",
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_name,
                        "message": str(tool_error or result_text or "unknown_error"),
                    })

                if response_type == "new-stage" and stage_config:
                    slog("stage", "Stage change triggered by tool result (non-streaming)")
                    new_stage = apply_new_stage(stage_config)

                    await websocket.send_json({
                        "type": "stage_changed",
                        "stage_id": new_stage["id"],
                        "voice": new_stage.get("voice"),
                        "tools_count": len(tools),
                    })

                    if ok:
                        tool_result_text = stage_config.get("toolResultText", result_text or "OK")
                    else:
                        tool_result_text = stage_config.get(
                            "toolResultText",
                            f"Tool error: {tool_error or result_text or 'unknown_error'}"
                        )

                    if tool_call_id in pending_tool_calls:
                        tool_name = pending_tool_calls[tool_call_id]
                        append_history(conversation_history, {
                            "role": "tool",
                            "name": tool_name,
                            "content": tool_result_text
                        })
                        del pending_tool_calls[tool_call_id]

                        extract_context_from_tool_result(tool_name, tool_result_text, context_summary)

                    await websocket.send_json({"type": "processing", "status": "new_stage"})

                    # Re-feed the user's original audio on this follow-up inference if we
                    # still have it cached AND we haven't already re-fed it more times
                    # than MAX_AUDIO_REFEED_FOLLOWUPS. Re-feeding enables sequential tool
                    # chaining ("check balance AND give offers"), but doing it forever
                    # re-biases the model to re-call the FIRST tool because it keeps
                    # hearing the same original intent. After the cap, we switch to
                    # text-only so the model must respond from conversation history.
                    use_audio = (
                        bool(current_turn_audio_b64)
                        and tool_calls_this_turn <= MAX_AUDIO_REFEED_FOLLOWUPS
                    )
                    followup_generator = (
                        stream_inference_with_audio_and_history(
                            current_turn_audio_b64,
                            system_prompt,
                            conversation_history,
                            context_summary,
                        )
                        if use_audio
                        else stream_inference_with_history(
                            system_prompt, conversation_history, context_summary
                        )
                    )
                    inference_result = await run_non_streaming_turn(
                        followup_generator,
                        tools,
                    )

                    if inference_result["tool_call"]:
                        # Per-turn guards: detect duplicate tool calls (loop) and
                        # enforce a hard cap on sequential tool calls per user turn.
                        # If blocked, DO NOT forward the tool call back to the client;
                        # instead finalize the turn with a conversational reply.
                        next_signature = make_tool_call_signature(
                            inference_result["tool_call"]
                        )
                        block_reason: Optional[str] = None
                        if next_signature in tool_call_signatures_this_turn:
                            block_reason = (
                                f"duplicate tool call within this turn "
                                f"({inference_result['tool_call'].get('name')})"
                            )
                        elif tool_calls_this_turn >= MAX_TOOL_CALLS_PER_TURN:
                            block_reason = (
                                f"tool-call cap reached "
                                f"({MAX_TOOL_CALLS_PER_TURN}) for this turn"
                            )

                        if block_reason:
                            slog(
                                "tool_guard",
                                f"Blocking tool call: {block_reason}; retrying text-only",
                            )
                            # Recovery path: the guard suppressed a duplicate /
                            # over-cap tool call, so the model produced no spoken
                            # text this step. Re-run ONE follow-up inference with
                            # tools disabled (empty tools list) to force a natural
                            # conversational reply built from the tool results
                            # already present in history. The retry is ALWAYS
                            # text-only because the audio re-feed is what most
                            # often caused the duplicate call in the first place.
                            retry_generator = stream_inference_with_history(
                                system_prompt, conversation_history, context_summary
                            )
                            retry_result = await run_non_streaming_turn(
                                retry_generator, []
                            )
                            # Deterministic fallback: if the retry still produced
                            # no usable text (model kept emitting tool JSON), replay
                            # every tool `.result` string from the CURRENT user turn
                            # in chronological order. This guarantees the user hears
                            # all tool outputs (e.g. balance + CVM offers).
                            turn_tool_texts: List[str] = []
                            for msg in reversed(conversation_history):
                                if msg.get("role") == "user":
                                    break
                                if msg.get("role") == "tool":
                                    try:
                                        parsed = json.loads(msg.get("content", ""))
                                        result_text_only = (
                                            parsed.get("result", "")
                                            if isinstance(parsed, dict)
                                            else ""
                                        )
                                    except (json.JSONDecodeError, TypeError):
                                        result_text_only = msg.get("content", "")
                                    if result_text_only:
                                        turn_tool_texts.append(result_text_only)
                            turn_tool_texts.reverse()
                            spoken_from_tools = " ".join(turn_tool_texts).strip()
                            fallback_text = (
                                retry_result["text"]
                                or spoken_from_tools
                                or inference_result["text"]
                                or "How would you like to proceed?"
                            )
                            append_history(conversation_history, {
                                "role": "assistant",
                                "content": fallback_text
                            })
                            await safe_send_json(websocket, {
                                "type": "response",
                                "text": fallback_text,
                                "is_final": True
                            })
                        else:
                            # If the model emitted non-tool text alongside this
                            # tool call, surface it. Otherwise send no intermediate
                            # utterance and let backend handle filler strategy.
                            if inference_result["text"]:
                                await safe_send_json(websocket, {
                                    "type": "response",
                                    "text": inference_result["text"],
                                    "is_final": True
                                })

                            call_id = str(uuid.uuid4())
                            pending_tool_calls[call_id] = inference_result["tool_call"].get("name")
                            tool_call_signatures_this_turn.add(next_signature)
                            tool_calls_this_turn += 1
                            append_history(conversation_history, {
                                "role": "assistant",
                                "tool_calls": [{
                                    "id": call_id,
                                    "function": {
                                        "name": inference_result["tool_call"].get("name"),
                                        "arguments": inference_result["tool_call"].get("arguments", {})
                                    }
                                }]
                            })
                            await safe_send_json(websocket, {
                                "type": "tool_call",
                                "id": call_id,
                                "function": {
                                    "name": inference_result["tool_call"].get("name"),
                                    "arguments": inference_result["tool_call"].get("arguments", {})
                                }
                            })
                    elif inference_result["text"]:
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": inference_result["text"]
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": inference_result["text"],
                            "is_final": True
                        })
                    else:
                        fallback_text = (
                            "Sorry, Can not process your request right now. Please try again later."
                            if not ok
                            else "Done."
                        )
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": fallback_text
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": fallback_text,
                            "is_final": True
                        })
                else:
                    if tool_call_id in pending_tool_calls:
                        tool_name = pending_tool_calls[tool_call_id]
                        append_history(conversation_history, {
                            "role": "tool",
                            "name": tool_name,
                            "content": result_text if ok else f"Tool error: {tool_error or result_text or 'unknown_error'}"
                        })
                        del pending_tool_calls[tool_call_id]

                        extract_context_from_tool_result(
                            tool_name,
                            result_text if ok else f"Tool error: {tool_error or result_text or 'unknown_error'}",
                            context_summary,
                        )

                    # Re-feed the user's original audio on this follow-up inference if we
                    # still have it cached AND we haven't already re-fed it more times
                    # than MAX_AUDIO_REFEED_FOLLOWUPS. Re-feeding enables sequential tool
                    # chaining and follow-up questions, but continuing to re-feed after
                    # all intents are satisfied causes duplicate-tool-call loops (the
                    # model keeps hearing the first intent and re-emits that tool). After
                    # the cap we switch to text-only so the model responds from history.
                    use_audio = (
                        bool(current_turn_audio_b64)
                        and tool_calls_this_turn <= MAX_AUDIO_REFEED_FOLLOWUPS
                    )
                    followup_generator = (
                        stream_inference_with_audio_and_history(
                            current_turn_audio_b64,
                            system_prompt,
                            conversation_history,
                            context_summary,
                        )
                        if use_audio
                        else stream_inference_with_history(
                            system_prompt, conversation_history, context_summary
                        )
                    )
                    inference_result = await run_non_streaming_turn(
                        followup_generator,
                        tools,
                    )

                    if inference_result["tool_call"]:
                        # Per-turn guards: detect duplicate tool calls (loop) and
                        # enforce a hard cap on sequential tool calls per user turn.
                        # If blocked, DO NOT forward the tool call back to the client;
                        # instead finalize the turn with a conversational reply.
                        next_signature = make_tool_call_signature(
                            inference_result["tool_call"]
                        )
                        block_reason: Optional[str] = None
                        if next_signature in tool_call_signatures_this_turn:
                            block_reason = (
                                f"duplicate tool call within this turn "
                                f"({inference_result['tool_call'].get('name')})"
                            )
                        elif tool_calls_this_turn >= MAX_TOOL_CALLS_PER_TURN:
                            block_reason = (
                                f"tool-call cap reached "
                                f"({MAX_TOOL_CALLS_PER_TURN}) for this turn"
                            )

                        if block_reason:
                            slog(
                                "tool_guard",
                                f"Blocking tool call: {block_reason}; retrying text-only",
                            )
                            # Recovery path: the guard suppressed a duplicate /
                            # over-cap tool call, so the model produced no spoken
                            # text this step. Re-run ONE follow-up inference with
                            # tools disabled (empty tools list) to force a natural
                            # conversational reply built from the tool results
                            # already present in history. The retry is ALWAYS
                            # text-only because the audio re-feed is what most
                            # often caused the duplicate call in the first place.
                            retry_generator = stream_inference_with_history(
                                system_prompt, conversation_history, context_summary
                            )
                            retry_result = await run_non_streaming_turn(
                                retry_generator, []
                            )
                            # Deterministic fallback: if the retry still produced
                            # no usable text (model kept emitting tool JSON), replay
                            # every tool `.result` string from the CURRENT user turn
                            # in chronological order. This guarantees the user hears
                            # all tool outputs (e.g. balance + CVM offers).
                            turn_tool_texts: List[str] = []
                            for msg in reversed(conversation_history):
                                if msg.get("role") == "user":
                                    break
                                if msg.get("role") == "tool":
                                    try:
                                        parsed = json.loads(msg.get("content", ""))
                                        result_text_only = (
                                            parsed.get("result", "")
                                            if isinstance(parsed, dict)
                                            else ""
                                        )
                                    except (json.JSONDecodeError, TypeError):
                                        result_text_only = msg.get("content", "")
                                    if result_text_only:
                                        turn_tool_texts.append(result_text_only)
                            turn_tool_texts.reverse()
                            spoken_from_tools = " ".join(turn_tool_texts).strip()
                            fallback_text = (
                                retry_result["text"]
                                or spoken_from_tools
                                or inference_result["text"]
                                or "How would you like to proceed?"
                            )
                            append_history(conversation_history, {
                                "role": "assistant",
                                "content": fallback_text
                            })
                            await safe_send_json(websocket, {
                                "type": "response",
                                "text": fallback_text,
                                "is_final": True
                            })
                        else:
                            # If the model emitted non-tool text alongside this
                            # tool call, surface it. Otherwise send no intermediate
                            # utterance and let backend handle filler strategy.
                            if inference_result["text"]:
                                await safe_send_json(websocket, {
                                    "type": "response",
                                    "text": inference_result["text"],
                                    "is_final": True
                                })

                            call_id = str(uuid.uuid4())
                            pending_tool_calls[call_id] = inference_result["tool_call"].get("name")
                            tool_call_signatures_this_turn.add(next_signature)
                            tool_calls_this_turn += 1
                            append_history(conversation_history, {
                                "role": "assistant",
                                "tool_calls": [{
                                    "id": call_id,
                                    "function": {
                                        "name": inference_result["tool_call"].get("name"),
                                        "arguments": inference_result["tool_call"].get("arguments", {})
                                    }
                                }]
                            })
                            await safe_send_json(websocket, {
                                "type": "tool_call",
                                "id": call_id,
                                "function": {
                                    "name": inference_result["tool_call"].get("name"),
                                    "arguments": inference_result["tool_call"].get("arguments", {})
                                }
                            })
                    elif inference_result["text"]:
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": inference_result["text"]
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": inference_result["text"],
                            "is_final": True
                        })
                    else:
                        fallback_text = (
                            "Sorry, that action failed. Please try again."
                            if not ok
                            else "Done."
                        )
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": fallback_text
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": fallback_text,
                            "is_final": True
                        })

            elif msg_type == "audio":
                audio_data = message.get("data", "")
                audio_format = message.get("format", "wav")

                if audio_format == "pcm":
                    audio_bytes = base64.b64decode(audio_data)
                    audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    audio_buffer.append(audio_array)
                else:
                    audio_buffer.append(audio_data)

            elif msg_type == "process":
                if not audio_buffer:
                    await websocket.send_json({
                        "type": "error",
                        "message": "No audio received"
                    })
                    continue

                await websocket.send_json({"type": "processing", "status": "started"})

                if isinstance(audio_buffer[0], str):
                    audio_b64 = audio_buffer[0]
                else:
                    combined = np.concatenate(audio_buffer)
                    wav_buffer = io.BytesIO()
                    sf.write(wav_buffer, combined, sample_rate, format='WAV')
                    wav_buffer.seek(0)
                    audio_b64 = base64.b64encode(wav_buffer.read()).decode()

                # Cache this user audio so subsequent `tool_result` follow-up inferences
                # can re-feed it to Ultravox and keep the user's full original intent in
                # view across sequential tool calls.
                current_turn_audio_b64 = audio_b64

                # New user turn starts here: reset the per-turn tool-call guards so
                # the next chain begins with a clean slate (no stale dedup state
                # from the previous user request).
                tool_call_signatures_this_turn.clear()
                tool_calls_this_turn = 0

                append_history(conversation_history, {
                    "role": "user",
                    "content": "[audio input]",
                    "audio_b64": audio_b64
                })

                asyncio.create_task(transcribe_and_notify(
                    audio_b64, transcription_language, websocket, conversation_history
                ))

                try:
                    generator = (
                        stream_inference_with_audio_and_history(audio_b64, system_prompt, conversation_history, context_summary)
                        if len(conversation_history) > 1
                        else stream_inference_with_audio(audio_b64, system_prompt)
                    )
                    inference_result = await run_non_streaming_turn(generator, tools)

                    if inference_result["tool_call"]:
                        if inference_result["text"]:
                            await safe_send_json(websocket, {
                                "type": "response",
                                "text": inference_result["text"],
                                "is_final": False
                            })
                        call_id = str(uuid.uuid4())
                        pending_tool_calls[call_id] = inference_result["tool_call"].get("name")
                        # Record this first tool call of the turn so the per-turn dedup
                        # + cap guards (applied on follow-up inferences in tool_result)
                        # can detect loops that try to re-emit the same call later.
                        tool_call_signatures_this_turn.add(
                            make_tool_call_signature(inference_result["tool_call"])
                        )
                        tool_calls_this_turn += 1
                        append_history(conversation_history, {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": call_id,
                                "function": {
                                    "name": inference_result["tool_call"].get("name"),
                                    "arguments": inference_result["tool_call"].get("arguments", {})
                                }
                            }]
                        })
                        await safe_send_json(websocket, {
                            "type": "tool_call",
                            "id": call_id,
                            "function": {
                                "name": inference_result["tool_call"].get("name"),
                                "arguments": inference_result["tool_call"].get("arguments", {})
                            }
                        })
                    elif inference_result["text"]:
                        append_history(conversation_history, {
                            "role": "assistant",
                            "content": inference_result["text"]
                        })
                        await safe_send_json(websocket, {
                            "type": "response",
                            "text": inference_result["text"],
                            "is_final": True
                        })

                except Exception as e:
                    slog("inference", f"Inference error (non-streaming): {e}")
                    import traceback
                    traceback.print_exc()
                    if websocket.client_state == WebSocketState.CONNECTED:
                        try:
                            await websocket.send_json({
                                "type": "error",
                                "message": str(e)
                            })
                        except Exception:
                            pass

                audio_buffer.clear()

            elif msg_type == "stage_change":
                stage_config = message.get("stage_config", {})
                new_stage = apply_new_stage(stage_config)

                await websocket.send_json({
                    "type": "stage_changed",
                    "stage_id": new_stage["id"],
                    "voice": new_stage.get("voice"),
                    "tools_count": len(tools),
                })

            elif msg_type in ("get_history", "close"):
                archived_payload = await persist_final_history(session_id, conversation_history)
                final_history_payload = {
                    "type": "final_history",
                    "session_id": session_id,
                    "saved_at": archived_payload.get("saved_at"),
                    "history_version": archived_payload.get("history_version"),
                }
                if archived_payload.get("conversation_history"):
                    final_history_payload["conversation_history"] = archived_payload["conversation_history"]
                    final_history_payload["history"] = archived_payload["conversation_history"]

                await safe_send_json(websocket, final_history_payload)
                if msg_type == "close":
                    await safe_send_json(websocket, {"type": "closing", "session_id": session_id})
                    await websocket.close()
                    break

    except WebSocketDisconnect:
        slog("ws", "WebSocket disconnected (non-streaming)")
        await persist_final_history(session_id, conversation_history)
    except Exception as e:
        slog("ws", f"WebSocket error (non-streaming): {e}")
        import traceback
        traceback.print_exc()
        await persist_final_history(session_id, conversation_history)
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hausa Ultravox LLM Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    args = parser.parse_args()
    
    slog("startup", f"Starting Hausa Ultravox LLM Server on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
