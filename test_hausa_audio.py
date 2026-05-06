#!/usr/bin/env python3
"""
Quick test script to send audio to Ultravox and check understanding.
Uses same connection pattern as sentient agent (aiohttp + SSL disabled + Host header).
"""

import asyncio
import base64
import json
import sys
import ssl
import subprocess
import argparse
import time
import uuid
import builtins
from pathlib import Path
import aiohttp

# Convert mp3 to wav if needed
def convert_to_wav(input_path: str) -> str:
    """Convert audio to WAV format using ffmpeg."""
    input_path = Path(input_path)
    output_path = input_path.with_suffix('.wav')
    
    if input_path.suffix.lower() == '.wav':
        return str(input_path)
    
    print(f"Converting {input_path.name} to WAV...")
    subprocess.run([
        'ffmpeg', '-y', '-i', str(input_path),
        '-ar', '16000', '-ac', '1', '-acodec', 'pcm_s16le',
        str(output_path)
    ], check=True, capture_output=True)
    print(f"Converted to {output_path}")
    return str(output_path)


async def test_audio(
    audio_path: str,
    server_url: str = "wss://20.105.28.187/llm/v1/realtime",
    *,
    lang: str = "en",
    emit=None,
):
    """Send audio to Ultravox server and print response."""
    t0 = time.perf_counter()
    if emit is None:
        def emit(line: str = "") -> None:
            builtins.print(line)
    # Convert to WAV if needed
    wav_path = convert_to_wav(audio_path)
    
    # Load audio
    with open(wav_path, 'rb') as f:
        audio_b64 = base64.b64encode(f.read()).decode()
    
    emit(f"\nConnecting to {server_url}...")
    
    # SSL context for self-signed certs (same as agent)
    ssl_context = ssl.create_default_context()
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE
    
    # Host header for App Gateway routing
    headers = {"Host": "mtnaivoicebottts.mtn.ng"}
    
    connector = aiohttp.TCPConnector(ssl=ssl_context)
    async with aiohttp.ClientSession(connector=connector) as session:
        ws = await session.ws_connect(server_url, headers=headers, ssl=ssl_context, heartbeat=30)
        emit("Connected!")
        
        # Send config - ask LLM to output what it heard + response
        lang_hint = lang

        if lang_hint == "ha":
            language_rule = (
                "- Respond in BOTH Hausa and English.\n"
                "- Put Hausa first, then English.\n"
                "- Use this exact bilingual format:\n"
                "  [RESPONSE_HA]: <hausa response>\n"
                "  [RESPONSE_EN]: <english response>\n"
                "- [RESPONSE_EN] must be a faithful translation of [RESPONSE_HA].\n"
                "- The two responses must convey the SAME meaning and information (no additions, no omissions).\n"
            )
        elif lang_hint == "en":
            language_rule = "- Respond in English ONLY. Do NOT use Hausa.\n"
        else:
            language_rule = f"- Respond in the language indicated by config `language` ({lang_hint}).\n"
        
        config = {
            "type": "config",
            "sample_rate": 16000,
            "channels": 1,
            "system_prompt": (
                "You are a helpful assistant for MTN Nigeria customer service.\n\n"
                "IMPORTANT:\n"
                "- Do NOT transcribe or repeat what the user said.\n"
                "- Respond only to what you understood from the user's audio.\n"
                f"{language_rule}"
                "- Output format requirements above are mandatory.\n\n"
                "If you couldn't understand clearly, ask them to repeat."
            ),
            "language": lang_hint,
            "tools": [],
        }
        await ws.send_str(json.dumps(config))
        emit(f"Sent config (language={lang_hint})")
        
        # Wait for config ack
        msg = await ws.receive()
        config_ack_raw = msg.data
        emit(f"Config ack: {config_ack_raw}")
        
        # Send audio
        await ws.send_str(json.dumps({
            "type": "audio",
            "data": audio_b64,
            "format": "wav"
        }))
        emit(f"Sent audio ({len(audio_b64)} bytes base64)")
        
        # Trigger processing
        await ws.send_str(json.dumps({"type": "process"}))
        emit("Sent process command\n")
        
        # Collect responses
        emit("=" * 50)
        emit("RESPONSES:")
        emit("=" * 50)
        
        full_response = ""
        transcript = ""
        detected_language = None
        detected_language_probability = None
        response_done = False
        
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive(), timeout=60.0)
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    msg_type = data.get("type")
                    
                    if msg_type == "transcript":
                        transcript = data.get("text", "")
                        detected_language = data.get("language")
                        detected_language_probability = data.get("language_probability")
                        lang_prob = detected_language_probability if detected_language_probability is not None else "N/A"
                        emit(f"\n[TRANSCRIPT] (lang={detected_language}, prob={lang_prob}):")
                        emit(f"  \"{transcript}\"")
                        emit(f"[HEARD] (whisper): {transcript}")
                        # If response already done, we can exit
                        if response_done:
                            break
                        
                    elif msg_type == "response":
                        text = data.get("text", "")
                        is_final = data.get("is_final", False)
                        full_response += text
                        if text:
                            emit(text)
                        if is_final:
                            emit("\n")
                            response_done = True
                            # Wait a bit more for transcript if not received yet
                            if not transcript:
                                emit("[waiting for transcript...]")
                                continue
                            break
                            
                    elif msg_type == "processing":
                        emit(f"[STATUS] {data.get('status')}")
                        
                    elif msg_type == "config_ack":
                        pass  # Already printed
                        
                    elif msg_type == "error":
                        emit(f"\n[ERROR] {data.get('message')}")
                        break
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    emit(f"\n[WS] Connection closed: {msg.type}")
                    break
                        
            except asyncio.TimeoutError:
                if response_done:
                    emit("[transcript timed out]")
                else:
                    emit("\n[TIMEOUT] No response in 60s")
                break
        
        emit("=" * 50)
        emit("SUMMARY:")
        emit(f"  Detected language: {detected_language}")
        emit(f"  Heard (whisper): {transcript}")
        emit(f"  Response: {full_response}")
        emit("=" * 50)

        t_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "audio_path": str(audio_path),
            "wav_path": str(wav_path),
            "server_url": server_url,
            "lang_hint": lang_hint,
            "session_config_ack": config_ack_raw,
            "detected_language": detected_language,
            "detected_language_probability": detected_language_probability,
            "transcript": transcript,
            "response": full_response,
            "elapsed_ms": t_ms,
        }


def _make_emitter(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(line: str = "") -> None:
        # Mirror console output and append to a .log file.
        builtins.print(line)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    return emit


def _normalize_one_line(text: str) -> str:
    return " ".join(str(text).replace("\n", " ").split()).strip()


def _append_simple_log(
    simple_log_path: Path,
    *,
    audio_file: str,
    transcript: str,
    heard: str,
    response: str,
) -> None:
    simple_log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(simple_log_path, "a", encoding="utf-8") as f:
        f.write(f"audio_file: {audio_file}\n")
        f.write(f"Transcript: {_normalize_one_line(transcript)}\n")
        f.write(f"Heard: {_normalize_one_line(heard)}\n")
        f.write(f"Response: {_normalize_one_line(response)}\n")
        f.write("\n\n\n\n")


async def run_one(
    audio_file: str,
    server: str,
    lang: str,
    log_path: Path,
    simple_log_path: Path | None,
) -> dict:
    run_id = str(uuid.uuid4())
    started_at = time.time()
    emit = _make_emitter(log_path)
    emit("")
    emit(f"run_id={run_id}")
    emit(f"started_at_unix={started_at}")
    emit(f"audio_file={audio_file}")
    emit(f"server={server}")
    emit(f"lang={lang}")
    try:
        result = await test_audio(audio_file, server, lang=lang, emit=emit)
        emit(f"ok={result.get('ok')}")
        emit(f"elapsed_ms={result.get('elapsed_ms'):.1f}")
        if simple_log_path is not None:
            _append_simple_log(
                simple_log_path,
                audio_file=audio_file,
                transcript=result.get("transcript", ""),
                heard=result.get("transcript", ""),
                response=result.get("response", ""),
            )
    except Exception as exc:
        emit(f"ok=False")
        emit(f"error={repr(exc)}")
    finally:
        emit(f"finished_at_unix={time.time()}")
    return {"ok": True}


def _infer_lang_from_filename(audio_file: str) -> str:
    name = Path(audio_file).name.lower()
    if name.startswith("english_"):
        return "en"
    if name.startswith("hausa_"):
        return "ha"
    return "en"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Send audio to Ultravox realtime websocket and print transcript/response."
    )
    parser.add_argument("audio_file", nargs="?", help="Path to .wav or .mp3 file")
    parser.add_argument(
        "server",
        nargs="?",
        default="ws://localhost:8000/v1/realtime",
        help="Websocket URL",
    )
    parser.add_argument(
        "--lang",
        default="auto",
        help="Language hint to send in config: auto|en|ha (default: auto)",
    )
    parser.add_argument(
        "--both",
        action="store_true",
        help="Run twice per audio: --lang en and --lang ha (ignores --lang)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run against all *.wav and *.mp3 files in the current directory",
    )
    parser.add_argument(
        "--log",
        default="audio_test_runs.log",
        help="Append human-readable runs to this file (default: audio_test_runs.log)",
    )
    parser.add_argument(
        "--simple-log",
        default="",
        help="Optional: write a simplified log (Transcript/Heard/Response only) to this file",
    )
    args = parser.parse_args()

    print(f"Server: {args.server}")
    log_path = Path(args.log)
    simple_log_path = Path(args.simple_log) if args.simple_log.strip() else None

    if args.all:
        audio_files = sorted([p.name for p in Path(".").glob("*.wav")] + [p.name for p in Path(".").glob("*.mp3")])
        if not audio_files:
            raise SystemExit("No *.wav or *.mp3 files found in current directory.")
    else:
        if not args.audio_file:
            raise SystemExit("audio_file is required unless --all is set.")
        audio_files = [args.audio_file]

    if args.lang not in ("auto", "en", "ha"):
        raise SystemExit("--lang must be one of: auto, en, ha")

    print(f"Audios: {audio_files}")
    if args.both:
        print("Langs: ['en', 'ha'] (forced by --both)")
    else:
        print(f"Langs: {args.lang}")
    print(f"Log: {log_path}")
    if simple_log_path is not None:
        print(f"Simple log: {simple_log_path}")

    async def main() -> None:
        for audio in audio_files:
            if args.both:
                langs = ["en", "ha"]
            else:
                langs = [_infer_lang_from_filename(audio)] if args.lang == "auto" else [args.lang]

            # Show the per-file chosen lang(s) clearly.
            if not args.both:
                print(f"\nSelected lang for {audio}: {langs[0]}")

            for lang in langs:
                print("\n" + "=" * 60)
                print(f"RUN audio={audio} lang={lang}")
                print("=" * 60)
                await run_one(audio, args.server, lang, log_path, simple_log_path)

    asyncio.run(main())
