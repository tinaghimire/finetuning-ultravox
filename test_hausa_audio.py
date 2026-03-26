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


async def test_audio(audio_path: str, server_url: str = "wss://20.105.28.187/llm/v1/realtime"):
    """Send audio to Ultravox server and print response."""
    # Convert to WAV if needed
    wav_path = convert_to_wav(audio_path)
    
    # Load audio
    with open(wav_path, 'rb') as f:
        audio_b64 = base64.b64encode(f.read()).decode()
    
    print(f"\nConnecting to {server_url}...")
    
    # SSL context for self-signed certs (same as agent)
    ssl_context = ssl.create_default_context()
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE
    
    # Host header for App Gateway routing
    headers = {"Host": "mtnaivoicebottts.mtn.ng"}
    
    connector = aiohttp.TCPConnector(ssl=ssl_context)
    async with aiohttp.ClientSession(connector=connector) as session:
        ws = await session.ws_connect(server_url, headers=headers, ssl=ssl_context, heartbeat=30)
        print("Connected!")
        
        # Send config - ask LLM to output what it heard + response
        lang_hint = "en" if "english" in audio_path.lower() else "ha"
        
        config = {
            "type": "config",
            "sample_rate": 16000,
            "channels": 1,
            "system_prompt": """You are a helpful assistant for MTN Nigeria customer service.

IMPORTANT: Always respond in this EXACT format:

[HEARD]: <transcribe exactly what the user said, word for word>
[RESPONSE]: <your helpful response to their request>

If you couldn't understand clearly, write [HEARD]: <unclear> and ask them to repeat.""",
            "language": lang_hint,
            "tools": [],
        }
        await ws.send_str(json.dumps(config))
        print(f"Sent config (language={lang_hint})")
        
        # Wait for config ack
        msg = await ws.receive()
        print(f"Config ack: {msg.data}")
        
        # Send audio
        await ws.send_str(json.dumps({
            "type": "audio",
            "data": audio_b64,
            "format": "wav"
        }))
        print(f"Sent audio ({len(audio_b64)} bytes base64)")
        
        # Trigger processing
        await ws.send_str(json.dumps({"type": "process"}))
        print("Sent process command\n")
        
        # Collect responses
        print("=" * 50)
        print("RESPONSES:")
        print("=" * 50)
        
        full_response = ""
        transcript = ""
        detected_language = None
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
                        lang_prob = data.get("language_probability", "N/A")
                        print(f"\n[TRANSCRIPT] (lang={detected_language}, prob={lang_prob}):")
                        print(f"  \"{transcript}\"")
                        # If response already done, we can exit
                        if response_done:
                            break
                        
                    elif msg_type == "response":
                        text = data.get("text", "")
                        is_final = data.get("is_final", False)
                        full_response += text
                        if text:
                            print(text, end="", flush=True)
                        if is_final:
                            print("\n")
                            response_done = True
                            # Wait a bit more for transcript if not received yet
                            if not transcript:
                                print("[waiting for transcript...]")
                                continue
                            break
                            
                    elif msg_type == "processing":
                        print(f"[STATUS] {data.get('status')}")
                        
                    elif msg_type == "config_ack":
                        pass  # Already printed
                        
                    elif msg_type == "error":
                        print(f"\n[ERROR] {data.get('message')}")
                        break
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    print(f"\n[WS] Connection closed: {msg.type}")
                    break
                        
            except asyncio.TimeoutError:
                if response_done:
                    print("[transcript timed out]")
                else:
                    print("\n[TIMEOUT] No response in 60s")
                break
        
        print("=" * 50)
        print("SUMMARY:")
        print(f"  Detected language: {detected_language}")
        print(f"  Transcript: {transcript}")
        print(f"  Response: {full_response}")
        print("=" * 50)


if __name__ == "__main__":
    audio_file = sys.argv[1] if len(sys.argv) > 1 else "/Users/joseph/Downloads/yarn_63262.mp3"
    server = sys.argv[2] if len(sys.argv) > 2 else "ws://localhost:8000/v1/realtime"
    
    print(f"Testing: {audio_file}")
    print(f"Server: {server}")
    
    asyncio.run(test_audio(audio_file, server))
