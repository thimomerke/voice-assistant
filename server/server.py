import os
from io import BytesIO
import wave

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import Response
import whisper
import tempfile
import numpy as np
import soundfile as sf
import requests
from piper import PiperVoice, SynthesisConfig

app = FastAPI()
model = whisper.load_model("base")
voice = None
path = os.path.dirname(os.path.abspath(__file__))


def sanitize_header_value(value):
    return str(value).replace("\r", " ").replace("\n", " ").strip()

def get_piper_voice():
    global voice
    if voice is not None:
        return voice

    piper_model = os.path.join(path, "en_US-hfc_female-medium.onnx") #os.getenv("PIPER_MODEL")
    print(f"Loading Piper model from: {piper_model}")
    if not piper_model:
        print("PIPER_MODEL environment variable not set. Please set it to the path of your Piper ONNX model.")
        raise RuntimeError("PIPER_MODEL is not configured")

    use_cuda = os.getenv("PIPER_USE_CUDA", "").lower() in {"1", "true", "yes", "on"}

    try:
        voice = PiperVoice.load(piper_model, use_cuda=use_cuda)
    except Exception as exc:
        print("PIPER_MODEL loading failed.")
        raise RuntimeError(f"Failed to load Piper voice: {exc}") from exc

    return voice

def run_agent(text):
    # Get Home Assistant configuration from environment variables
    hass_url = os.getenv("HASS_URL", "http://homeassistant.local:8123").rstrip("/")
    hass_token = os.getenv("HASS_TOKEN", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJiYmM2N2I2NzRiNDQ0MmNmOGU5MjEwZmNlNWZkYTU1NCIsImlhdCI6MTc3Njg5NzMwMywiZXhwIjoyMDkyMjU3MzAzfQ.D-s3tQPsZ9RBw1PxchQERUc684HcfRphnP2gIIxEPdE")
    hass_language = os.getenv("HASS_LANGUAGE")
    hass_agent_id = "conversation.ollama_conversation" #os.getenv("HASS_AGENT_ID")
    
    if not hass_url or not hass_token:
        # Fallback: return the transcribed text if HA not configured
        return f"Home Assistant not configured. Transcribed: {text}", "home_assistant"
    
    try:
        # We already have text from Whisper, so use the supported conversation API.
        # The Assist voice pipeline itself is exposed over WebSocket, not this REST path.
        url = f"{hass_url}/api/conversation/process"
        headers = {
            "Authorization": f"Bearer {hass_token}",
            "Content-Type": "application/json"
        }
        data = {
            "text": text
        }
        if hass_language:
            data["language"] = hass_language
        if hass_agent_id:
            data["agent_id"] = hass_agent_id

        selected_agent = hass_agent_id or "home_assistant"
        print(f"Calling Home Assistant conversation agent: {selected_agent}")
        
        response = requests.post(url, headers=headers, json=data, timeout=30)
        response.raise_for_status()
        
        result = response.json()
        
        # Extract the spoken response text from the conversation result.
        speech = (
            result.get("response", {})
            .get("speech", {})
            .get("plain", {})
            .get("speech")
        )
        if speech:
            return speech, selected_agent

        return f"Unexpected Home Assistant response format: {result}", selected_agent
            
    except requests.exceptions.RequestException as e:
        return f"Error calling Home Assistant: {str(e)}", hass_agent_id or "home_assistant"
    except Exception as e:
        return f"Unexpected error: {str(e)}", hass_agent_id or "home_assistant"


def synthesize_speech(text):
    voice = get_piper_voice()
    syn_config = SynthesisConfig(
        speaker_id=int(os.getenv("PIPER_SPEAKER", "0")),
        length_scale=float(os.getenv("PIPER_LENGTH_SCALE", "1.0")),
        noise_scale=float(os.getenv("PIPER_NOISE_SCALE", "0.667")),
        noise_w_scale=float(os.getenv("PIPER_NOISE_W", "0.8")),
        volume=float(os.getenv("PIPER_VOLUME", "1.0")),
        normalize_audio=os.getenv("PIPER_NORMALIZE_AUDIO", "true").lower() in {"1", "true", "yes", "on"},
    )

    wav_buffer = BytesIO()
    with wave.open(wav_buffer, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file, syn_config=syn_config)

    if wav_buffer.getbuffer().nbytes == 0:
        raise RuntimeError("Piper synthesis returned empty audio")

    return wav_buffer.getvalue()


@app.post("/process")
async def process_audio(file: UploadFile):
    file_content = await file.read()
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp_path = tmp.name
    
    try:
        # Versuche zuerst als WAV-Datei zu lesen
        try:
            # Speichere die Datei und lass FFmpeg/Whisper sie verarbeiten
            with open(tmp_path, "wb") as f:
                f.write(file_content)
            result = model.transcribe(tmp_path, language="en")
        except Exception as e:
            # Falls keine gültige WAV-Datei, versuche als rohe Audiodaten (float32 @ 16kHz)
            audio_data = np.frombuffer(file_content, dtype=np.float32)
            sf.write(tmp_path, audio_data, 16000)
            result = model.transcribe(tmp_path, language="en")
        
        text = result["text"]
        response_text, used_agent_id = run_agent(text)
        audio_bytes = synthesize_speech(response_text)

        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={
                "X-Transcribed-Text": sanitize_header_value(text),
                "X-Assistant-Text": sanitize_header_value(response_text),
                "X-HA-Agent-Id": sanitize_header_value(used_agent_id),
            },
        )
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    finally:
        # Cleanup temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
