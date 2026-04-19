import os

from fastapi import FastAPI, UploadFile
import whisper
import tempfile
import numpy as np
import soundfile as sf

app = FastAPI()
model = whisper.load_model("base")

def run_agent(text):
    # Hier kannst du deine Agent-Logik implementieren
    # Für jetzt einfach den Text zurückgeben
    return text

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
        response = run_agent(text)
        
        return {"text": response}
    finally:
        # Cleanup temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)