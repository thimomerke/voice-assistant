import os
from io import BytesIO

from pathlib import Path
import soundfile as sf
import tempfile

import numpy as np
import requests
import sounddevice as sd
import sherpa_onnx

MAIN_DIR = Path(__file__).resolve().parent
MODEL_DIR = MAIN_DIR / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
WAKE = "HH EY1 K AH0 M P Y UW1 T ER0 @HEY_COMPUTER"  # same style as test_wavs/keywords.txt in MODEL_DIR

beep1_data, beep1_rate = sf.read(MAIN_DIR / "beep1.wav")

if __name__ == "__main__":
    root = MODEL_DIR
    tokens = root / "tokens.txt"
    encoders = [p for p in root.glob("encoder*.onnx") if ".int8.onnx" not in p.name]
    encoders.sort(
        key=lambda p: (0 if "chunk-16" in p.name else 1 if "chunk-8" in p.name else 2, p.name)
    )
    encoder = decoder = joiner = None
    for enc in encoders:
        if not enc.name.startswith("encoder"):
            continue
        sfx = enc.name[len("encoder") :]
        dec, joi = root / f"decoder{sfx}", root / f"joiner{sfx}"
        if dec.is_file() and joi.is_file():
            encoder, decoder, joiner = enc, dec, joi
            break

    kw = Path(__file__).with_name("_wake_keywords.txt")
    kw.write_text(WAKE.strip() + "\n", encoding="utf-8")

    spotter = sherpa_onnx.KeywordSpotter(
        tokens=str(tokens),
        encoder=str(encoder),
        decoder=str(decoder),
        joiner=str(joiner),
        keywords_file=str(kw),
    )
    kws_stream = spotter.create_stream()

    def send_audio(audio):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp_path = tmp.name
            sf.write(tmp_path, audio, 16000)
        
        try:
            with open(tmp_path, "rb") as f:
                response = requests.post(
                    "http://localhost:8000/process",
                    files={"file": ("audio.wav", f, "audio/wav")},
                    timeout=60,
                )
            response.raise_for_status()
            return response
        finally:
            os.remove(tmp_path)

    def play_response_audio(response):
        audio, sample_rate = sf.read(BytesIO(response.content), dtype="float32")
        sd.play(audio, sample_rate)
        sd.wait()

    def record():
        sd.play(beep1_data, beep1_rate)
        sd.wait()  # Wait for beep to finish
        
        print("Recording... (listening for silence to stop)")
        frames = []
        chunk_size = 1024
        silence_threshold = 0.005  # Adjust based on  environment
        silence_duration_frames = int(1.0 * 16000 / chunk_size)  # 1.0 seconds of silence
        consecutive_silent_frames = 0
        
        def is_silent(chunk, threshold):
            rms = np.sqrt(np.mean(chunk ** 2))
            return rms < threshold
        
        stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=chunk_size)
        with stream:
            while True:
                chunk, _ = stream.read(chunk_size)
                frames.append(chunk)
                
                if is_silent(chunk, silence_threshold):
                    consecutive_silent_frames += 1
                    if consecutive_silent_frames >= silence_duration_frames:
                        print("Silence detected, stopping recording.")
                        break
                else:
                    consecutive_silent_frames = 0
        
        audio = np.concatenate(frames)
        response = send_audio(audio)
        print("Transcribed text:", response.headers.get("X-Transcribed-Text", ""))
        print("Assistant response:", response.headers.get("X-Assistant-Text", ""))
        play_response_audio(response)

    def callback(indata, frames, _t, _s):
        kws_stream.accept_waveform(16000, indata[:, 0])
        while spotter.is_ready(kws_stream):
            spotter.decode_stream(kws_stream)
        if spotter.get_result(kws_stream):
            record()
            spotter.reset_stream(kws_stream)

    with sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=callback):
        input("Listening...")
