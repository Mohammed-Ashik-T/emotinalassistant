import base64
import io
import torch
import soundfile as sf
import numpy as np
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, pipeline

print("Loading Speech-to-Text model...")
stt_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
stt_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")

print("Loading Audio Sentiment model...")
audio_sentiment = pipeline(
    "audio-classification",
    model="superb/hubert-large-superb-er"
)

def analyze_audio_stream(audio_base64: str):
    """
    Decode WAV audio, run STT + sentiment
    """
    # Decode base64 → WAV
    audio_bytes = base64.b64decode(audio_base64)
    waveform, sr = sf.read(io.BytesIO(audio_bytes))

    # Ensure mono
    if len(waveform.shape) > 1:
        waveform = waveform.mean(axis=1)

    waveform_tensor = torch.tensor(waveform, dtype=torch.float32)

    # -------- Speech to Text --------
    inputs = stt_processor(
        waveform_tensor,
        sampling_rate=sr,
        return_tensors="pt",
        padding=True
    )

    with torch.no_grad():
        logits = stt_model(inputs.input_values).logits

    predicted_ids = torch.argmax(logits, dim=-1)
    transcript = stt_processor.batch_decode(predicted_ids)[0]

    # -------- Sentiment --------
    sentiment_result = audio_sentiment(waveform, sampling_rate=sr)
    label = sentiment_result[0]["label"]
    score = float(sentiment_result[0]["score"])

    return transcript.strip(), label, score
