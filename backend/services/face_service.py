import numpy as np

print("Loading Face Model...")

def analyze_face(frame_base64: str):
    # Decode frame and run emotion detection (placeholder)
    emotion = np.random.choice(["happy", "sad", "angry", "surprised", "neutral"])
    return {"type": "webcam", "emotion": emotion}
