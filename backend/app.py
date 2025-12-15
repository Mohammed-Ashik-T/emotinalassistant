import asyncio
import json
import websockets
from services.audio_service import analyze_audio_stream  # real ML model here
from services.nlp_service import analyze_text
from db.database import insert_result

connected_clients = set()

async def handler(ws, path):
    connected_clients.add(ws)
    print("Client connected")
    try:
        async for message in ws:
            data = json.loads(message)
            msg_type = data.get("type")

            # ----- Live audio streaming -----
            if msg_type == "audio_chunk":
                audio_bytes_b64 = data.get("chunk", "")
                if audio_bytes_b64:
                    try:
                        # Real ML speech-to-text + audio sentiment
                        transcript, sentiment, score = analyze_audio_stream(audio_bytes_b64)
                        insert_result("voice", json.dumps({
                            "transcript": transcript,
                            "label": sentiment,
                            "score": score
                        }))
                        await ws.send(json.dumps({
                            "transcript": transcript,
                            "label": sentiment,
                            "score": score
                        }))
                    except Exception as e:
                        print("Error processing audio:", e)

            # ----- Chat -----
            elif msg_type == "chat":
                text = data.get("message", "")
                result = analyze_text(text)
                insert_result("chat", json.dumps({"text": text, **result}))
                await ws.send(json.dumps(result))

    finally:
        connected_clients.remove(ws)
        print("Client disconnected")

async def main():
    async with websockets.serve(handler, "127.0.0.1", 8765):
        print("WebSocket server running at ws://127.0.0.1:8765")
        await asyncio.Future()  # run forever

if __name__ == "__main__":
    print("Loading Audio Sentiment Model...")
    asyncio.run(main())
