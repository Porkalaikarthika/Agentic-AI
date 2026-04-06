import asyncio
from providers.stt_cerebras import CerebrasSTT

async def main():
    stt = CerebrasSTT()

    with open("tests/audio.wav", "rb") as f:
        audio_bytes = f.read()

    print("Sending audio to Cerebras...")

    result = await stt.transcribe(audio_bytes, "audio/wav")

    print("\nTranscript:")
    print(result)

if __name__ == "__main__":
    asyncio.run(main())