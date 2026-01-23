import whisper
import json
import os
import time

model = whisper.load_model("medium")  # safer than large-v2

audios = sorted(os.listdir("audios"))
os.makedirs("jsons", exist_ok=True)

for idx, audio in enumerate(audios, 1):

    if "_" not in audio or not audio.endswith(".mp3"):
        continue

    number = audio.split("_")[0]
    title = os.path.splitext(audio.split("_", 1)[1])[0]

    print(f"[{idx}/{len(audios)}] Processing:", audio)

    result = model.transcribe(
        audio=f"audios/{audio}",
        language="hi",
        task="translate",
        word_timestamps=False
    )

    chunks = []
    for segment in result["segments"]:
        chunks.append({
            "number": number,
            "title": title,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })

    output = {
        "source": audio,
        "chunks": chunks,
        "full_text": result["text"]
    }

    with open(f"jsons/{audio}.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("✔ Done:", audio)
    time.sleep(3)  # prevents CPU overheating
