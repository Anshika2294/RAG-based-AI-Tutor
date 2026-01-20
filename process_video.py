import os
import subprocess

video_dir = "Video"
audio_dir = "audio"

os.makedirs(audio_dir, exist_ok=True)

files = os.listdir(video_dir)

if len(files) != 1:
    raise Exception("Keep only ONE video in the Video folder")

file = files[0]

base_name = os.path.splitext(file)[0]

print("Converting:", file)

subprocess.run([
    "ffmpeg",
    "-i", os.path.join(video_dir, file),
    "-vn",
    os.path.join(audio_dir, base_name + ".mp3")
])

