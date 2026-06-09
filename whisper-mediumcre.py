import os
import torch
from transformers import pipeline  # ✅ Missing import added

# --------------------------
# Limit threads for HPC stability
# --------------------------
os.environ["OMP_NUM_THREADS"] = "1"   # OpenMP
os.environ["MKL_NUM_THREADS"] = "1"   # MKL
torch.set_num_threads(1)

# Add your FFmpeg folder to PATH
os.environ["PATH"] = "/home/hpc/ffmpeg-7.0.2-amd64-static:" + os.environ["PATH"]

# Folder containing .wav files
audio_folder = "/home/hpc/audio_creole"

# Specify the file to start from
start_file = "BIFW_3i01.wav"
start_processing = False

# Folder to save text outputs
output_folder = "/home/hpc/creole-turbo"
os.makedirs(output_folder, exist_ok=True)

# --------------------------
# Load ASR and translation models
# --------------------------
print("Loading Haitian Creole ASR model...")
asr_pipe = pipeline(
    "automatic-speech-recognition",
    model="jsbeaudry/whisper-medium-oswald",
    device=0 if torch.cuda.is_available() else -1  # ✅ ensures GPU use if available
)
print("ASR model loaded.\n")

print("Loading Haitian Creole → English translation model...")
translator = pipeline(
    "translation",
    model="Helsinki-NLP/opus-mt-ht-en",
    device=0 if torch.cuda.is_available() else -1
)
print("Translation model loaded.\n")

# --------------------------
# Process files
# --------------------------
for filename in sorted(os.listdir(audio_folder)):
    if not filename.lower().endswith(".wav"):
        continue

    # Skip files until start_file is found
    if not start_processing:
        if filename == start_file:
            start_processing = True
        else:
            continue

    audio_path = os.path.join(audio_folder, filename)
    print(f"Transcribing: {filename} ...")

    try:
        # 1️⃣ Haitian Creole transcription
        haitian_text = asr_pipe(audio_path)["text"]

        # 2️⃣ Translate to English
        english_text = translator(haitian_text, max_length=500)[0]['translation_text']

        # 3️⃣ Save both outputs
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join(output_folder, f"{base_name}.txt")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"File: {filename}\n\n")
            f.write("=== Haitian Creole Transcription ===\n")
            f.write(haitian_text + "\n\n")
            f.write("=== English Translation ===\n")
            f.write(english_text + "\n")

        print(f"Saved results to {output_path}\n")
        print("-------------------------------------------------------------\n")

    except Exception as e:
        print(f"Error processing {filename}: {e}\n")
