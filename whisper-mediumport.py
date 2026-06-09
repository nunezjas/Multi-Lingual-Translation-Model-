import os
import torch
from transformers import pipeline

# --------------------------
# Limit threads for HPC stability
# --------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

# Add FFmpeg folder to PATH (if needed)
os.environ["PATH"] = "/home/hpc/ffmpeg-7.0.2-amd64-static:" + os.environ["PATH"]

# --------------------------
# Folders
# --------------------------
audio_folder = "/home/hpc/audio_portuguese"
output_folder = "/home/hpc/portuguese-turbo"
os.makedirs(output_folder, exist_ok=True)

# Start from specific file (optional)
start_file = "A04wa_SH1WM-0002.wav"
start_processing = False

# --------------------------
# Load ASR and MT models
# --------------------------
print("Loading Portuguese ASR model...")
asr_pipe = pipeline(
    "automatic-speech-recognition",
    model="jonatasgrosman/wav2vec2-large-xlsr-53-portuguese",
    device=0 if torch.cuda.is_available() else -1
)
print("✅ ASR loaded.\n")

print("Loading Portuguese → English translation model...")
translator = pipeline(
    "translation",
    model="facebook/nllb-200-distilled-600M",
    src_lang="por_Latn",
    tgt_lang="eng_Latn",
    device=0 if torch.cuda.is_available() else -1
)
print("✅ Translator loaded.\n")

# --------------------------
# Process Files
# --------------------------
for filename in sorted(os.listdir(audio_folder)):
    if not filename.lower().endswith(".wav"):
        continue

    # Skip files until start_file reached
    if not start_processing:
        if filename == start_file:
            start_processing = True
        else:
            continue

    audio_path = os.path.join(audio_folder, filename)
    print(f"Transcribing: {filename} ...")

    try:
        # 1️⃣ Transcribe Portuguese
        pt_text = asr_pipe(audio_path)["text"]

        # 2️⃣ Translate to English
        en_text = translator(pt_text)[0]['translation_text']

        # 3️⃣ Save result immediately
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join(output_folder, f"{base_name}.txt")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"File: {filename}\n\n")
            f.write("=== Portuguese Transcription ===\n")
            f.write(pt_text + "\n\n")
            f.write("=== English Translation ===\n")
            f.write(en_text + "\n")

        print(f"✅ Saved → {output_path}\n")
        print("-------------------------------------------------------------\n")

    except Exception as e:
        print(f"❌ Error processing {filename}: {e}\n")
