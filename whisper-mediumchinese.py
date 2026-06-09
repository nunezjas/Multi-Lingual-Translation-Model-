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
audio_folder = "/home/hpc/chinese_audio"
output_folder = "/home/hpc/chinese-medium"
os.makedirs(output_folder, exist_ok=True)

# Start from specific file (optional)
start_file = "38_5890_20170918132502.wav"    
start_processing = False

# --------------------------
# Load ASR and MT models
# --------------------------
print("Loading Chinese ASR model...")
asr_pipe = pipeline(
    "automatic-speech-recognition",
    model="jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
    device=0 if torch.cuda.is_available() else -1
)
print("✅ ASR loaded.\n")

print("Loading Chinese → English translation model...")
translator = pipeline(
    "translation",
    model="facebook/nllb-200-distilled-600M",
    src_lang="zho_Hans",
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
        # 1️⃣ Transcribe Chinese
        zh_text = asr_pipe(audio_path)["text"]

        # 2️⃣ Translate to English
        en_text = translator(zh_text)[0]['translation_text']

        # 3️⃣ Save result
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join(output_folder, f"{base_name}.txt")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"File: {filename}\n\n")
            f.write("=== Chinese Transcription ===\n")
            f.write(zh_text + "\n\n")
            f.write("=== English Translation ===\n")
            f.write(en_text + "\n")

        print(f"✅ Saved → {output_path}\n")
        print("-------------------------------------------------------------\n")

    except Exception as e:
        print(f"❌ Error processing {filename}: {e}\n")
