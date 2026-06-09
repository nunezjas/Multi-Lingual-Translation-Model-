import os
import torch
from transformers import pipeline
from tqdm import tqdm

# --------------------------
# 1. HPC Environment Setup
# --------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

# Add FFmpeg to PATH
os.environ["PATH"] = "/home/hpc/ffmpeg-7.0.2-amd64-static:" + os.environ["PATH"]

# Folders
audio_folder = "/home/hpc/audio_creole"
output_folder = "/home/hpc/creole-turbo"
os.makedirs(output_folder, exist_ok=True)

# Determine hardware settings
device = 0 if torch.cuda.is_available() else -1
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# --------------------------
# 2. Load Models with Optimizations
# --------------------------
print("🚀 Loading Haitian Creole ASR (Whisper Medium Oswald)...")
asr_pipe = pipeline(
    "automatic-speech-recognition",
    model="jsbeaudry/whisper-medium-oswald",
    device=device,
    torch_dtype=dtype,
    chunk_length_s=30  # Critical for audio longer than 30 seconds
)

print("🌍 Loading Creole → English Translation (OPUS-MT)...")
translator = pipeline(
    "translation",
    model="Helsinki-NLP/opus-mt-ht-en",
    device=device,
    torch_dtype=dtype
)

# --------------------------
# 3. Process Files
# --------------------------
# Get list of files and sort them
files = sorted([f for f in os.listdir(audio_folder) if f.lower().endswith(".wav")])

print(f"✅ Found {len(files)} files. Starting processing...\n")

for filename in tqdm(files, desc="Processing Creole Audio"):
    base_name = os.path.splitext(filename)[0]
    output_path = os.path.join(output_folder, f"{base_name}.txt")

    # SMART RESUME: Skip if output file already exists
    if os.path.exists(output_path):
        continue

    audio_path = os.path.join(audio_folder, filename)
    
    try:
        # Step 1: Transcription (Whisper)
        # We explicitly set language to Haitian ('ht')
        asr_result = asr_pipe(
            audio_path, 
            generate_kwargs={"language": "ht", "task": "transcribe"}
        )
        haitian_text = asr_result["text"].strip()

        # Step 2: Translation (OPUS-MT)
        # Added a check to skip translation if no speech was found
        if haitian_text:
            en_result = translator(haitian_text, max_length=512)
            english_text = en_result[0]['translation_text']
        else:
            english_text = "[No speech detected]"

        # Step 3: Save Results
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"File: {filename}\n")
            f.write("="*30 + "\n")
            f.write(f"KREYÒL:\n{haitian_text}\n\n")
            f.write(f"ENGLISH:\n{english_text}\n")

    except Exception as e:
        print(f"\n❌ Error processing {filename}: {e}")
        
    # Optional: Clear VRAM for stability in long runs
    if device == 0:
        torch.cuda.empty_cache()

print("\n🎉 Done! All Creole files processed.")