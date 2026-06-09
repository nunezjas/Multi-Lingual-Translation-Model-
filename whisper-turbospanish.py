import os
import torch
from transformers import pipeline
from tqdm import tqdm

# --------------------------
# 1. HPC Environment Stability
# --------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

# Ensure FFmpeg is accessible for audio decoding
os.environ["PATH"] = "/home/hpc/ffmpeg-7.0.2-amd64-static:" + os.environ["PATH"]

# Folders
audio_folder = "/home/hpc/audio_spanish"
output_folder = "/home/hpc/spanish-turbo"
os.makedirs(output_folder, exist_ok=True)

# Hardware setup
device = 0 if torch.cuda.is_available() else -1
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# --------------------------
# 2. Load Models (Whisper Turbo + NLLB)
# --------------------------
print("🚀 Loading Whisper Large-v3-Turbo for Spanish...")
asr_pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-large-v3-turbo",
    device=device,
    torch_dtype=dtype,
    chunk_length_s=30  # Essential for processing long TEDx style files
)

print("🌍 Loading NLLB-200 Translation model...")
translator = pipeline(
    "translation",
    model="facebook/nllb-200-distilled-600M",
    device=device,
    torch_dtype=dtype
)

# --------------------------
# 3. Process Files
# --------------------------
files = sorted([f for f in os.listdir(audio_folder) if f.lower().endswith(".wav")])

print(f"✅ Found {len(files)} files. Beginning transcription...\n")

for filename in tqdm(files, desc="Spanish ASR Pipeline"):
    base_name = os.path.splitext(filename)[0]
    output_path = os.path.join(output_folder, f"{base_name}.txt")

    # SMART RESUME: Skips if file is already processed
    if os.path.exists(output_path):
        continue

    audio_path = os.path.join(audio_folder, filename)
    
    try:
        # Step 1: Transcribe Spanish
        # Using 'spanish' and 'transcribe' task ensures no auto-translation inside Whisper
        asr_result = asr_pipe(
            audio_path, 
            generate_kwargs={"language": "spanish", "task": "transcribe"}
        )
        es_text = asr_result["text"].strip()

        # Step 2: Translate to English
        if es_text:
            # Spanish code for NLLB is 'spa_Latn'
            en_result = translator(es_text, src_lang="spa_Latn", tgt_lang="eng_Latn")
            en_text = en_result[0]['translation_text']
        else:
            en_text = "[No speech detected]"

        # Step 3: Save Result
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"File: {filename}\n")
            f.write("-" * 30 + "\n")
            f.write(f"SPANISH TRANSCRIPTION:\n{es_text}\n\n")
            f.write(f"ENGLISH TRANSLATION:\n{en_text}\n")

    except Exception as e:
        print(f"\n❌ Error processing {filename}: {e}")
        
    # Periodic VRAM cleanup
    if device == 0:
        torch.cuda.empty_cache()

print("\n🎉 Success! Spanish to English pipeline complete.")