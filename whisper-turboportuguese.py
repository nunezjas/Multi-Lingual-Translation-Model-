import os
import torch
from transformers import pipeline
from tqdm import tqdm

# --------------------------
# 1. HPC Environment Optimization
# --------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

# Ensure FFmpeg is available for audio processing
os.environ["PATH"] = "/home/hpc/ffmpeg-7.0.2-amd64-static:" + os.environ["PATH"]

# Folders
audio_folder = "/home/hpc/audio_portuguese"
output_folder = "/home/hpc/portuguese-turbo"
os.makedirs(output_folder, exist_ok=True)

# Hardware setup
device = 0 if torch.cuda.is_available() else -1
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# --------------------------
# 2. Load Models
# --------------------------
print("🚀 Loading Whisper Large-v3-Turbo for Portuguese...")
asr_pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-large-v3-turbo",
    device=device,
    torch_dtype=dtype,
    chunk_length_s=30  # Allows for files of any length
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
# Sorting ensures consistency; filter for .wav files
files = sorted([f for f in os.listdir(audio_folder) if f.lower().endswith(".wav")])

print(f"✅ Found {len(files)} files. Starting processing...\n")

for filename in tqdm(files, desc="Processing Portuguese Audio"):
    base_name = os.path.splitext(filename)[0]
    output_path = os.path.join(output_folder, f"{base_name}.txt")

    # SMART RESUME: Skip if text file already exists
    if os.path.exists(output_path):
        continue

    audio_path = os.path.join(audio_folder, filename)
    
    try:
        # Step 1: Transcribe (Whisper Turbo)
        # We specify Portuguese ('pt') and 'transcribe' task
        asr_result = asr_pipe(
            audio_path, 
            generate_kwargs={"language": "portuguese", "task": "transcribe"}
        )
        pt_text = asr_result["text"].strip()

        # Step 2: Translate (NLLB-200)
        if pt_text:
            # Portuguese code for NLLB is 'por_Latn'
            en_result = translator(pt_text, src_lang="por_Latn", tgt_lang="eng_Latn")
            en_text = en_result[0]['translation_text']
        else:
            en_text = "[No speech detected]"

        # Step 3: Save Result
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"File: {filename}\n")
            f.write("-" * 30 + "\n")
            f.write(f"PORTUGUESE:\n{pt_text}\n\n")
            f.write(f"ENGLISH:\n{en_text}\n")

    except Exception as e:
        print(f"\n❌ Error processing {filename}: {e}")
        
    # Free up memory to prevent HPC crashes during long loops
    if device == 0:
        torch.cuda.empty_cache()

print("\n🎉 Done! All Portuguese files have been processed.")