import os
import torch
from transformers import pipeline
from tqdm import tqdm

# =========================================================
#  HPC / Environment Optimization
# =========================================================
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)
os.environ["PATH"] = "/home/hpc/ffmpeg-7.0.2-amd64-static:" + os.environ["PATH"]

# =========================================================
#  Configuration
# =========================================================
audio_folder = "/home/hpc/audio_chinese"
output_folder = "/home/hpc/chinese-turbo"
os.makedirs(output_folder, exist_ok=True)

device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# =========================================================
#  Load Whisper Large-v3-Turbo
# =========================================================
print(" Loading Whisper Large-v3-Turbo (Optimized)...")
model_id = "openai/whisper-large-v3-turbo"

asr_pipe = pipeline(
    "automatic-speech-recognition",
    model=model_id,
    torch_dtype=torch_dtype,
    device=device,
    model_kwargs={
        "low_cpu_mem_usage": True,
        "use_safetensors": True
    },
    chunk_length_s=20,  
)

# =========================================================
#  Processing
# =========================================================
files = sorted([f for f in os.listdir(audio_folder) if f.lower().endswith(".wav")])
print(f"Found {len(files)} files. Starting processing...\n")

for filename in tqdm(files, desc="Processing Files"):
    base_name = os.path.splitext(filename)[0]
    output_path = os.path.join(output_folder, f"{base_name}.txt")

    # SMART RESUME
    if os.path.exists(output_path):
        continue

    audio_path = os.path.join(audio_folder, filename)

    try:
        result = asr_pipe(
            audio_path,
            generate_kwargs={
                "task": "transcribe",               # now Chinese -> Chinese
                "language": "zh",                    # force Chinese language
                "temperature": 0.0,                  # deterministic
                "beam_size": 8,                      # bigger search
                "best_of": 8,
                "condition_on_previous_text": False,
                "length_penalty": 1.0,
                "no_speech_threshold": 0.6,
                "compression_ratio_threshold": 2.4
            }
        )

        zh_text = result["text"].strip()
        if not zh_text:
            zh_text = "[No speech detected]"

        # Save CLEAN Chinese output (for BLEU)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(zh_text)

    except Exception as e:
        print(f"\n Error processing {filename}: {e}")

    if "cuda" in device:
        torch.cuda.empty_cache()

print("\n All files processed successfully!")