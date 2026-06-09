import os
import torch
from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer
from tqdm import tqdm

# --- HPC / Environment Optimization ---
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)
os.environ["PATH"] = "/home/hpc/ffmpeg-7.0.2-amd64-static:" + os.environ["PATH"]

# --- Configuration ---
audio_folder = "/home/hpc/audio_creole"
output_folder = "/home/hpc/creole-turbo"
os.makedirs(output_folder, exist_ok=True)

device = "cuda:0" if torch.cuda.is_available() else "cpu"
current_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# --- 1. Load Whisper Turbo ---
print("🚀 Loading Whisper Large-v3-Turbo...")
asr_pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-large-v3-turbo",
    dtype=current_dtype,
    device=device,
    model_kwargs={"low_cpu_mem_usage": True, "use_safetensors": True},
    chunk_length_s=30,
)

# --- 2. Load NLLB Translation (Direct Model Loading) ---
print("🌍 Loading NLLB-200 Translation Model & Tokenizer...")
model_name = "facebook/nllb-200-distilled-600M"

# Fixed the typo here: from_pretrained
translation_tokenizer = AutoTokenizer.from_pretrained(
    model_name, 
    src_lang="hat_Latn"
)
translation_model = AutoModelForSeq2SeqLM.from_pretrained(
    model_name, 
    torch_dtype=current_dtype,
    low_cpu_mem_usage=True
).to(device)

# --- Processing Logic ---
files = sorted([f for f in os.listdir(audio_folder) if f.lower().endswith(".wav")])
print(f"Found {len(files)} files. Starting processing...\n")

for filename in tqdm(files, desc="Processing Files"):
    base_name = os.path.splitext(filename)[0]
    output_path = os.path.join(output_folder, f"{base_name}.txt")

    if os.path.exists(output_path):
        continue

    audio_path = os.path.join(audio_folder, filename)
    
    try:
        # ASR Step
        asr_result = asr_pipe(
            audio_path, 
            generate_kwargs={"language": "haitian", "task": "transcribe"}
        )
        ht_text = asr_result["text"].strip()

        # Translation Step (Direct Inference)
        if ht_text:
            inputs = translation_tokenizer(ht_text, return_tensors="pt").to(device)
            
            # Generate translation using English (eng_Latn) as target
            translated_tokens = translation_model.generate(
                **inputs, 
                forced_bos_token_id=translation_tokenizer.convert_tokens_to_ids("eng_Latn"), 
                max_length=400
            )
            
            en_text = translation_tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
        else:
            en_text = "[No speech detected]"

        # Save Results
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"File: {filename}\n")
            f.write("-" * 30 + "\n")
            f.write(f"CREOLE:\n{ht_text}\n\n")
            f.write(f"ENGLISH:\n{en_text}\n")

    except Exception as e:
        print(f"\n❌ Error processing {filename}: {e}")
        
    if "cuda" in device:
        torch.cuda.empty_cache()

print("\n✅ All files processed successfully!")