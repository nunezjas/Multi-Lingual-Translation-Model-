import os
import torch
import pandas as pd
from transformers import pipeline
from tqdm import tqdm

# ---------------------------------------------------------
# 1. HPC STABILITY & ENVIRONMENT SETUP
# ---------------------------------------------------------
# Limit threads to prevent CPU over-allocation on shared nodes
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

# Ensure FFmpeg is in path for audio processing
os.environ["PATH"] = "/home/hpc/ffmpeg-7.0.2-amd64-static:" + os.environ["PATH"]

# ---------------------------------------------------------
# 2. CONFIGURATION
# ---------------------------------------------------------
audio_folder = "/home/hpc/audio_spanish"
output_folder = "/home/hpc/spanish-medium"
output_excel = os.path.join(output_folder, "spanish_results_final.xlsx")

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# ---------------------------------------------------------
# 3. LOAD MODELS
# ---------------------------------------------------------
device = 0 if torch.cuda.is_available() else -1

print(f"🚀 Using device: {'GPU' if device == 0 else 'CPU'}")

print("Loading Spanish ASR model (Wav2Vec2)...")
asr_pipe = pipeline(
    "automatic-speech-recognition",
    model="jonatasgrosman/wav2vec2-large-xlsr-53-spanish",
    device=device
)

print("Loading Translation model (NLLB-200)...")
# Note: Using the specific language-to-language task format to avoid KeyError
translator = pipeline(
    "translation_spa_Latn_to_eng_Latn", 
    model="facebook/nllb-200-distilled-600M",
    device=device
)
print("✅ Models loaded successfully.\n")

# ---------------------------------------------------------
# 4. PROCESSING LOOP
# ---------------------------------------------------------
all_results = []
audio_files = sorted([f for f in os.listdir(audio_folder) if f.lower().endswith(".wav")])

print(f"📂 Found {len(audio_files)} files. Starting processing...")



for filename in tqdm(audio_files, desc="Processing Audio"):
    audio_path = os.path.join(audio_folder, filename)
    
    try:
        # Step 1: Speech to Text (Spanish)
        # Using raw CTC if kenlm is missing (still very accurate)
        asr_result = asr_pipe(audio_path)
        es_text = asr_result["text"]

        # Step 2: Translation (Spanish -> English)
        translation_result = translator(es_text)
        en_text = translation_result[0]['translation_text']

        # Step 3: Individual Backup (Save as TXT)
        base_name = os.path.splitext(filename)[0]
        txt_path = os.path.join(output_folder, f"{base_name}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"Spanish: {es_text}\nEnglish: {en_text}")

        # Step 4: Add to Master List
        all_results.append({
            "File Name": filename,
            "Spanish Transcription": es_text,
            "English Translation": en_text
        })

    except Exception as e:
        print(f"\n⚠️ Error processing {filename}: {e}")

# ---------------------------------------------------------
# 5. SAVE CONSOLIDATED RESULTS
# ---------------------------------------------------------
if all_results:
    print(f"\n📊 Creating Excel sheet at {output_excel}...")
    df = pd.DataFrame(all_results)
    
    # Using openpyxl for Excel writing
    try:
        df.to_excel(output_excel, index=False, engine='openpyxl')
        print(f"✨ Success! Processed {len(all_results)} files.")
    except ImportError:
        print("❌ Error: openpyxl not found. Saving as CSV instead.")
        df.to_csv(output_excel.replace(".xlsx", ".csv"), index=False)
else:
    print("❌ No files were successfully processed.")