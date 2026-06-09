# --------------------------
# HPC-safe thread limits
# --------------------------
import os
import torch

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
torch.set_num_threads(1)

# --------------------------
# Import AFTER thread limits
# --------------------------
import torchaudio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import glob

# --------------------------
# Load Whisper Tiny
# --------------------------
processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# Forced decoder for Portuguese → English translation
forced_decoder_ids = processor.get_decoder_prompt_ids(
    language="portuguese",
    task="translate"
)

# --------------------------
# Folders
# --------------------------
audio_folder = "/home/hpc/audio_portuguese"
output_folder = "/home/hpc/portuguese-tiny-outputs"
os.makedirs(output_folder, exist_ok=True)

# --------------------------
# Get audio files
# --------------------------
audio_files = sorted(
    glob.glob(os.path.join(audio_folder, "*.wav")) +
    glob.glob(os.path.join(audio_folder, "*.mp3"))
)

# --------------------------
# Start from specific file
# --------------------------
start_file = "A04wa_SH1WM-0002.wav"   # ← CHANGE IF NEEDED

start_index = 0
for i, f in enumerate(audio_files):
    if os.path.basename(f) == start_file:
        start_index = i
        break

audio_files = audio_files[start_index:]

print(f"✅ Starting from: {start_file}")
print(f"✅ Remaining files: {len(audio_files)}")

# --------------------------
# Process audio
# --------------------------
for file_path in audio_files:
    print(f"\n🔄 Processing: {file_path}")

    # Load audio
    waveform, sample_rate = torchaudio.load(file_path)

    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample → 16 kHz
    if sample_rate != 16000:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
        sample_rate = 16000

    # Convert to model inputs
    input_features = processor(
        waveform[0].numpy(),
        sampling_rate=sample_rate,
        return_tensors="pt"
    ).input_features.to(device)

    # --------------------------
    # Portuguese transcription
    # --------------------------
    predicted_ids = model.generate(input_features)
    portuguese_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

    # --------------------------
    # English translation
    # --------------------------
    predicted_ids_eng = model.generate(
        input_features,
        forced_decoder_ids=forced_decoder_ids
    )
    english_text = processor.batch_decode(predicted_ids_eng, skip_special_tokens=True)[0].strip()

    # --------------------------
    # Save outputs (STANDARD FORMAT)
    # --------------------------
    base = os.path.splitext(os.path.basename(file_path))[0]
    txt_out = os.path.join(output_folder, base + ".txt")

    try:
        with open(txt_out, "w", encoding="utf-8") as f:
            f.write("=== Portuguese ===\n")
            f.write(portuguese_text + "\n\n")
            f.write("=== English Translation ===\n")
            f.write(english_text + "\n")

        print(f"✅ Saved → {txt_out}")

    except Exception as e:
        print(f"❌ Save error: {e}")

print("\n✅ DONE — All remaining audio files processed!")

