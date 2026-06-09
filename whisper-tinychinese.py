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

# Forced decoder for Chinese → English translation
forced_decoder_ids = processor.get_decoder_prompt_ids(
    language="chinese",
    task="translate"
)

# --------------------------
# Folders
# --------------------------
audio_folder = "/home/hpc/chinese_audio"
output_folder = "/home/hpc/chinese-tiny"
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
start_file = "38_5890_20170917220218.wav"   # ← CHANGE IF NEEDED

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
    print(f"\nProcessing: {file_path}")

    # Load audio
    waveform, sample_rate = torchaudio.load(file_path)

    # Resample → 16 kHz
    if sample_rate != 16000:
        waveform = torchaudio.transforms.Resample(sample_rate, 16000)(waveform)
        sample_rate = 16000

    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Convert to model inputs
    input_features = processor(
        waveform[0].numpy(),
        sampling_rate=sample_rate,
        return_tensors="pt"
    ).input_features.to(device)

    # --------------------------
    # Chinese transcription
    # --------------------------
    predicted_ids = model.generate(input_features)
    chinese_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

    # --------------------------
    # English translation
    # --------------------------
    predicted_ids_eng = model.generate(
        input_features,
        forced_decoder_ids=forced_decoder_ids
    )
    english_text = processor.batch_decode(predicted_ids_eng, skip_special_tokens=True)[0]

    # --------------------------
    # Save outputs
    # --------------------------
    base = os.path.basename(file_path)
    txt_out = os.path.join(output_folder, f"{os.path.splitext(base)[0]}.txt")

    with open(txt_out, "w", encoding="utf-8") as f:
        f.write(
            f"Chinese Transcription:\n{chinese_text}\n\nEnglish Translation:\n{english_text}"
        )

    print(f"✅ Saved → {txt_out}")

print("\n✅ DONE — All remaining audio files processed!")
