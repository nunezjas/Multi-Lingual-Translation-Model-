# --------------------------
# HPC-safe thread limits
# --------------------------
import os
import torch

os.environ["OMP_NUM_THREADS"] = "1"      # OpenMP
os.environ["MKL_NUM_THREADS"] = "1"      # MKL
os.environ["OPENBLAS_NUM_THREADS"] = "1" # OpenBLAS
torch.set_num_threads(1)

# --------------------------
# Import libraries AFTER thread limits
# --------------------------
import torchaudio
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import glob

# --------------------------
# Load Whisper Tiny model and processor
# --------------------------
processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# Forced decoder for Haitian Creole → English translation
forced_decoder_ids = processor.get_decoder_prompt_ids(language="haitian creole", task="translate")

# --------------------------
# Folders
# --------------------------
audio_folder = "/home/hpc/creole-audio"
output_folder = "/home/hpc/creole-whispertiny"
os.makedirs(output_folder, exist_ok=True)

# --------------------------
# Get all audio files
# --------------------------
audio_files = glob.glob(os.path.join(audio_folder, "*.wav")) + glob.glob(os.path.join(audio_folder, "*.mp3"))
audio_files.sort()

# --------------------------
# Start from a specific file
# --------------------------
start_file = "BIFW_3i01.wav"
start_index = 0
for i, f in enumerate(audio_files):
    if os.path.basename(f) == start_file:
        start_index = i
        break

audio_files = audio_files[start_index:]

print(f"Starting from file: {start_file}")
print(f"Total files to process: {len(audio_files)}")

# --------------------------
# Process each audio file
# --------------------------
for file_path in audio_files:
    print(f"\nProcessing: {file_path}")

    # Load audio
    waveform, sample_rate = torchaudio.load(file_path)

    # Resample to 16kHz if needed
    if sample_rate != 16000:
        waveform = torchaudio.transforms.Resample(sample_rate, 16000)(waveform)
        sample_rate = 16000

    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # --------------------------
    # Haitian Creole transcription
    # --------------------------
    input_features = processor(waveform[0].numpy(), sampling_rate=sample_rate, return_tensors="pt").input_features.to(device)
    predicted_ids_creole = model.generate(input_features)
    creole_text = processor.batch_decode(predicted_ids_creole, skip_special_tokens=True)[0]

    # --------------------------
    # English translation
    # --------------------------
    predicted_ids_eng = model.generate(input_features, forced_decoder_ids=forced_decoder_ids)
    english_text = processor.batch_decode(predicted_ids_eng, skip_special_tokens=True)[0]

    # --------------------------
    # Save both Creole + English
    # --------------------------
    base_name = os.path.basename(file_path)
    txt_file = os.path.join(output_folder, f"{os.path.splitext(base_name)[0]}.txt")
    with open(txt_file, "w", encoding="utf-8") as f:
        f.write(f"Haitian Creole Transcription:\n{creole_text}\n\nEnglish Translation:\n{english_text}")

    print(f"Saved transcription + translation to: {txt_file}")

print("\nAll remaining audio files have been processed!")
