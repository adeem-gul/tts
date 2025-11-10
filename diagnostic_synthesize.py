import os
import json
import torch
import numpy as np
from TTS.utils.synthesizer import Synthesizer

# === Paths ===
MODEL_PATH = os.path.join(
    "tts_output",
    "run-November-09-2025_09+45PM-0000000",  # ✅ updated to match your model folder
    "best_model.pth"
)
CONFIG_PATH = os.path.join(
    "tts_output",
    "run-November-09-2025_09+45PM-0000000",  # ✅ updated to match your model folder
    "config.json"
)

print("🧠 DIAGNOSTIC MODE — Checking model health...")

# === Check config first ===
with open(CONFIG_PATH, 'r') as f:
    config = json.load(f)
    print("\n📋 Config check:")
    print(f" - use_phonemes: {config.get('use_phonemes')}")
    print(f" - reduction rate (r): {config.get('r')}")

    # Safe character preview
    chars = config.get('characters', 'Not found')
    if isinstance(chars, list):
        print(f" - characters: {''.join(chars)[:100]}...")
    elif isinstance(chars, str):
        print(f" - characters: {chars[:100]}...")
    else:
        print(" - characters: Not found or invalid format")

# === Load model ===
print("\n🔊 Loading Tacotron2 / VITS checkpoint...")
synth = Synthesizer(MODEL_PATH, CONFIG_PATH, use_cuda=True)

# === Check if model is properly loaded ===
checkpoint = torch.load(MODEL_PATH, map_location='cpu')
print("\n📦 Checkpoint info:")
print(f" - Step: {checkpoint.get('step', 'N/A')}")
print(f" - Epoch: {checkpoint.get('epoch', 'N/A')}")

# === Test short inference ===
text = "System diagnostic test successful."
print(f"\n🗣️ Generating short test audio: {text}")

try:
    wav = synth.tts(text)
    wav = np.nan_to_num(wav)

    if np.max(np.abs(wav)) > 0:
        wav = wav / np.max(np.abs(wav))

    output_path = os.path.join(
        "tts_output",
        "run-November-09-2025_09+45PM-0000000",
        "diagnostic_output.wav"
    )
    synth.save_wav(wav, output_path)
    print(f"\n✅ Diagnostic audio generated successfully at: {output_path}")

except Exception as e:
    print(f"❌ Error during diagnostic synthesis: {e}")
