import os
import numpy as np
from TTS.utils.synthesizer import Synthesizer

# === Paths to model and config ===
MODEL_PATH = os.path.join(
    "tts_output",
    "run-November-09-2025_09+45PM-0000000",  # ✅ updated folder name
    "best_model.pth"
)
CONFIG_PATH = os.path.join(
    "tts_output",
    "run-November-09-2025_09+45PM-0000000",  # ✅ updated folder name
    "config.json"
)

# === Load Synthesizer ===
print("🔊 Loading Tacotron2 / VITS checkpoint...")
synth = Synthesizer(MODEL_PATH, CONFIG_PATH, use_cuda=True)

# === Inference text ===
text = "Hello Adeem, Your VITS model is ready now Kanika Mam can give you full marks...Thank you Kanika Mam."

print(f"🗣️ Generating audio for: {text}")

# === Run inference safely ===
try:
    wav = synth.tts(text)
    wav = np.nan_to_num(wav)

    if np.max(np.abs(wav)) > 0:
        wav = wav / np.max(np.abs(wav))

    output_path = os.path.join(
        "tts_output",
        "run-November-09-2025_09+45PM-0000000",  
        "output_final.wav"
    )

    synth.save_wav(wav, output_path)

    print(f"\n✅ Audio generated successfully at: {output_path}")

except Exception as e:
    print(f"❌ Error during synthesis: {e}")
