import os
import json
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw
import soundfile as sf
import argparse

# ======================================
# make_report_figures.py
# Generates waveform, MFCC, spectrogram, and DTW alignment graphs
# ======================================

parser = argparse.ArgumentParser()
parser.add_argument("--syn", required=True, help="Path to synthesized audio file")
parser.add_argument("--gt", required=True, help="Path to ground truth audio file")
parser.add_argument("--outdir", required=True, help="Output folder for saving graphs")
args = parser.parse_args()

os.makedirs(args.outdir, exist_ok=True)

# === 1. Load audio files ===
print("🎧 Loading audio files...")
syn, sr = librosa.load(args.syn, sr=None)
gt, _ = librosa.load(args.gt, sr=sr)

# === 2. Waveform Comparison ===
plt.figure(figsize=(10, 4))
plt.plot(np.linspace(0, len(gt) / sr, len(gt)), gt, alpha=0.6, label="Ground Truth")
plt.plot(np.linspace(0, len(syn) / sr, len(syn)), syn, alpha=0.6, label="Synthesized")
plt.title("Waveform Comparison")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(args.outdir, "waveform_comparison.png"))
plt.close()

# === 3. Spectrogram Comparison ===
print("🎨 Generating Mel-Spectrograms...")
gt_mel = librosa.power_to_db(librosa.feature.melspectrogram(y=gt, sr=sr), ref=np.max)
syn_mel = librosa.power_to_db(librosa.feature.melspectrogram(y=syn, sr=sr), ref=np.max)

# Trim to same length
min_frames = min(gt_mel.shape[1], syn_mel.shape[1])
gt_mel = gt_mel[:, :min_frames]
syn_mel = syn_mel[:, :min_frames]

plt.figure(figsize=(10, 4))
librosa.display.specshow(gt_mel, sr=sr, x_axis="time", y_axis="mel", cmap="magma")
plt.title("Ground Truth Spectrogram")
plt.colorbar(format="%+2.0f dB")
plt.tight_layout()
plt.savefig(os.path.join(args.outdir, "gt_spectrogram.png"))
plt.close()

plt.figure(figsize=(10, 4))
librosa.display.specshow(syn_mel, sr=sr, x_axis="time", y_axis="mel", cmap="magma")
plt.title("Synthesized Spectrogram")
plt.colorbar(format="%+2.0f dB")
plt.tight_layout()
plt.savefig(os.path.join(args.outdir, "syn_spectrogram.png"))
plt.close()

# === 4. MFCC Comparison ===
print("🎼 Computing MFCCs...")
gt_mfcc = librosa.feature.mfcc(y=gt, sr=sr, n_mfcc=13)
syn_mfcc = librosa.feature.mfcc(y=syn, sr=sr, n_mfcc=13)

# Trim to same length
min_frames = min(gt_mfcc.shape[1], syn_mfcc.shape[1])
gt_mfcc = gt_mfcc[:, :min_frames]
syn_mfcc = syn_mfcc[:, :min_frames]

plt.figure(figsize=(10, 4))
librosa.display.specshow(gt_mfcc, x_axis="time", sr=sr, cmap="coolwarm")
plt.title("Ground Truth MFCC")
plt.colorbar()
plt.tight_layout()
plt.savefig(os.path.join(args.outdir, "gt_mfcc.png"))
plt.close()

plt.figure(figsize=(10, 4))
librosa.display.specshow(syn_mfcc, x_axis="time", sr=sr, cmap="coolwarm")
plt.title("Synthesized MFCC")
plt.colorbar()
plt.tight_layout()
plt.savefig(os.path.join(args.outdir, "syn_mfcc.png"))
plt.close()

# === 5. DTW Alignment ===
print("📈 Computing DTW alignment...")
distance, path = fastdtw(gt_mfcc.T, syn_mfcc.T, dist=euclidean)

plt.figure(figsize=(6, 6))
plt.plot([p[0] for p in path], [p[1] for p in path])
plt.title("DTW Alignment Path (MFCC)")
plt.xlabel("Ground Truth Frame")
plt.ylabel("Synthesized Frame")
plt.tight_layout()
plt.savefig(os.path.join(args.outdir, "dtw_alignment.png"))
plt.close()

# === 6. Metrics Summary ===
metrics = {
    "dtw_distance": float(distance),
    "mel_mean_difference": float(np.mean(np.abs(gt_mel - syn_mel))),
    "mfcc_mean_difference": float(np.mean(np.abs(gt_mfcc - syn_mfcc))),
}

with open(os.path.join(args.outdir, "analysis_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)

print(f"\n✅ Figures and metrics saved successfully to: {args.outdir}")
print(f"📊 Summary Metrics:\n{json.dumps(metrics, indent=4)}")
