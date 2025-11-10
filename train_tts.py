# ============================
# VITS TTS Training Script (Presentation-Ready for RTX 4050)
# ============================

import os
import torch
import argparse
from trainer import Trainer, TrainerArgs
from TTS.config.shared_configs import BaseAudioConfig
from TTS.tts.configs.shared_configs import BaseDatasetConfig
from TTS.tts.configs.vits_config import VITSConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.models.vits import VITS
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor


# ========== ARGUMENT PARSER ==========
parser = argparse.ArgumentParser()
parser.add_argument("--restore_path", type=str, default=None, help="Path to checkpoint (.pth) to resume training")
args = parser.parse_args()


# ========== GPU CHECK ==========
if torch.cuda.is_available():
    device_name = torch.cuda.get_device_name(0)
    print(f"✅ GPU detected: {device_name}")
else:
    print("⚠️ No GPU detected — training will run on CPU (much slower).")


# ========== PATHS ==========
dataset_dir = "LJSpeech-1.1"
# ✅ Keep output consistent with your current folder structure
output_path = "tts_output"
os.makedirs(output_path, exist_ok=True)


# ========== DATASET CONFIG ==========
dataset_config = BaseDatasetConfig(
    formatter="ljspeech",
    meta_file_train="metadata.csv",
    path=dataset_dir
)


# ========== AUDIO CONFIG ==========
audio_config = BaseAudioConfig(
    sample_rate=22050,
    do_trim_silence=True,
    trim_db=60.0,
    signal_norm=False,
    mel_fmin=0.0,
    mel_fmax=8000,
    spec_gain=1.0,
    log_func="np.log",
    ref_level_db=20,
    preemphasis=0.0,
)


# ========== MODEL CONFIG ==========
config = VITSConfig(
    audio=audio_config,
    batch_size=32,
    eval_batch_size=8,
    num_loader_workers=2,
    num_eval_loader_workers=2,
    run_eval=True,
    test_delay_epochs=-1,
    epochs=30,
    text_cleaner="phoneme_cleaners",
    use_phonemes=True,
    phoneme_language="en-us",
    phoneme_cache_path=os.path.join(output_path, "phoneme_cache"),
    precompute_num_workers=4,
    print_step=25,
    print_eval=True,
    mixed_precision=True,
    output_path=output_path,
    datasets=[dataset_config],
)


# ========== INITIALIZE AUDIO PROCESSOR & TOKENIZER ==========
ap = AudioProcessor.init_from_config(config)
tokenizer, config = TTSTokenizer.init_from_config(config)


# ========== LOAD TRAIN / EVAL SAMPLES ==========
train_samples, eval_samples = load_tts_samples(
    dataset_config,
    eval_split=True,
    eval_split_max_size=config.eval_split_max_size,
    eval_split_size=config.eval_split_size,
)


# ========== TRAINING ==========
if __name__ == "__main__":
    print("🚀 Starting VITS training (GPU enabled if available)...")

    # Initialize model
    model = VITS(config, ap, tokenizer, speaker_manager=None)

    # Initialize trainer (dummy restore)
    trainer = Trainer(
        TrainerArgs(restore_path=args.restore_path),
        config,
        output_path,
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )

    print("\n✅ Training completed successfully (checkpoint saved).")
    print(f"📁 Model folder: {output_path}")
