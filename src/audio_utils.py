import io

import librosa
import numpy as np
import soundfile as sf

def load_audio_bytes(audio_bytes, filename, sample_rate=22050, duration=5.0):
    """Decode audio, remove leading/trailing silence, and fit it to a fixed length."""
    if not audio_bytes:
        raise ValueError("The audio file is empty.")

    try:
        audio, original_sr = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float32",
            always_2d=True,
        )
        audio = audio.mean(axis=1)
    except Exception:

        
        audio, original_sr = librosa.load(
            io.BytesIO(audio_bytes),
            sr=None,
            mono=True,
        )

    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("The audio file contains no samples.")

    if original_sr != sample_rate:
        audio = librosa.resample(
            audio,
            orig_sr=original_sr,
            target_sr=sample_rate,
        )

    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    if np.max(np.abs(audio)) > 1e-6:
        trimmed_audio, _ = librosa.effects.trim(audio, top_db=30)
        if trimmed_audio.size > 0:
            audio = trimmed_audio

    target_length = int(sample_rate * duration)
    if target_length <= 0:
        raise ValueError("Duration and sample rate must be positive.")

    if len(audio) > target_length:
        squared = np.square(audio, dtype=np.float64)
        cumulative = np.concatenate(([0.0], np.cumsum(squared)))
        window_energy = cumulative[target_length:] - cumulative[:-target_length]
        start = int(np.argmax(window_energy))
        audio = audio[start:start + target_length]

    elif len(audio) < target_length:
        missing = target_length - len(audio)
        left_padding = missing // 2
        right_padding = missing - left_padding
        audio = np.pad(audio, (left_padding, right_padding), mode="constant")

    return audio.astype(np.float32), sample_rate


def audio_to_logmel(
    audio,
    sr,
    sample_rate=22050,
    duration=5.0,
    n_mels=64,
    n_fft=1024,
    hop_length=512,
):
    """Convert a waveform to a fixed-size normalized log-Mel spectrogram."""
    audio = np.asarray(audio, dtype=np.float32)

    if sr != sample_rate:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)

    target_length = int(sample_rate * duration)
    if len(audio) > target_length:
        audio = audio[:target_length]
    elif len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=2.0,
    )
    logmel = librosa.power_to_db(mel, ref=np.max)

    mean = float(logmel.mean())
    std = float(logmel.std()) + 1e-6
    return ((logmel - mean) / std).astype(np.float32)
