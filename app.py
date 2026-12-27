import io
import json
from pathlib import Path

import librosa
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from src.audio_utils import audio_to_logmel, load_audio_bytes
from src.model import AudioCNN

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "echosense_cnn.pt"

st.set_page_config(page_title="EchoSense", page_icon="🔊", layout="wide")

st.markdown("""
<style>
.main {background: #0b1220;}
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {padding: 1.4rem 1.6rem; border: 1px solid #263449; border-radius: 18px;
       background: linear-gradient(120deg,#17243a,#101827);}
.hero h1 {margin: 0; color: #f4f7fb; font-size: 2.35rem;}
.hero p {color: #b9c8dc; margin-bottom: 0;}
.small-note {color:#9fb0c6; font-size:.9rem;}
</style>
<div class="hero">
<h1>🔊 EchoSense</h1>
<p>Deep Learning Audio Recognition System</p>
<p class="small-note">Upload an audio file or record from your microphone to recognize its sound class.</p>
</div>
""", unsafe_allow_html=True)

def load_model():
    if not MODEL_PATH.exists():
        return None, "No trained model found. Train the model using the Training tab first."
    try:
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        model = AudioCNN(
            n_mels=config["n_mels"],
            n_classes=len(checkpoint["classes"])
        )
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        return (model, checkpoint), None
    except Exception as exc:
        return None, f"Could not load model: {exc}"

def predict(audio_bytes, filename):
    loaded, error = load_model()
    if error:
        return None, error
    model, checkpoint = loaded
    cfg = checkpoint["config"]
    try:
        waveform, sr = load_audio_bytes(audio_bytes, filename, cfg["sample_rate"], cfg["duration"])
        display_waveform, display_sr = librosa.load(
            io.BytesIO(audio_bytes), sr=cfg["sample_rate"], mono=True
        )
        feature = audio_to_logmel(
            waveform, sr, cfg["sample_rate"], cfg["duration"],
            cfg["n_mels"], cfg["n_fft"], cfg["hop_length"]
        )
        x = torch.tensor(feature, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            logits = model(x)
            probabilities = torch.softmax(logits, dim=1)[0].numpy()
        order = np.argsort(probabilities)[::-1]
        classes = checkpoint["classes"]
        results = [
            {"class": classes[int(i)], "confidence": float(probabilities[i])}
            for i in order[:min(5, len(classes))]
        ]
        return {"results": results, "waveform": display_waveform, "sample_rate": display_sr, "feature": feature}, None
    except Exception as exc:
        return None, f"Audio processing failed: {exc}"

tab_predict, tab_train, tab_about = st.tabs(["🎧 Recognize Audio", "🧠 Train Model", "ℹ️ About"])

with tab_predict:
    st.subheader("Analyze an audio clip")
    left, right = st.columns(2)
    with left:
        uploaded = st.file_uploader(
            "Upload audio", type=["wav", "mp3", "ogg", "flac", "m4a", "aiff"],
            help="Supported formats depend on your local FFmpeg/librosa installation."
        )
    with right:
        recorded = st.audio_input("Or record using your microphone")

    selected = recorded if recorded is not None else uploaded
    if selected is not None:
        audio_bytes = selected.getvalue()
        filename = getattr(selected, "name", "microphone_recording.wav")
        st.audio(audio_bytes)
        if st.button("Analyze Audio", type="primary", use_container_width=True):
            with st.spinner("Processing audio with the trained CNN..."):
                result, error = predict(audio_bytes, filename)
            if error:
                st.error(error)
            else:
                best = result["results"][0]
                st.success(f"Predicted class: **{best['class']}**")
                st.metric("Confidence", f"{best['confidence'] * 100:.2f}%")
                st.markdown("#### Top predictions")
                chart_data = {
                    item["class"]: item["confidence"] * 100
                    for item in result["results"]
                }
                st.bar_chart(chart_data, horizontal=True)
                waveform = result["waveform"]
                sample_rate = result["sample_rate"]
                duration = len(waveform) / sample_rate
                times = np.arange(len(waveform)) / sample_rate
                y_min = min(float(np.min(waveform)), -0.05)
                y_max = max(float(np.max(waveform)), 0.05)

                st.markdown("#### Audio waveform")
                fig, ax = plt.subplots(figsize=(12, 3))
                ax.fill_between(times, waveform, 0, color="#4C78A8", alpha=0.25)
                ax.plot(times, waveform, color="#333333", linewidth=0.55)
                ax.axhline(0, color="#777777", linewidth=0.7)
                ax.set_xlim(0, duration)
                ax.set_ylim(y_min, y_max)
                ax.set_xlabel("Time (seconds)")
                ax.set_ylabel("Amplitude")
                ax.set_title("Audio waveform")
                ax.grid(False)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)


                with st.expander("View Mel-Spectrogram"):
                    fig, ax = plt.subplots(figsize=(12, 4))
                    img = librosa.display.specshow(
                        result["feature"], sr= result["sample_rate"],
                        hop_length=512, x_axis="time", y_axis="mel", ax=ax
                    )
                    ax.set_title("Log Mel-Spectrogram")
                    fig.colorbar(img, ax=ax, format="%+2.0f dB")
                    st.pyplot(fig)
                    plt.close(fig)
    else:
        st.info("Upload an audio file or record a clip to begin.")

with tab_train:
    st.subheader("Train EchoSense with your dataset")
    st.write("Place audio files in one folder per class inside the `dataset` directory.")
    dataset_dir = BASE_DIR / "dataset"
    class_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith(".")])
    if class_dirs:
        rows = []
        for folder in class_dirs:
            count = sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in
                        {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aiff"})
            rows.append({"Class": folder.name, "Audio files": count})
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.warning("No class folders found yet. See the dataset instructions in README.md.")

    c1, c2, c3 = st.columns(3)
    with c1:
        epochs = st.number_input("Epochs", min_value=1, max_value=200, value=25)
    with c2:
        batch_size = st.number_input("Batch size", min_value=2, max_value=128, value=16)
    with c3:
        learning_rate = st.select_slider("Learning rate", options=[0.0001, 0.0003, 0.001, 0.003], value=0.001)

    if st.button("Start Training", type="primary", use_container_width=True):
        if len(class_dirs) < 2:
            st.error("You need at least two class folders to train a classifier.")
        else:
            status = st.empty()
            progress = st.progress(0)
            try:
                from src.train import train_model
                status.info("Preparing dataset and training the CNN...")
                history = train_model(
                    dataset_path=dataset_dir,
                    output_path=MODEL_PATH,
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    learning_rate=float(learning_rate),
                    progress_callback=lambda value, message: (progress.progress(value), status.info(message))
                )
                status.success(
                    f"Training finished. Best validation accuracy: "
                    f"{history['best_val_accuracy'] * 100:.2f}%"
                )
                st.line_chart({
                    "Training loss": history["train_loss"],
                    "Validation loss": history["val_loss"],
                    "Validation accuracy": history["val_accuracy"]
                })
                st.markdown("#### Final Test Set Evaluation")
                test_metrics = history["test_metrics"]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Test Accuracy", f"{test_metrics['test_accuracy'] * 100:.2f}%")
                m2.metric("Precision", f"{test_metrics['weighted_precision'] * 100:.2f}%")
                m3.metric("Recall", f"{test_metrics['weighted_recall'] * 100:.2f}%")
                m4.metric("F1-Score", f"{test_metrics['weighted_f1_score'] * 100:.2f}%")
                st.caption(
                    f"Independent test samples: {history['test_samples']}. "
                    "Detailed reports are saved in models/evaluation/."
                )
                report_path = MODEL_PATH.parent / "evaluation" / "classification_report.txt"
                matrix_path = MODEL_PATH.parent / "evaluation" / "confusion_matrix.png"
                if report_path.exists():
                    with st.expander("View detailed classification report"):
                        st.code(report_path.read_text(encoding="utf-8"))
                if matrix_path.exists():
                    st.image(str(matrix_path), caption="Test Confusion Matrix")
            except Exception as exc:
                status.error(f"Training failed: {exc}")

with tab_about:
    st.subheader("About the project")
    st.write("""
    EchoSense is an audio classification project built with a Convolutional Neural
    Network (CNN) trained from scratch. Audio is converted into log-Mel
    spectrograms, which are used as input features for the neural network.
    """)
    st.markdown("""
    **Important limitations**
    - The model can classify only the sound classes represented in its training dataset.
    - Confidence is a model score, not a guarantee that the prediction is correct.
    - For reliable results, use balanced, varied recordings for every class.
    - Human voice labels such as male/female/child are approximate acoustic dataset labels,
      not verified identity, gender, or age.
    """)
    st.caption("EchoSense • CNN Audio Classification • Built with PyTorch and Streamlit")
