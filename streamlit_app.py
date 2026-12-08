
import io
import json
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

from transformers import Wav2Vec2Processor, Wav2Vec2Model


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "facebook/wav2vec2-base"

ROOT = Path(__file__).resolve().parent

device = torch.device("cpu")

torch.set_num_threads(2)

EMOJI = {
    "angry": "😠",
    "happy": "😊",
    "sad": "😢",
    "neutral": "😐"
}


# ==========================================
# EMOTION CLASSIFIER
# ==========================================

class EmotionClassifier(nn.Module):

    def __init__(self, input_dim, num_classes):

        super(EmotionClassifier, self).__init__()

        self.fc = nn.Sequential(

            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        return self.fc(x)


# ==========================================
# WAV2VEC2 FEATURE EXTRACTION
# ==========================================

def extract_wav2vec_features(
    file_path,
    processor,
    wav2vec_model
):

    signal, sr = librosa.load(
        file_path,
        sr=16000
    )

    input_values = processor(
        signal,
        sampling_rate=16000,
        return_tensors="pt"
    ).input_values.to(device)

    with torch.no_grad():

        outputs = wav2vec_model(input_values)

        hidden_states = outputs.last_hidden_state

        feature_vector = torch.mean(
            hidden_states,
            dim=1
        ).squeeze().cpu().numpy()

    return feature_vector


# ==========================================
# ENGINEERING FEATURE EXTRACTION
# ==========================================

def extract_engineered_features(file_path):

    signal, sr = librosa.load(
        file_path,
        sr=22050
    )

    # MFCC

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=20
    )

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    # STFT

    stft = np.abs(
        librosa.stft(signal)
    )

    # Chroma

    chroma = librosa.feature.chroma_stft(
        S=stft,
        sr=sr
    )

    chroma_mean = np.mean(chroma, axis=1)
    chroma_std = np.std(chroma, axis=1)

    # Mel Spectrogram

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sr
    )

    mel_mean = np.mean(mel, axis=1)
    mel_std = np.std(mel, axis=1)

    # Spectral Contrast

    spectral_contrast = librosa.feature.spectral_contrast(
        S=stft,
        sr=sr
    )

    spectral_contrast_mean = np.mean(
        spectral_contrast,
        axis=1
    )

    spectral_contrast_std = np.std(
        spectral_contrast,
        axis=1
    )

    # Zero-Crossing Rate

    zcr = librosa.feature.zero_crossing_rate(
        signal
    )

    zcr_mean = np.mean(zcr, axis=1)
    zcr_std = np.std(zcr, axis=1)

    # Combine engineering features

    engineered_features = np.hstack([

        mfcc_mean,
        mfcc_std,

        chroma_mean,
        chroma_std,

        mel_mean,
        mel_std,

        spectral_contrast_mean,
        spectral_contrast_std,

        zcr_mean,
        zcr_std

    ])

    return engineered_features


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource(show_spinner="Loading model...")
def load_models():

    processor = Wav2Vec2Processor.from_pretrained(
        MODEL_NAME
    )

    wav2vec_model = Wav2Vec2Model.from_pretrained(
        MODEL_NAME
    ).to(device).eval()

    with np.load(ROOT / "scaler.npz") as data:

        mean = data["mean"]
        scale = data["scale"]

    classes = json.loads(
        (ROOT / "classes.json").read_text()
    )

    if mean.shape != (1104,) or scale.shape != (1104,):

        raise ValueError(
            "Expected 1104 scaler features"
        )

    clf = EmotionClassifier(
        1104,
        len(classes)
    ).to(device)

    clf.load_state_dict(
        torch.load(
            ROOT / "emotion_classifier.pt",
            map_location=device,
            weights_only=True
        )
    )

    clf.eval()

    return (
        processor,
        wav2vec_model,
        mean,
        scale,
        classes,
        clf
    )


# ==========================================
# EMOTION PREDICTION
# ==========================================

def predict(audio_bytes):

    (
        processor,
        wav2vec_model,
        mean,
        scale,
        classes,
        clf

    ) = load_models()

    wav_feat = extract_wav2vec_features(
        io.BytesIO(audio_bytes),
        processor,
        wav2vec_model
    )

    eng_feat = extract_engineered_features(
        io.BytesIO(audio_bytes)
    )

    # Feature fusion

    features = np.concatenate([
        wav_feat,
        eng_feat
    ])

    # Feature standardization

    features = (features - mean) / scale

    with torch.no_grad():

        x = torch.tensor(
            features,
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        probs = torch.softmax(
            clf(x),
            dim=1
        ).cpu().numpy()[0]

    return dict(
        zip(classes, probs.tolist())
    )


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)


# ==========================================
# WEBSITE DESIGN
# ==========================================

st.markdown("""
<style>

.stApp,
.stApp [data-testid="stMarkdownContainer"] {
    font-family: Inter, system-ui, -apple-system,
                 Segoe UI, Arial, sans-serif;
}

.stApp {
    background: #f4f6f5;
    color: #173f38;
}

[data-testid="stHeader"] {
    background: #f4f6f5;
}

.block-container {
    max-width: 900px;
    padding-top: 3rem;
    padding-bottom: 2rem;
}

h1, h2, h3, p, label {
    color: #244039;
}

[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label p {
    color: #244039;
}


/* Back to website */

.back {
    display: inline-block;
    color: #173f38 !important;
    text-decoration: none;
    font-size: 14px;
    font-weight: 700;
    margin-bottom: 16px;
}

.back:hover {
    opacity: 0.75;
}


/* Compact header */

.hero {
    background: #173f38;
    color: white;
    padding: 16px 20px;
    border-radius: 14px;
    margin-bottom: 12px;
    text-align: left;
    display: flex;
    align-items: center;
    gap: 16px;
}

.hero-icon {
    font-size: 32px;
    color: #b7d5ca;
}

.hero h1 {
    color: white;
    font-size: 1.5rem;
    margin: 0 0 3px;
}

.hero p {
    color: #d0e2dc;
    margin: 0;
}


/* Recording tips */

.tips {
    background: #eaf2ef;
    border-radius: 12px;
    padding: 15px 18px;
    margin: 8px 0 16px;
    color: #244039;
    font-size: 14px;
}

.tips h3 {
    font-size: 16px;
    margin: 0 0 6px;
    color: #173f38;
}

.tips ul {
    margin: 6px 0 10px;
    padding-left: 20px;
}

.tips .language {
    border-top: 1px solid #dde5e2;
    padding-top: 9px;
    margin: 0;
}

.tips .optional {
    color: #71817c;
}


/* Audio uploader */

[data-testid="stFileUploaderDropzone"] {
    background: white;
    border: 1px dashed #a5b7b0;
    border-radius: 12px;
}

[data-testid="stFileUploaderDropzone"] * {
    color: #244039;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #eaf2ef;
    border: 1px solid #dde5e2;
}


/* Analyze button */

.stButton button {
    background: #173f38 !important;
    color: white !important;
    border: none;
    border-radius: 10px;
    min-height: 48px;
}

.stButton button p {
    color: white !important;
}


/* Prediction result */

.result {
    background: white;
    border: 1px solid #dde5e2;
    border-radius: 14px;
    padding: 22px;
    margin: 12px 0 24px;
}

.result-label {
    color: #71817c;
    font-size: 0.85rem;
    letter-spacing: 0.08em;
}

.result-value {
    font-size: 2rem;
    font-weight: 700;
    color: #173f38;
}


/* Emotion probability bars */

.prob-row {
    display: flex;
    justify-content: space-between;
    color: #173f38;
    font-weight: 600;
    margin-top: 14px;
}

.track {
    background: #dde5e2;
    height: 12px;
    border-radius: 8px;
    overflow: hidden;
    margin: 6px 0 12px;
}


/* Footer */

.footer {
    text-align: center;
    color: #71817c;
    font-size: 0.85rem;
    margin-top: 36px;
    padding-top: 18px;
    border-top: 1px solid #dde5e2;
}

</style>

<a class="back"
   href="https://donia-222.github.io/speech-emotion-recognition/">
   ← Back to Project Website
</a>

<div class="hero">

    <div class="hero-icon">
        〰
    </div>

    <div>
        <h1>Speech Emotion Recognition</h1>
        <p>Interactive Emotion Classifier</p>
    </div>

</div>

""", unsafe_allow_html=True)


# ==========================================
# AUDIO INPUT
# ==========================================

st.subheader("Audio Input")

st.write(
    "Upload an audio file or record your voice."
)

mode = st.radio(

    "Input method",

    [
        "Upload Audio",
        "Record Audio"
    ],

    horizontal=True

)


# ==========================================
# RECORDING TIPS
# ==========================================

st.markdown("""

<div class="tips">

    <h3>Recording Tips</h3>

    <div class="optional">
        Optional tips for better results:
    </div>

    <ul>

        <li>Record in a quiet environment.</li>

        <li>Speak clearly and naturally.</li>

        <li>Aim for a 3–6 second recording.</li>

    </ul>

    <p class="language">

        The model can process different languages,
        but accuracy may be lower for non-English
        speech, as it was trained on English recordings.

    </p>

</div>

""", unsafe_allow_html=True)


# ==========================================
# UPLOAD OR RECORD AUDIO
# ==========================================

audio_bytes = None

if mode == "Upload Audio":

    uploaded = st.file_uploader(

        "Upload an audio file",

        type=[
            "wav",
            "mp3",
            "flac",
            "ogg",
            "m4a"
        ]

    )

    if uploaded is not None:

        audio_bytes = uploaded.getvalue()

        st.audio(audio_bytes)

else:

    recorded = st.audio_input(
        "Record your voice"
    )

    if recorded is not None:

        audio_bytes = recorded.getvalue()


# ==========================================
# ANALYZE AUDIO
# ==========================================

if st.button(

    "Analyze Emotion",

    type="primary",

    use_container_width=True,

    disabled=audio_bytes is None

):

    try:

        with st.spinner("Analyzing audio..."):

            probs = predict(audio_bytes)

        top = max(
            probs,
            key=probs.get
        )


        # ==================================
        # PREDICTED EMOTION
        # ==================================

        st.subheader("Analysis Result")

        st.markdown(f"""

        <div class="result">

            <div class="result-label">
                PREDICTED EMOTION
            </div>

            <div class="result-value">

                {EMOJI.get(top, "")}
                {top.title()} · {probs[top]*100:.4f}%

            </div>

        </div>

        """, unsafe_allow_html=True)


        # ==================================
        # EMOTION PROBABILITIES
        # ==================================

        st.subheader(
            "Emotion Probability Distribution"
        )

        colors = {
            emotion: "#548f7d"
            for emotion in probs
        }

        for emotion, probability in probs.items():

            value = probability * 100

            st.markdown(f"""

            <div class="prob-row">

                <span>
                    {EMOJI.get(emotion, "")}
                    {emotion.title()}
                </span>

                <span>
                    {value:.4f}%
                </span>

            </div>

            <div class="track">

                <div style="
                    height:100%;
                    width:{value:.8f}%;
                    background:{colors.get(emotion, "#173f38")};
                    border-radius:8px;
                ">
                </div>

            </div>

            """, unsafe_allow_html=True)

        st.caption(

            "Probabilities represent model outputs, "
            "not measurements of a person's emotional state."

        )

    except Exception as e:

        st.error(
            f"Analysis failed: {e}"
        )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""

<div class="footer">

    Electrical Engineering · Graduation Project 2026

    <br>

    Prince Sattam bin Abdulaziz University

</div>

""", unsafe_allow_html=True)
