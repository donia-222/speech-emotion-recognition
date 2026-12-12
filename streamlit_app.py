
import io
import json
from pathlib import Path

import librosa
import numpy as np
import streamlit as st
import torch
import torch.nn as nn

from transformers import Wav2Vec2Processor, Wav2Vec2Model


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)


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
# WEBSITE STYLE
# ==========================================

st.html("""
<style>

:root {
    --bg: #f4f6f5;
    --card: #ffffff;
    --text: #244039;
    --muted: #71817c;
    --line: #dde5e2;
    --accent: #173f38;
    --soft: #eaf2ef;
    --bar: #548f7d;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

.stApp,
.stApp [data-testid="stMarkdownContainer"] {
    font-family: Inter, system-ui, -apple-system,
                 Segoe UI, Arial, sans-serif;
}

[data-testid="stHeader"] {
    background: var(--bg);
}

.block-container {
    max-width: 900px;
    padding-top: 4rem;
    padding-bottom: 2rem;
}

h1, h2, h3, p, label {
    color: var(--text);
}

[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label p {
    color: var(--text);
}


/* Back to project website button */

[data-testid="stLinkButton"] a {
    background: #ffffff !important;
    color: #173f38 !important;
    border: 1px solid #a5b7b0 !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    font-weight: 700 !important;
    padding: 8px 15px !important;
    text-decoration: none !important;
    min-height: 38px !important;
}

[data-testid="stLinkButton"] a p,
[data-testid="stLinkButton"] a span {
    color: #173f38 !important;
}

[data-testid="stLinkButton"] a:hover {
    background: #eaf2ef !important;
    border-color: #548f7d !important;
}


/* Compact header */

.hero {
    background: var(--accent);
    color: white;
    padding: 16px 20px;
    border-radius: 14px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 16px;
}

.hero-icon {
    font-size: 32px;
    color: #b7d5ca;
    flex-shrink: 0;
}

.hero h1 {
    color: white !important;
    font-size: 25px;
    font-weight: 750;
    line-height: 1.25;
    margin: 0 0 4px;
    padding: 0;
}

.hero p {
    color: #d0e2dc !important;
    font-size: 14px;
    margin: 0;
}


/* Section headings */

.section-heading {
    font-size: 21px;
    font-weight: 750;
    color: var(--accent);
    border-bottom: 1px solid var(--line);
    padding-bottom: 10px;
    margin-top: 10px;
    margin-bottom: 8px;
}

.section-description {
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 8px;
}


/* Recording tips */

.tips {
    background: var(--soft);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 15px 18px;
    margin: 4px 0 10px;
    color: var(--text);
    font-size: 14px;
    line-height: 1.6;
}

.tips h3 {
    font-size: 16px;
    font-weight: 750;
    margin: 0 0 6px;
    padding: 0;
    color: var(--accent);
}

.tips ul {
    margin: 6px 0 10px;
    padding-left: 20px;
}

.tips li {
    margin: 3px 0;
}

.tips .language {
    border-top: 1px solid #d1dfda;
    padding-top: 9px;
    margin: 0;
    font-size: 13px;
    color: var(--text);
}

.tips .optional {
    color: var(--muted);
    font-size: 13px;
}


/* Audio uploader */

[data-testid="stFileUploaderDropzone"] {
    background: var(--card);
    border: 1px dashed #a5b7b0;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stFileUploaderDropzone"] * {
    color: var(--text);
}

[data-testid="stFileUploaderDropzone"] button {
    background: var(--soft);
    border: 1px solid var(--line);
    border-radius: 8px;
}


/* Radio selection */

[data-testid="stRadio"] [role="radio"] {
    accent-color: #173f38;
}

[data-testid="stRadio"] label > div:first-child {
    border-color: #548f7d;
}

[data-testid="stRadio"] label[aria-checked="true"]
> div:first-child {
    background-color: #173f38;
}


/* Analyze button */

.stButton button {
    background: #173f38 !important;
    color: white !important;
    border: none !important;
    border-radius: 9px;
    min-height: 46px;
    font-weight: 700;
}

.stButton button p {
    color: white !important;
}

.stButton button:hover {
    background: #28594e !important;
}

.stButton button:disabled {
    background: #a5b7b0 !important;
    opacity: 0.7;
}


/* Predicted emotion */

.result {
    background: var(--soft);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 20px;
    margin: 6px 0 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
}

.result-left {
    display: flex;
    align-items: center;
    gap: 14px;
}

.result-emoji {
    font-size: 40px;
}

.result-label {
    color: var(--muted);
    font-size: 11px;
    letter-spacing: 0.08em;
    font-weight: 650;
}

.result-value {
    font-size: 28px;
    font-weight: 750;
    color: var(--accent);
    line-height: 1.3;
}

.confidence {
    text-align: right;
}

.confidence-value {
    font-size: 24px;
    font-weight: 750;
    color: var(--accent);
}

.confidence-label {
    font-size: 12px;
    color: var(--muted);
}


/* Emotion probability distribution */

.probability-card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 20px;
    margin-top: 4px;
}

.probability-title {
    font-size: 18px;
    font-weight: 750;
    color: var(--accent);
    margin-bottom: 18px;
}

.prob-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: var(--text);
    font-weight: 600;
    font-size: 14px;
    gap: 10px;
    margin-top: 14px;
}

.track {
    background: var(--line);
    height: 13px;
    border-radius: 5px;
    overflow: hidden;
    margin: 6px 0 14px;
}

.fill {
    background: var(--bar);
    height: 100%;
    border-radius: 5px;
}

.note {
    font-size: 12px;
    color: var(--muted);
    line-height: 1.5;
    margin-top: 18px;
}


/* Footer */

.footer {
    text-align: center;
    color: var(--muted);
    font-size: 12px;
    line-height: 1.7;
    margin-top: 25px;
    padding-top: 18px;
    border-top: 1px solid var(--line);
}


/* Mobile layout */

@media (max-width: 600px) {

    .hero {
        padding: 14px;
        gap: 12px;
    }

    .hero h1 {
        font-size: 20px;
    }

    .hero-icon {
        font-size: 26px;
    }

    .result-value {
        font-size: 24px;
    }

    .confidence-value {
        font-size: 21px;
    }

    .result {
        padding: 15px;
    }

    .probability-card {
        padding: 15px;
    }

}

</style>
""")


# ==========================================
# BACK TO PROJECT WEBSITE
# ==========================================

st.link_button(
    label="← Back to Project Website",
    url="https://donia-222.github.io/speech-emotion-recognition/",
    type="secondary"
)


# ==========================================
# COMPACT HEADER
# ==========================================

st.html("""
<div class="hero">
<div class="hero-icon">〰</div>
<div>
<h1>Speech Emotion Recognition</h1>
<p>Interactive Emotion Classifier</p>
</div>
</div>
""")


# ==========================================
# AUDIO INPUT
# ==========================================

st.html("""
<div class="section-heading">Audio Input</div>
<div class="section-description">
Upload an audio file or record your voice.
</div>
""")

mode = st.radio(
    "Input method",
    [
        "Record Audio",
        "Upload Audio"
    ],
    index=0,
    horizontal=True,
    label_visibility="collapsed"
)


# ==========================================
# RECORDING TIPS
# ==========================================

st.html("""
<div class="tips">
<h3>🎙️ Recording Tips</h3>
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
but accuracy may be lower for non-English speech,
as it was trained on English recordings.
</p>
</div>
""")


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
        # ANALYSIS RESULT
        # ==================================

        st.html("""
        <div class="section-heading">
        Analysis Result
        </div>
        """)

        st.html(f"""
        <div class="result">

        <div class="result-left">

        <div class="result-emoji">
        {EMOJI.get(top, "")}
        </div>

        <div>
        <div class="result-label">
        PREDICTED EMOTION
        </div>
        <div class="result-value">
        {top.title()}
        </div>
        </div>

        </div>

        <div class="confidence">
        <div class="confidence-value">
        {probs[top] * 100:.2f}%
        </div>
        <div class="confidence-label">
        Model Confidence
        </div>
        </div>

        </div>
        """)


        # ==================================
        # EMOTION PROBABILITIES
        # ==================================

        bars_html = ""

        for emotion, probability in probs.items():

            value = probability * 100

            bars_html += f"""
            <div class="prob-row">

            <span>
            {EMOJI.get(emotion, "")}
            {emotion.title()}
            </span>

            <span>
            {value:.2f}%
            </span>

            </div>

            <div class="track">
            <div class="fill"
            style="width:{value:.8f}%;">
            </div>
            </div>
            """

        st.html(f"""
        <div class="probability-card">

        <div class="probability-title">
        Emotion Probability Distribution
        </div>

        {bars_html}

        <div class="note">
        Probabilities represent model outputs,
        not measurements of a person's emotional state.
        </div>

        </div>
        """)

    except Exception as e:

        st.error(
            f"Analysis failed: {e}"
        )


# ==========================================
# FOOTER
# ==========================================

st.html("""
<div class="footer">
Electrical Engineering · Graduation Project 2026
<br>
Prince Sattam bin Abdulaziz University
</div>
""")
