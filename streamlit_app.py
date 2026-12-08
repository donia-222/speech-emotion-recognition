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

MODEL_NAME = "facebook/wav2vec2-base"
ROOT = Path(__file__).resolve().parent
device = torch.device("cpu")
torch.set_num_threads(2)
EMOJI = {"angry": "😠", "happy": "😄", "sad": "😢", "neutral": "😐"}

class EmotionClassifier(nn.Module):

    def __init__(
        self,
        input_dim,
        num_classes
    ):

        super(
            EmotionClassifier,
            self
        ).__init__()

        self.fc = nn.Sequential(

            nn.Linear(
                input_dim,
                256
            ),

            nn.BatchNorm1d(
                256
            ),

            nn.ReLU(),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                256,
                128
            ),

            nn.BatchNorm1d(
                128
            ),

            nn.ReLU(),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                128,
                num_classes
            )
        )


    def forward(
        self,
        x
    ):

        return self.fc(x)

def extract_wav2vec_features(file_path, processor, wav2vec_model):

    # Wav2Vec2 requires 16 kHz audio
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

        # Mean pooling across time
        feature_vector = torch.mean(
            hidden_states,
            dim=1
        ).squeeze().cpu().numpy()

    return feature_vector

def extract_engineered_features(file_path):

    # Same sampling rate used for the handcrafted features
    signal, sr = librosa.load(
        file_path,
        sr=22050
    )

    # ----------------------------
    # MFCC
    # ----------------------------

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=20
    )

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)


    # ----------------------------
    # STFT
    # Used for Chroma
    # ----------------------------

    stft = np.abs(
        librosa.stft(signal)
    )


    # ----------------------------
    # Chroma
    # ----------------------------

    chroma = librosa.feature.chroma_stft(
        S=stft,
        sr=sr
    )

    chroma_mean = np.mean(chroma, axis=1)
    chroma_std = np.std(chroma, axis=1)


    # ----------------------------
    # Mel Spectrogram
    # ----------------------------

    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sr
    )

    mel_mean = np.mean(mel, axis=1)
    mel_std = np.std(mel, axis=1)


    # ----------------------------
    # Spectral Contrast
    # ----------------------------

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


    # ----------------------------
    # Zero Crossing Rate
    # ----------------------------

    zcr = librosa.feature.zero_crossing_rate(
        signal
    )

    zcr_mean = np.mean(zcr, axis=1)
    zcr_std = np.std(zcr, axis=1)


    # Combine all engineered features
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

@st.cache_resource(show_spinner="جاري تحميل المودل...")
def load_models():
    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
    wav2vec_model = Wav2Vec2Model.from_pretrained(MODEL_NAME).to(device).eval()
    with np.load(ROOT / "scaler.npz") as data:
        mean, scale = data["mean"], data["scale"]
    classes = json.loads((ROOT / "classes.json").read_text())
    if mean.shape != (1104,) or scale.shape != (1104,):
        raise ValueError("Expected 1104 scaler features")
    clf = EmotionClassifier(1104, len(classes)).to(device)
    clf.load_state_dict(torch.load(ROOT / "emotion_classifier.pt", map_location=device, weights_only=True))
    clf.eval()
    return processor, wav2vec_model, mean, scale, classes, clf

def predict(audio_bytes):
    processor, wav2vec_model, mean, scale, classes, clf = load_models()
    wav_feat = extract_wav2vec_features(io.BytesIO(audio_bytes), processor, wav2vec_model)
    eng_feat = extract_engineered_features(io.BytesIO(audio_bytes))
    features = np.concatenate([wav_feat, eng_feat])
    features = (features - mean) / scale
    with torch.no_grad():
        x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)
        probs = torch.softmax(clf(x), dim=1).cpu().numpy()[0]
    return dict(zip(classes, probs.tolist()))

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️"
)

st.title("🎙️ Speech Emotion Recognition")

st.caption(
    "Facebook Wav2Vec2 + Engineering Features | "
    "Merged Dataset: angry, happy, sad, neutral"
)

# Upload and microphone tabs
tab_upload, tab_mic = st.tabs([
    "📁 رفع ملف",
    "🎤 تسجيل"
])

audio_bytes = None


# ==========================================
# UPLOAD AUDIO
# ==========================================

with tab_upload:

    uploaded = st.file_uploader(
        "ارفع مقطع صوتي",
        type=["wav", "mp3", "flac", "ogg", "m4a"]
    )

    if uploaded is not None:

        audio_bytes = uploaded.getvalue()

        st.audio(audio_bytes)


# ==========================================
# RECORD AUDIO
# ==========================================

with tab_mic:

    recorded = st.audio_input(
        "اضغط وسجّل صوتك"
    )

    if recorded is not None:

        audio_bytes = recorded.getvalue()


# ==========================================
# ANALYZE EMOTION
# ==========================================

if audio_bytes is not None:

    if st.button(
        "حلّل المشاعر",
        type="primary"
    ):

        try:

            with st.spinner("جاري التحليل..."):

                probs = predict(audio_bytes)

            # Get predicted emotion
            top = max(
                probs,
                key=probs.get
            )

            # Display result
            st.success(
                f"{EMOJI.get(top, '')} "
                f"المشاعر المتوقعة: **{top}** "
                f"({probs[top] * 100:.4f}%)"
            )

            st.table(pd.DataFrame({"Emotion": list(probs), "Probability": [f"{v * 100:.4f}%" for v in probs.values()]}))

            # Display emotion probabilities
            st.bar_chart(
                pd.Series(
                    probs,
                    name="الاحتمال"
                )
            )

        except Exception as e:

            st.error(
                f"صار خطأ: {e}"
            )
