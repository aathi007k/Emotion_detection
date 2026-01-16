import os
import numpy as np
import librosa
import tensorflow as tf
import joblib

BASE_DIR = r"C:\Users\Lalith\Desktop\vscode_project\emotion_detection"

MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_cnn.h5")
ENCODER_PATH = os.path.join(BASE_DIR, "models", "label_encoder.pkl")
TEST_AUDIO = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "RAVDESS",
    "Actor_19",
    "03-01-01-01-01-01-19.wav"
)


model = tf.keras.models.load_model(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

def extract_features(file_path):
    audio, sr = librosa.load(file_path, duration=3, offset=0.5)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc = np.mean(mfcc.T, axis=0)
    return mfcc

if not os.path.exists(TEST_AUDIO):
    print("❌ Test audio file not found:", TEST_AUDIO)
    exit()

features = extract_features(TEST_AUDIO)
features = features.reshape(1, features.shape[0], 1)

prediction = model.predict(features)
predicted_index = np.argmax(prediction)
predicted_emotion = label_encoder.inverse_transform([predicted_index])[0]

print("🎤 Predicted Emotion:", predicted_emotion)
