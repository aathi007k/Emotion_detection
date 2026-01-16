import os
import numpy as np
import tensorflow as tf
import joblib

BASE_DIR = r"C:\Users\Lalith\Desktop\vscode_project\emotion_detection"
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")

X_TEST_PATH = os.path.join(DATA_DIR, "X_test.npy")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.npy")
MODEL_PATH = os.path.join(MODEL_DIR, "emotion_cnn.h5")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

print("Loading test data...")
X_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH)

label_encoder = joblib.load(ENCODER_PATH)

if y_test.dtype.type is np.str_ or y_test.dtype == object:
    y_test = label_encoder.transform(y_test)

if len(X_test.shape) == 2:
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

loss, accuracy = model.evaluate(X_test, y_test, verbose=1)

print("\n✅ FINAL TEST ACCURACY:", round(accuracy * 100, 2), "%")
print("📉 TEST LOSS:", round(loss, 4))
