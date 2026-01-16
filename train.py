import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dropout, Flatten, Dense, Input
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import LabelEncoder
import joblib

BASE_DIR = r"C:\Users\Lalith\Desktop\vscode_project\emotion_detection"

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")

X_TRAIN_PATH = os.path.join(DATA_DIR, "X_train.npy")
X_TEST_PATH  = os.path.join(DATA_DIR, "X_test.npy")
Y_TRAIN_PATH = os.path.join(DATA_DIR, "y_train.npy")
Y_TEST_PATH  = os.path.join(DATA_DIR, "y_test.npy")

MODEL_PATH = os.path.join(MODEL_DIR, "emotion_cnn.h5")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

print("Loading data...")

X_train = np.load(X_TRAIN_PATH, allow_pickle=True)
X_test  = np.load(X_TEST_PATH, allow_pickle=True)
y_train = np.load(Y_TRAIN_PATH, allow_pickle=True)
y_test  = np.load(Y_TEST_PATH, allow_pickle=True)

print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
print("Before reshape:", X_train.shape)

if len(X_train.shape) == 2:
    X_train = X_train[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

print("After reshape:", X_train.shape)

label_encoder = LabelEncoder()

y_train = label_encoder.fit_transform(y_train)
y_test = label_encoder.transform(y_test)

joblib.dump(label_encoder, ENCODER_PATH)
num_classes = len(label_encoder.classes_)

print("Classes:", label_encoder.classes_)

model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),

    Conv1D(64, 3, activation="relu"),
    MaxPooling1D(2),
    Dropout(0.3),

    Conv1D(128, 3, activation="relu"),
    MaxPooling1D(2),
    Dropout(0.3),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=32,
    validation_data=(X_test, y_test)
)

model.save(MODEL_PATH)

print("✅ Training completed successfully")
print("✅ Model saved at:", MODEL_PATH)
print("✅ Label encoder saved at:", ENCODER_PATH)
