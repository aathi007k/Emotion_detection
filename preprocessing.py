import os
import numpy as np
import librosa

DATA_RAW_PATH = r"C:\Users\Lalith\Desktop\vscode_project\emotion_detection\data\raw\RAVDESS" 
DATA_PROCESSED_PATH = r"C:\Users\Lalith\Desktop\vscode_project\emotion_detection\data\processed"
N_MFCC = 40                               


EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

def extract_mfcc(file_path, n_mfcc=N_MFCC):
    """
    Load an audio file and extract mean MFCC features
    """
    signal, sr = librosa.load(file_path, sr=None)  
    mfccs = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc)
    mfccs = np.mean(mfccs.T, axis=0)  
    return mfccs

def preprocess_dataset():
    X = []
    y = []

    print("Starting preprocessing...")

    for actor in os.listdir(DATA_RAW_PATH):
        actor_path = os.path.join(DATA_RAW_PATH, actor)
        if not os.path.isdir(actor_path):
            continue

        for file in os.listdir(actor_path):
            if file.endswith(".wav"):
                file_path = os.path.join(actor_path, file)
                try:
                    # Extract MFCC features
                    mfccs = extract_mfcc(file_path)
                    X.append(mfccs)

                    # Extract emotion label from filename
                    emotion_code = file.split("-")[2]
                    y.append(EMOTION_MAP[emotion_code])
                except Exception as e:
                    print(f"Error processing {file_path}: {e}")

    X = np.array(X)
    y = np.array(y)

    os.makedirs(DATA_PROCESSED_PATH, exist_ok=True)

    np.save(os.path.join(DATA_PROCESSED_PATH, "X_features.npy"), X)
    np.save(os.path.join(DATA_PROCESSED_PATH, "y_labels.npy"), y)

    print(f"Preprocessing done! {X.shape[0]} samples, each with {X.shape[1]} features.")
    return X, y

if __name__ == "__main__":
    preprocess_dataset()
