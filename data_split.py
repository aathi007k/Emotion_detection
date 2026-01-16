import numpy as np
from sklearn.model_selection import train_test_split
import os

X_path = r'C:\Users\Lalith\Desktop\vscode_project\emotion_detection\data\processed\X_features.npy'
y_path = r'C:\Users\Lalith\Desktop\vscode_project\emotion_detection\data\processed\y_labels.npy'

X = np.load(X_path, allow_pickle=True)
y = np.load(y_path, allow_pickle=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

save_folder = r'C:\Users\Lalith\Desktop\vscode_project\emotion_detection\data\processed'
os.makedirs(save_folder, exist_ok=True)

np.save(os.path.join(save_folder, 'X_train.npy'), X_train)
np.save(os.path.join(save_folder, 'X_test.npy'), X_test)
np.save(os.path.join(save_folder, 'y_train.npy'), y_train)
np.save(os.path.join(save_folder, 'y_test.npy'), y_test)

print("Data split done!")
print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
