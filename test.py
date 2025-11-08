import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import librosa
import glob
import os
import pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

# --- 1. Define Constants & Load Model ---

# --- Constants from preprocessing ---
SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
PATCH_SIZE = 128
DATA_DIR = "DCASE2020_dev_data" # No trailing slash

# --- Files to load ---
MODEL_FILE = "slider_autoencoder.h5"
NORM_FILE = "slider_norm_values.npy"
MACHINE_TYPE = "slider"

print(f"Loading model from {MODEL_FILE}...")
model = load_model(MODEL_FILE, compile=False) 

print(f"Loading normalization values from {NORM_FILE}...")
norm_values = np.load(NORM_FILE, allow_pickle=True).item()
data_min = norm_values['min']
data_max = norm_values['max']

# --- 2. Define Test Preprocessing Function ---

def audio_to_test_patches(file_path, data_min, data_max):
    """
    Loads a single test audio file, processes it, normalizes it
    using the *training* min/max, and returns its patches.
    """
    patches = []
    
    try:
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
        
        mel_spec = librosa.feature.melspectrogram(y=y, 
                                                  sr=sr, 
                                                  n_fft=N_FFT, 
                                                  hop_length=HOP_LENGTH, 
                                                  n_mels=N_MELS)
        
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        # --- NORMALIZATION ---
        log_mel_spec = (log_mel_spec - data_min) / (data_max - data_min)
        log_mel_spec = np.clip(log_mel_spec, 0.0, 1.0)
        
        # --- Patching ---
        num_frames = log_mel_spec.shape[1]
        for i in range(0, num_frames - PATCH_SIZE + 1, PATCH_SIZE):
            patch = log_mel_spec[:, i:i + PATCH_SIZE]
            patches.append(patch)
            
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        
    patch_array = np.array(patches)[..., np.newaxis]
    return patch_array

# --- 3. Define Anomaly Scoring Function ---

def get_anomaly_score(model, file_path, data_min, data_max):
    """
    Calculates the anomaly score for a single file.
    """
    test_patches = audio_to_test_patches(file_path, data_min, data_max)
    
    if test_patches.size == 0:
        return 0 
    
    reconstructed_patches = model.predict(test_patches, verbose=0)
    mse_per_patch = np.mean(np.square(test_patches - reconstructed_patches), axis=(1, 2, 3))
    file_anomaly_score = np.mean(mse_per_patch)
    
    return file_anomaly_score

# --- 4. Run Evaluation ---

print(f"--- Starting Evaluation for: {MACHINE_TYPE} ---")

# 1. Find all test files
machine_folder_name = f"dev_data_{MACHINE_TYPE}"
test_file_path = os.path.join(DATA_DIR, machine_folder_name, MACHINE_TYPE, "test")
test_files = glob.glob(os.path.join(test_file_path, "*.wav"))


# 2. Get scores and true labels from the file names
anomaly_scores = []
true_labels = []

for file_path in tqdm(test_files, desc="Calculating anomaly scores"):
    file_name = os.path.basename(file_path)
    
    # --- THIS IS THE FIX ---
    # Get the label from the file name
    if file_name.startswith("normal_"):
        true_labels.append(0) # 0 for normal
    elif file_name.startswith("anomaly_"):
        true_labels.append(1) # 1 for anomaly
    else:
        continue # Skip any weird files
    # --- END FIX ---

    # Get the model's score
    score = get_anomaly_score(model, file_path, data_min, data_max)
    anomaly_scores.append(score)

# 3. Calculate final AUC score
auc_score = roc_auc_score(true_labels, anomaly_scores)

print("\n--- Evaluation Complete ---")
print(f"Machine Type: {MACHINE_TYPE}")
print(f"Files Tested: {len(true_labels)}")
print(f"AUC Score: {auc_score:.4f}")
print("-----------------------------")