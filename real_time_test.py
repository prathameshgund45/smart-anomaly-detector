import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import librosa
import sounddevice as sd
import time

# --- 1. Define Constants & Load Model ---

# --- Constants from preprocessing ---
SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
PATCH_SIZE = 128
RECORD_SECONDS = 5 # How long to record audio for

# --- (YOU MUST TUNE THIS) ---
# This is your anomaly threshold.
# You'll need to run the script quietly to find your "normal" score
# and then set this threshold just above that.
THRESHOLD = 0.005
# ------------------------------

# --- Files to load ---
MODEL_FILE = "slider_autoencoder.h5"
NORM_FILE = "slider_norm_values.npy"
MACHINE_TYPE = "slider"

print("Loading model and normalization data...")
model = load_model(MODEL_FILE, compile=False) 

norm_values = np.load(NORM_FILE, allow_pickle=True).item()
data_min = norm_values['min']
data_max = norm_values['max']
print("Model and data loaded.")

# --- 2. Define Audio Processing Function ---

def process_audio(audio_data, data_min, data_max):
    """
    Loads raw audio, processes it, normalizes it, and returns patches.
    This is a combination of the functions from test.py
    """
    patches = []
    
    try:
        # 1. Create Log-Mel Spectrogram
        mel_spec = librosa.feature.melspectrogram(y=audio_data, 
                                                  sr=SAMPLE_RATE, 
                                                  n_fft=N_FFT, 
                                                  hop_length=HOP_LENGTH, 
                                                  n_mels=N_MELS)
        
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        # 2. Normalize with loaded values
        log_mel_spec = (log_mel_spec - data_min) / (data_max - data_min)
        log_mel_spec = np.clip(log_mel_spec, 0.0, 1.0)
        
        # 3. Create Patches
        num_frames = log_mel_spec.shape[1]
        for i in range(0, num_frames - PATCH_SIZE + 1, PATCH_SIZE):
            patch = log_mel_spec[:, i:i + PATCH_SIZE]
            patches.append(patch)
            
    except Exception as e:
        print(f"Error processing audio: {e}")
        return np.array([]) # Return empty
        
    patch_array = np.array(patches)[..., np.newaxis]
    return patch_array

# --- 3. Define Anomaly Scoring Function ---

def get_anomaly_score(model, audio_patches):
    """
    Calculates the anomaly score for a set of patches.
    """
    if audio_patches.size == 0:
        print("Warning: No patches were created from this audio clip.")
        return 0 
    
    # Get model's reconstruction
    reconstructed_patches = model.predict(audio_patches, verbose=0)
    
    # Calculate Mean Squared Error (MSE) for each patch
    mse_per_patch = np.mean(np.square(audio_patches - reconstructed_patches), axis=(1, 2, 3))
    
    # The anomaly score for the clip is the average error
    file_anomaly_score = np.mean(mse_per_patch)
    
    return file_anomaly_score

# --- 4. Main Loop ---

print("\n--- Real-Time Anomaly Detection Started ---")
print(f"Listening for {RECORD_SECONDS} second clips...")
print("Press Ctrl+C to stop.")

try:
    while True:
        # 1. Record Audio
        print("\nRecording...")
        audio_data = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE), 
                            samplerate=SAMPLE_RATE, 
                            channels=1, 
                            dtype='float32')
        sd.wait() # Wait for recording to finish
        audio_data = audio_data.flatten() # Make it a 1D array
        
        # 2. Process Audio
        audio_patches = process_audio(audio_data, data_min, data_max)
        
        # 3. Get Score
        score = get_anomaly_score(model, audio_patches)
        
        # 4. Give Result
        print(f"Anomaly Score: {score:.6f}")
        
        if score > THRESHOLD:
            print("--- ANOMALY DETECTED! ---")
        else:
            print("--- Normal ---")
            
        time.sleep(0.5) # Short pause before next recording

except KeyboardInterrupt:
    print("\nStopping detection.")