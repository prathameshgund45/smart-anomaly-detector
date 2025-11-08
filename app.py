import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import librosa
import sounddevice as sd
from flask import Flask, render_template
from flask_socketio import SocketIO
import threading
import time

# --- 1. App Setup ---
app = Flask(__name__)
socketio = SocketIO(app)

# --- 2. Model & Constants ---
SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
PATCH_SIZE = 128
RECORD_SECONDS = 3 # Shorter recording for a faster web response
THRESHOLD = 0.005  # (Tune this threshold just like before)

print("Loading model and normalization data...")
model = load_model("slider_autoencoder.h5", compile=False)
norm_values = np.load("slider_norm_values.npy", allow_pickle=True).item()
data_min = norm_values['min']
data_max = norm_values['max']
print("Model and data loaded.")

# --- 3. Audio Processing Functions (Same as before) ---
def process_audio(audio_data, data_min, data_max):
    patches = []
    try:
        mel_spec = librosa.feature.melspectrogram(y=audio_data, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        log_mel_spec = (log_mel_spec - data_min) / (data_max - data_min)
        log_mel_spec = np.clip(log_mel_spec, 0.0, 1.0)
        
        num_frames = log_mel_spec.shape[1]
        for i in range(0, num_frames - PATCH_SIZE + 1, PATCH_SIZE):
            patch = log_mel_spec[:, i:i + PATCH_SIZE]
            patches.append(patch)
    except Exception as e:
        print(f"Error processing audio: {e}")
        return np.array([])
    
    patch_array = np.array(patches)[..., np.newaxis]
    return patch_array

def get_anomaly_score(model, audio_patches):
    if audio_patches.size == 0:
        return 0
    reconstructed_patches = model.predict(audio_patches, verbose=0)
    mse_per_patch = np.mean(np.square(audio_patches - reconstructed_patches), axis=(1, 2, 3))
    file_anomaly_score = np.mean(mse_per_patch)
    return file_anomaly_score

# --- 4. Background Detection Thread ---
def detection_loop():
    """
    This function runs in a separate thread, constantly
    listening and emitting scores.
    """
    print("Background detection loop started.")
    while True:
        # 1. Record Audio
        audio_data = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
        sd.wait()
        audio_data = audio_data.flatten()
        
        # 2. Process Audio
        audio_patches = process_audio(audio_data, data_min, data_max)
        
        # 3. Get Score
        score = get_anomaly_score(model, audio_patches)
        status = "Normal"
        if score > THRESHOLD:
            status = "ANOMALY DETECTED!"
        
        # 4. Emit the result to the webpage
        print(f"Score: {score:.6f}, Status: {status}")
        socketio.emit('new_data', {'score': f"{score:.6f}", 'status': status})
        
        time.sleep(0.5) # Short pause

# --- 5. Flask Routes ---
@app.route('/')
def index():
    """Serves the index.html page."""
    return render_template('index.html')

@socketio.on('connect')
def handle_connect():
    """Handles a new client connection."""
    print('Client connected')

# --- 6. Start Server ---
if __name__ == '__main__':
    print("Starting background thread...")
    threading.Thread(target=detection_loop, daemon=True).start()
    
    print("Starting Flask server... Open http://127.0.0.1:5000 in your browser.")
    socketio.run(app, host='0.0.0.0', port=5000)