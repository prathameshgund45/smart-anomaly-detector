import numpy as np
import tensorflow as tf
from tensorflow.keras import models, layers

# --- 1. Load Preprocessed Data ---
DATA_FILE = "slider_train_patches.npy"

print(f"Loading data from {DATA_FILE}...")
# Load the data we created in step 2
train_patches = np.load(DATA_FILE)

if train_patches.size == 0:
    print("Error: Data file is empty. Please run preprocess.py again.")
    exit()

print(f"Data loaded. Shape: {train_patches.shape}")

# --- 2. Normalize the Data ---
# Normalize pixel values from the spectrogram (0-255) to be between 0 and 1
# This helps the model train faster and more stably.
# We get min/max from the training data itself.
data_min = np.min(train_patches)
data_max = np.max(train_patches)

print(f"Normalizing data... Min: {data_min}, Max: {data_max}")
train_patches = (train_patches - data_min) / (data_max - data_min)

# --- 3. Define the Autoencoder Model ---

# Get the shape of our "images" (patches)
input_shape = train_patches.shape[1:] # (128, 128, 1)

def build_autoencoder(input_shape):
    # --- Encoder ---
    # This part compresses the image
    input_layer = layers.Input(shape=input_shape)
    
    # 128x128x1 -> 64x64x32
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_layer)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    
    # 64x64x32 -> 32x32x16
    x = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    
    # 32x32x16 -> 16x16x8
    x = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(x)
    encoded = layers.MaxPooling2D((2, 2), padding='same')(x) # Bottleneck
    
    # --- Decoder ---
    # This part tries to reconstruct the image
    
    # 16x16x8 -> 32x32x8
    x = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(encoded)
    x = layers.UpSampling2D((2, 2))(x)
    
    # 32x32x8 -> 64x64x16
    x = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    
    # 64x64x16 -> 128x128x32
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    
    # 128x128x32 -> 128x128x1 (back to original shape)
    decoded = layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)
    
    # Build the model
    autoencoder = models.Model(input_layer, decoded)
    return autoencoder

model = build_autoencoder(input_shape)
model.compile(optimizer='adam', loss='mse') # Use Mean Squared Error for loss

print("\n--- Model Summary ---")
model.summary()
print("---------------------\n")


# --- 4. Train the Model ---

print("--- Starting Model Training ---")
# We use train_patches as BOTH the input (x) and the target output (y)
# The model learns to make its output look exactly like its input.
model.fit(train_patches,  # Input
          train_patches,  # Target
          epochs=150,          # How many times to see the full dataset
          batch_size=64,      # How many patches to process at once
          shuffle=True)       # Shuffle the data each epoch

print("--- Training Complete ---")

# --- 5. Save the Trained Model ---
MODEL_SAVE_FILE = "slider_autoencoder.h5"
model.save(MODEL_SAVE_FILE)

# Also save the normalization values, we need them for testing!
norm_values = {'min': data_min, 'max': data_max}
np.save('slider_norm_values.npy', norm_values)

print(f"Model saved to {MODEL_SAVE_FILE}")
print(f"Normalization values saved to slider_norm_values.npy")