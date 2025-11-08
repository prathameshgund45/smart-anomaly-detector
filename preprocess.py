import numpy as np
import librosa
import glob
import os
from tqdm import tqdm # A handy progress bar

# --- 1. Define Constants ---

# Path to your unzipped data (no trailing slash)
DATA_DIR = "DCASE2020_dev_data"

# Audio processing parameters (DCASE baseline)
SAMPLE_RATE = 16000
N_FFT = 1024       # Window size for STFT
HOP_LENGTH = 512   # Hop length (overlap)
N_MELS = 128       # Number of Mel bands

# Patch/Frame size (how we slice the "image")
PATCH_SIZE = 128 

# --- 2. Create the Processing Function ---

def audio_to_patches(file_path):
    """
    Loads an audio file, converts it to a log-Mel spectrogram,
    and slices it into fixed-size patches.
    """
    patches = []
    
    try:
        # Load audio file
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
        
        # 1. Convert to Mel Spectrogram
        mel_spec = librosa.feature.melspectrogram(y=y, 
                                                  sr=sr, 
                                                  n_fft=N_FFT, 
                                                  hop_length=HOP_LENGTH, 
                                                  n_mels=N_MELS)
        
        # 2. Convert to Log-Mel Spectrogram (decibels)
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        # 3. Slice into patches
        num_frames = log_mel_spec.shape[1]
        
        # Iterate over the spectrogram and create patches
        for i in range(0, num_frames - PATCH_SIZE + 1, PATCH_SIZE):
            patch = log_mel_spec[:, i:i + PATCH_SIZE]
            patches.append(patch)
            
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        
    return patches

# --- 3. Main Preprocessing Script ---

def process_machine_type(machine_type="slider"):
    """
    Processes all 'normal' training files for a given machine type.
    """
    print(f"--- Starting preprocessing for machine: {machine_type} ---")
    
    # This part is different for ToyCar/ToyConveyor, but fine for now
    if machine_type in ["ToyCar", "ToyConveyor"]:
         machine_folder_name = f"dev_data_{machine_type}"
    else:
         machine_folder_name = f"dev_data_{machine_type}"


    # Get a list of all 'normal' training files for this machine
    # --- THIS IS THE FIX ---
    # We add 'machine_type' again because the path is /dev_data_slider/slider/train
    search_path = os.path.join(DATA_DIR, machine_folder_name, machine_type, "train", "normal_*.wav")
    # --- END FIX ---
    
    train_files = glob.glob(search_path)
    
    if not train_files:
        print(f"Error: No training files found for {machine_type}.")
        print(f"Searched in: {search_path}") # This line will now print the *correct* path
        return

    all_patches = []
    
    # Use tqdm for a nice progress bar
    for file_path in tqdm(train_files, desc=f"Processing {machine_type} files"):
        patches = audio_to_patches(file_path)
        all_patches.extend(patches) # Add all patches from this file

    # Convert the list of patches into a single NumPy array
    patch_array = np.array(all_patches)
    
    # Add a "channel" dimension for the (like a grayscale image)
    patch_array = patch_array[..., np.newaxis]

    # Save the processed data to a file
    output_filename = f"{machine_type}_train_patches.npy"
    np.save(output_filename, patch_array)
    
    print(f"--- Finished preprocessing for {machine_type} ---")
    print(f"Total patches created: {len(patch_array)}")
    print(f"Data saved to: {output_filename}")


# --- 4. Run the script ---
if __name__ == "__main__":
    # We'll start with 'slider' as it's a good one
    process_machine_type(machine_type="slider")