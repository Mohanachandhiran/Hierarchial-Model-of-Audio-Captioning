import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import sys

# Default audio path - using one found in Downloads
AUDIO_PATH = r"c:\Users\mohan\Downloads\audio_1-100032-A-0.wav"

def analyze_audio(audio_path):
    if not os.path.exists(audio_path):
        print(f"Error: File {audio_path} not found.")
        return

    print(f"Loading audio from {audio_path}...")
    try:
        y, sr = librosa.load(audio_path, sr=16000)
    except Exception as e:
        print(f"Error loading audio: {e}")
        return

    # Plot waveform
    plt.figure(figsize=(10, 4))
    librosa.display.waveshow(y, sr=sr)
    plt.title("Audio Waveform")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.tight_layout()
    plt.savefig("waveform.png")
    print("Saved waveform.png")

    # Plot Log-Mel Spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', cmap='magma')
    plt.colorbar(format='%+2.0f dB')
    plt.title("Log-Mel Spectrogram")
    plt.tight_layout()
    plt.savefig("spectrogram.png")
    print("Saved spectrogram.png")

    # Mock Graph Construction (since TensorFlow is missing)
    print("TensorFlow/YAMNet not available on this Python version (3.14).")
    print("Simulating graph construction with mock embeddings...")
    
    # Generate mock embeddings based on spectrogram energy
    # (Just to demonstrate the graph construction logic)
    num_frames = S.shape[1]
    mock_embeddings = S.mean(axis=0).reshape(-1, 1) # Simple representation
    
    from sklearn.metrics.pairwise import cosine_similarity
    A = cosine_similarity(mock_embeddings)
    
    plt.figure(figsize=(6, 6))
    im = plt.imshow(A, aspect="auto", cmap="hot")
    plt.colorbar(im).set_label("Similarity", rotation=270, labelpad=15)
    plt.title("Mock Adjacency Graph (Cosine Similarity)")
    plt.savefig("adjacency_graph.png")
    print("Saved adjacency_graph.png")

    # Apply Top-K Mask
    def apply_topk(A, k=5):
        A_topk = np.zeros_like(A)
        for i in range(A.shape[0]):
            idx = np.argsort(A[i])[-k:]
            A_topk[i, idx] = A[i, idx]
        return A_topk

    A_topk = apply_topk(A, k=min(5, num_frames))
    plt.figure(figsize=(6, 6))
    plt.imshow(A_topk, aspect="auto", cmap="hot")
    plt.title("Mock Adjacency Graph (Top-K Mask)")
    plt.savefig("adjacency_graph_topk.png")
    print("Saved adjacency_graph_topk.png")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else AUDIO_PATH
    analyze_audio(path)
