try:
    import matplotlib
    print("matplotlib installed")
except ImportError:
    print("matplotlib NOT installed")

try:
    import librosa
    print("librosa installed")
except ImportError:
    print("librosa NOT installed")

try:
    import tensorflow as tf
    print(f"tensorflow installed: {tf.__version__}")
except ImportError:
    print("tensorflow NOT installed")

try:
    import whisper
    print("whisper installed")
except ImportError:
    print("whisper NOT installed")
