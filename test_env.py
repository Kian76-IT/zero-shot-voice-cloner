
import torch
import torchaudio
import transformers
import librosa
import soundfile as sf
import TTS

print("=" * 45)
print("ZERO-SHOT VOICE CONVERSION")
print("ENVIRONMENT VERIFICATION")
print("=" * 45)

print("Python environment: OK")
print("PyTorch:", torch.__version__)
print("TorchAudio:", torchaudio.__version__)
print("Transformers:", transformers.__version__)
print("Librosa:", librosa.__version__)

print("\nCoqui TTS: IMPORT SUCCESS")

print("\nCUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA Runtime:", torch.version.cuda)
    print(
        "Available VRAM:",
        round(torch.cuda.mem_get_info()[0] / 1024**3, 2),
        "GB"
    )

    x = torch.randn(1024, 1024, device="cuda")
    y = torch.randn(1024, 1024, device="cuda")
    z = torch.matmul(x, y)

    print("GPU Computation:", z.device)
else:
    print("WARNING: CUDA is not available!")

print("\nEnvironment verification completed.")



