import torch

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")   # Windows/Linux with NVIDIA GPU
    elif torch.backends.mps.is_available():
        return torch.device("mps")    # Mac (Apple Silicon)
    else:
        return torch.device("cpu")    # fallback

