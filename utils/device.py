import torch
from typing import Literal

def get_device(device_type: Literal['cuda', 'cpu'] = 'cuda') -> torch.device:
    """
    Determines the appropriate device (CUDA or CPU) for model execution.

    Args:
        device_type: 'cuda' to use GPU if available, 'cpu' otherwise.

    Returns:
        The torch.device object to be used.
    """
    if device_type == 'cuda' and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✅ Using CUDA device: {torch.cuda.get_device_name(0)}")
        return device
    else:
        device = torch.device("cpu")
        print("⚠️ CUDA not available or device_type set to 'cpu'. Using CPU.")
        return device

if __name__ == '__main__':
    # Test device detection
    device = get_device('cuda')
    print(f"Device selected: {device}")
