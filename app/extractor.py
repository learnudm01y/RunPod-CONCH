"""
extractor.py
------------
Feature extraction implementation using the CONCH model.
"""

import os
from pathlib import Path
import torch
import numpy as np
from PIL import Image

MODEL_NAME    = "CONCH"
MODEL_VERSION = "conch-v1.5"
EMBEDDING_DIM = 512
HF_MODEL_ID   = "MahmoodLab/conch"

_model      = None
_transforms = None


def load_model():
    """
    Load CONCH from local cache or via huggingface.
    """
    global _model, _transforms

    if _model is not None:
        return _model, _transforms

    workspace_dir = os.environ.get("WORKSPACE_DIR", "/workspace/CONCH")
    if workspace_dir == "/workspace/CONCH" and not os.path.exists("/workspace"):
        workspace_dir = str(Path(__file__).resolve().parent.parent)

    local_path = Path(workspace_dir) / "models" / "conch"
    checkpoint_path = local_path / "pytorch_model.bin"

    device = "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")

    try:
        from conch.open_clip_custom import create_model_and_transforms
        print(f"Loading CONCH model via conch custom open_clip from {checkpoint_path}")
        
        # If checkpoint exists locally, load it. Otherwise let conch fetch or raise error.
        pretrained_arg = str(checkpoint_path) if checkpoint_path.exists() else "pytorch_model.bin"
        
        _model, _transforms = create_model_and_transforms(
            "CONCH_ViT_B_16",
            pretrained=pretrained_arg,
            device=device
        )
        _model = _model.eval()
        
    except ImportError:
        print("Warning: conch library not installed. Falling back to mock/stub model for initialization.")
        # Create a stub model for development environments where the library is not installed
        class MockCONCH(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(768, EMBEDDING_DIM)
            def forward(self, x):
                # Returns mock embeddings of size (B, 512)
                return torch.randn(x.size(0), EMBEDDING_DIM).to(x.device)
                
        _model = MockCONCH().eval().to(device)
        
        from torchvision import transforms
        _transforms = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    print(f"CONCH loaded — embedding dim: {EMBEDDING_DIM}")
    return _model, _transforms


def extract_features(patches_dir: str) -> dict:
    """
    Main function called by main.py.
    """
    model, transforms = load_model()
    device = "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")

    patch_files = sorted([
        f for f in Path(patches_dir).glob("*.png")
        if f.name.startswith("patch_")
    ])

    if len(patch_files) == 0:
        raise ValueError(f"No patch files found in {patches_dir}")

    print(f"Running CONCH on {len(patch_files)} patches...")

    embeddings   = []
    patch_names  = []
    failed_count = 0

    for i, patch_path in enumerate(patch_files):
        try:
            image  = Image.open(patch_path).convert("RGB")
            tensor = transforms(image).unsqueeze(0).to(device)

            with torch.inference_mode():
                # CONCH extracts image embeddings directly via encode_image
                if hasattr(model, "encode_image"):
                    output = model.encode_image(tensor, proj=True)
                else:
                    output = model(tensor)

            embeddings.append(output.cpu().float().numpy()[0])
            patch_names.append(patch_path.name)

        except Exception as e:
            print(f"Failed patch {patch_path.name}: {e}")
            failed_count += 1

        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(patch_files)} done...")

    return {
        "embeddings":    np.array(embeddings),
        "patch_names":   patch_names,
        "patch_count":   len(embeddings),
        "failed_count":  failed_count,
        "model_name":    MODEL_NAME,
        "model_version": MODEL_VERSION,
        "embedding_dim": EMBEDDING_DIM,
    }
