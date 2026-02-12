# src/verify_imports.py

def verify_modules():
    import stable_baselines3
    import gymnasium
    import pandas as pd
    import numpy as np
    
    # Successful imports mean the packages are found!
    print("--------------------------------------------------")
    print("✅ All core RL and Data modules loaded successfully!")
    print(f"📦 stable-baselines3 version: {stable_baselines3.__version__}")
    print(f"📦 gymnasium version: {gymnasium.__version__}")
    print(f"📦 pandas version: {pd.__version__}")
    print(f"📦 numpy version: {np.__version__}")
    print("--------------------------------------------------")
    
    # Check for PyTorch, which is a dependency for stable-baselines3
    try:
        import torch
        print(f"✅ PyTorch (RL backend) version: {torch.__version__}")
    except ImportError:
        print("❌ PyTorch not found. stable-baselines3 will not work!")
        
if __name__ == "__main__":
    verify_modules()