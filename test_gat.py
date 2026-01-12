
import sys
import warnings

def test_imports():
    print("Testing imports...")
    
    # 1. sklearn
    try:
        import sklearn
        print(f"sklearn available: {sklearn.__version__}")
    except ImportError as e:
        print(f"sklearn import failed: {e}")

    # 2. torch
    try:
        import torch
        print(f"torch available: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
    except ImportError as e:
        print(f"torch import failed: {e}")

    # 3. torch_geometric
    try:
        import torch_geometric
        print(f"torch_geometric available: {torch_geometric.__version__}")
    except ImportError as e:
        print(f"torch_geometric import failed: {e}")

    # 4. Local module
    sys.path.append('.')
    try:
        from src.anomaly import SpatioTemporalAnomalyDetector, GAT_AVAILABLE
        print(f"SpatioTemporalAnomalyDetector imported. GAT_AVAILABLE={GAT_AVAILABLE}")
        if not GAT_AVAILABLE:
            print("GAT is NOT available in the module (imports check inside module failed).")
    except ImportError as e:
        print(f"src.anomaly import failed: {e}")

if __name__ == "__main__":
    test_imports()
