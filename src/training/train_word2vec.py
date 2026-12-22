import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from train_models import train_all_models

if __name__ == "__main__":
    train_all_models()
