from torch.utils.data import DataLoader
from pathlib import Path as p

import importlib
import torch

import matplotlib.pyplot as plt
import pandas as pd


import sys
project_root = "/hpc/group/mcadoolab/nr203/Nhooja_Projects/satellite-imagery"
if project_root not in sys.path:
    sys.path.insert(0, project_root)
    
from src.lake_model import LakeSegmenter
from scripts.GLID_data_builder import GLIDDataset

def prep_data(fname):
    