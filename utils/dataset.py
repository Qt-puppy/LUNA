import torch
from torch.utils.data import Dataset
import luna_backend

class MMapPlanetaryDataset(Dataset):
    def __init__(self, filepath, img_height, img_width, tile_size=512):
        self.tile_size = tile_size
        self.engine = luna_backend.MMapEngine(filepath, img_height, img_width, 2)
        self.engine.open_file()

        self.rows = img_height // tile_size
        self.cols = img_width // tile_size

    def __len__(self):
        return self.rows * self.cols

    def __getitem__(self, idx):
        r = (idx // self.cols) * self.tile_size
        c = (idx % self.cols) * self.tile_size

        # Fetch Zero-Copy NumPy view directly mapped from C++
        tile_np = luna_backend.get_zero_copy_tile(self.engine, r, c, self.tile_size)

        # Convert to float PyTorch tensor & normalize
        tensor_tile = torch.from_numpy(tile_np.copy()).float().unsqueeze(0) / 65535.0
        return tensor_tile