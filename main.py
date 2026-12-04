import os
import time
import torch
import numpy as np
from models.destripe_unet import DestripeUNet
from utils.dataset import MMapPlanetaryDataset

def create_dummy_gigapixel_file(filename, height, width):
    """Generates a raw binary file representing a 1.5GB image if none exists."""
    if not os.path.exists(filename):
        print(f"Creating planetary raw file ({height}x{width})...")
        shape = (height, width)
        data = np.random.randint(0, 4000, size=shape, dtype=np.uint16)
        data.tofile(filename)
        print("Gigapixel dataset created successfully.")

def main():
    RAW_PATH = "lroc_psr_image.raw"
    HEIGHT, WIDTH = 30000, 25000  # ~1.5 GB raw 16-bit payload
    TILE_SIZE = 512

    create_dummy_gigapixel_file(RAW_PATH, HEIGHT, WIDTH)

    # Initialize PyTorch device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Destripe-Net Ingestion on Device: {device}")

    # C++ Ingestion Stream Initialization
    dataset = MMapPlanetaryDataset(RAW_PATH, HEIGHT, WIDTH, TILE_SIZE)
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)

    # Initialize Model
    model = DestripeUNet().to(device)
    model.eval()

    start_time = time.time()
    processed_tiles = 0

    print("\n--- Starting Zero-Copy Stream Ingestion Process ---")
    with torch.no_grad():
        for batch_idx, tiles in enumerate(loader):
            tiles = tiles.to(device)
            destriped_out, predicted_noise = model(tiles)

            processed_tiles += tiles.size(0)
            if batch_idx % 20 == 0:
                print(f"Ingested & Destriped Batch {batch_idx}: Total Tiles Streamed = {processed_tiles}")

    elapsed = time.time() - start_time
    print(f"\nExecution Complete! Processed {processed_tiles} dynamic tiles in {elapsed:.2f} seconds without OOM failure.")

if __name__ == "__main__":
    main()