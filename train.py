import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

from models.destripe_unet import DestripeUNet
from models.zero_dce import ZERO_DCE
from utils.noise_injector import inject_pushbroom_noise
from utils.losses import ExposureControlLoss, IlluminationSmoothnessLoss, SpatialConsistencyLoss

class StandardGrayscaleDataset(Dataset):
    def __init__(self, image_dir, img_size=512):
        self.image_paths = glob.glob(os.path.join(image_dir, '*.[jp][pn]*')) # Matches .jpg, .jpeg, .png
        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {image_dir}. Add some normal images!")
            
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx])
        return self.transform(img)

def train():
    # Configuration
    DATA_DIR = "data/train_images"
    EPOCHS = 15          # Increased slightly for stable curve convergence
    BATCH_SIZE = 4
    LR = 1e-4

    os.makedirs(DATA_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    try:
        dataset = StandardGrayscaleDataset(DATA_DIR)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    except RuntimeError as e:
        print(e)
        return

    # Initialize models
    destripe_net = DestripeUNet().to(device)
    zero_dce = ZERO_DCE().to(device)
    destripe_net.train()
    zero_dce.train()

    # Optimizers
    opt_destripe = optim.Adam(destripe_net.parameters(), lr=LR)
    opt_dce = optim.Adam(zero_dce.parameters(), lr=LR)

    # Loss Functions
    mse_loss = nn.MSELoss()
    
    # CRITICAL FIX 1: Set exposure target to 0.15 to match dark lunar albedo
    spa_loss = SpatialConsistencyLoss().to(device)
    exp_loss = ExposureControlLoss(patch_size=16, target_exposure=0.35)
    tv_loss = IlluminationSmoothnessLoss()

    print(f"Starting training on {len(dataset)} images for {EPOCHS} epochs...")

    for epoch in range(EPOCHS):
        epoch_destripe_loss = 0
        epoch_dce_loss = 0

        for batch_idx, clean_imgs in enumerate(loader):
            clean_imgs = clean_imgs.to(device)

            # Generate training pairs (simulating hardware noise on dark terrain)
            noisy_imgs = inject_pushbroom_noise(clean_imgs)

            # 1. Train Destripe-Net (L1 + MSE keeps edges sharper than MSE alone)
            opt_destripe.zero_grad()
            destriped, _ = destripe_net(noisy_imgs)
            loss_destripe = mse_loss(destriped, clean_imgs) + 0.5 * torch.mean(torch.abs(destriped - clean_imgs))
            loss_destripe.backward()
            opt_destripe.step()
            epoch_destripe_loss += loss_destripe.item()

            # 2. Train ZERO-DCE with Spatial Consistency
            opt_dce.zero_grad()
            destriped_in = destriped.detach()
            enhanced, curve_params = zero_dce(destriped_in)

            loss_spa = spa_loss(destriped_in, enhanced)
            loss_exp = exp_loss(enhanced)
            loss_tv = tv_loss(curve_params)

            loss_dce = (10.0 * loss_spa) + (5.0 * loss_exp) + (200.0 * loss_tv)
            loss_dce.backward()
            opt_dce.step()

            epoch_dce_loss += loss_dce.item()

        print(f"Epoch [{epoch+1}/{EPOCHS}] | Destripe MSE: {epoch_destripe_loss/len(loader):.4f} | DCE Loss: {epoch_dce_loss/len(loader):.4f}")

    os.makedirs("weights", exist_ok=True)
    torch.save(destripe_net.state_dict(), "weights/destripe_net.pth")
    torch.save(zero_dce.state_dict(), "weights/zero_dce.pth")
    print("Training complete. Weights saved.")

if __name__ == "__main__":
    train()