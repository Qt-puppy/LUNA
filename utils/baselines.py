import numpy as np
import torch
import cv2
from skimage.metrics import structural_similarity as ssim

def apply_clahe_and_median(tensor_tile):
    img_np = (tensor_tile.squeeze().cpu().numpy() * 65535).astype(np.uint16)
    denoised = cv2.medianBlur(img_np, 5)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    return torch.from_numpy(enhanced).float().unsqueeze(0) / 65535.0

def calculate_all_metrics(img_truth, img_pred):
    truth_np = img_truth.squeeze().cpu().numpy()
    pred_np = img_pred.squeeze().cpu().numpy()
    
    mse = np.mean((truth_np - pred_np) ** 2)
    psnr = 100 if mse == 0 else 20 * np.log10(1.0 / np.sqrt(mse))
    ssim_val = ssim(truth_np, pred_np, data_range=1.0)
    
    return psnr, ssim_val, mse