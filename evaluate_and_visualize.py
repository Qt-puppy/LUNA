import torch
import matplotlib.pyplot as plt
from models.destripe_unet import DestripeUNet
from models.zero_dce import ZERO_DCE
from models.crater_detector import CraterDetector
from utils.dataset import MMapPlanetaryDataset
from utils.noise_injector import inject_pushbroom_noise
from utils.baselines import apply_clahe_and_median, calculate_all_metrics

plt.style.use('dark_background')


def main():
    RAW_PATH = "real_benchmark_data.raw"
    HEIGHT, WIDTH = 2048, 2048
    TILE_SIZE = 512

    print("Initializing Zero-Copy Chunking Backend...")
    dataset = MMapPlanetaryDataset(RAW_PATH, HEIGHT, WIDTH, TILE_SIZE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load enhancement models
    destripe_net = DestripeUNet().to(device)
    destripe_net.load_state_dict(torch.load("weights/destripe_net.pth", map_location=device))
    destripe_net.eval()

    zero_dce = ZERO_DCE().to(device)
    zero_dce.load_state_dict(torch.load("weights/zero_dce.pth", map_location=device))
    zero_dce.eval()

    # Load YOLOv8 crater detector
    detector = CraterDetector(
        weights_path="weights/crater_yolov8.pt",
        conf_threshold=0.25,
        device=device,
    )

    clean_tile = dataset[5].unsqueeze(0).to(device)

    print("Injecting synthetic pushbroom artifacts...")
    noisy_tile = inject_pushbroom_noise(clean_tile)

    print("Running Traditional Baseline (Median Filter + CLAHE)...")
    baseline_out = apply_clahe_and_median(noisy_tile[0])

    print("Running LUNA Pipeline (Destripe-Net + ZERO-DCE)...")
    with torch.no_grad():
        destriped, _ = destripe_net(noisy_tile)
        luna_enhanced, _ = zero_dce(destriped)
        luna_enhanced = torch.clamp(luna_enhanced, 0.0, 1.0)

    # Metrics (PSNR and MSE)
    psnr_base, _, mse_base = calculate_all_metrics(clean_tile, baseline_out)
    psnr_luna, _, mse_luna = calculate_all_metrics(clean_tile, luna_enhanced)

    # Run YOLOv8 crater detection on both outputs
    print("Running YOLOv8 Crater Detection...")
    res_base = detector.detect_and_draw(baseline_out)
    res_luna = detector.detect_and_draw(luna_enhanced)
    img_base_det, count_base = res_base["annotated_rgb"], res_base["count"]
    img_luna_det, count_luna = res_luna["annotated_rgb"], res_luna["count"]

    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("LUNA End-to-End Pipeline: Enhancement + YOLOv8 Crater Detection", fontsize=15, fontweight='bold', color='cyan')

    img_clean = clean_tile[0, 0].cpu().numpy()
    img_noisy = noisy_tile[0, 0].cpu().numpy()

    axes[0, 0].imshow(img_clean, cmap='gray')
    axes[0, 0].set_title("Ground Truth (Simulated Clean)")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(img_noisy, cmap='gray')
    axes[0, 1].set_title("Input (Pushbroom + Dark Noise)")
    axes[0, 1].axis('off')

    axes[1, 0].imshow(img_base_det)
    axes[1, 0].set_title(
        f"Baseline (Median+CLAHE) + YOLOv8\nPSNR: {psnr_base:.2f} | MSE: {mse_base:.4f} | Craters: {count_base}",
        color='orange',
    )
    axes[1, 0].axis('off')

    axes[1, 1].imshow(img_luna_det)
    axes[1, 1].set_title(
        f"LUNA (DestripeNet+ZeroDCE) + YOLOv8\nPSNR: {psnr_luna:.2f} | MSE: {mse_luna:.4f} | Craters: {count_luna}",
        color='lime',
    )
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig("benchmark_results.png", dpi=300)
    print("\nBenchmarking complete. Saved as 'benchmark_results.png'.")
    plt.show()


if __name__ == "__main__":
    main()