import torch

def inject_pushbroom_noise(clean_tiles, intensity=0.15, num_stripes=10):
    """Injects synthetic vertical pushbroom stripes and dark noise for training/testing."""
    noisy_tiles = clean_tiles.clone()
    B, C, H, W = noisy_tiles.shape
    
    for b in range(B):
        # Add general sensor dark current noise
        noise = torch.randn_like(noisy_tiles[b]) * 0.05
        noisy_tiles[b] += noise
        
        # Inject vertical hardware stripes (Pushbroom artifacts)
        for _ in range(num_stripes):
            col = torch.randint(0, W, (1,)).item()
            width = torch.randint(1, 4, (1,)).item()
            stripe_intensity = torch.rand(1).item() * intensity
            noisy_tiles[b, :, :, col:col+width] += stripe_intensity
            
    return torch.clamp(noisy_tiles, 0.0, 1.0)