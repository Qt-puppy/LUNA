from PIL import Image
import numpy as np

# 1. Load any real image (a crater, landscape, etc.) and convert to Grayscale
img = Image.open("image-crater.jpeg").convert("L")

# 2. Resize to something neatly divisible by your 512 tile size (e.g., 2048x2048)
img = img.resize((2048, 2048))

# 3. Convert to a 16-bit NumPy array
img_np = np.array(img).astype(np.uint16)

# 4. Scale 8-bit pixel values (0-255) up to 16-bit (0-65535)
img_np = img_np * 257

# 5. Save as a pure binary file (no headers, just raw bytes)
img_np.tofile("real_benchmark_data.raw")
print(f"Saved! New Dimensions: HEIGHT={img_np.shape[0]}, WIDTH={img_np.shape[1]}")