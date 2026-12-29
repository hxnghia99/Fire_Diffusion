import glob
import os
import torch
from skimage.metrics import structural_similarity as ssim
from PIL import Image
import numpy as np
import lpips
from torchmetrics.image.kid import KernelInceptionDistance


# import cv2
# import glob
# import os
# import torch
# from torchmetrics.image.fid import FrechetInceptionDistance
# from tqdm import tqdm
# import numpy as np

# def load_batch_cv2(image_paths, start_idx, batch_size, target_size=(256, 256)):
#     """Loads a batch of images using OpenCV, converts to RGB, and formats for PyTorch."""
#     batch_paths = image_paths[start_idx : start_idx + batch_size]
#     batch_tensors = []

#     # print(f'start_idx: {start_idx}')
    
#     for path in batch_paths:
#         # Load image (BGR)
#         img = cv2.imread(path)

#         if img.shape[2] == 3:
#             img = img.mean(axis=2, keepdims=True)  # Ensure it's a 3-channel image
#         if img.shape[2] == 1:  # If image has an alpha channel, remove it
#             img = np.repeat(img, 3, axis=2)  # Convert to 3 channels by repeating the single channel
#         if img is None:
#             continue  # Skip corrupted or unreadable files
            
#         # 1. Convert BGR to RGB
#         img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2RGB)
        
#         # 2. Resize to Inception network requirements
#         img = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)
        
#         # 3. HWC (Height, Width, Channel) -> CHW (Channel, Height, Width)
#         img = img.transpose(2, 0, 1)
        
#         batch_tensors.append(torch.from_numpy(img))
        
#     if not batch_tensors:
#         return None
        
#     # Stack into a single batch tensor: (Batch_Size, 3, 299, 299)
#     # Ensure it's uint8, which is what torchmetrics FID expects
#     return torch.stack(batch_tensors).to(torch.uint8)

# def compute_fid_with_cv2(real_dir, fake_dir, batch_size=32, device="cuda"):
#     # Gather all image paths from both directories
#     # Supports common extensions: jpg, jpeg, png, bmp
#     extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    
#     real_paths = []
#     fake_paths = []
#     for ext in extensions:
#         real_paths.extend(glob.glob(os.path.join(real_dir, ext)))
#         fake_paths.extend(glob.glob(os.path.join(fake_dir, ext)))
        
#     if not real_paths or not fake_paths:
#         raise ValueError("Make sure both folders contain valid images and paths are correct.")

#     # Initialize the metric
#     device = torch.device(device if torch.cuda.is_available() else "cpu")
#     fid = FrechetInceptionDistance(feature=2048).to(device)

#     # Process Real Images
#     print(f"Processing {len(real_paths)} real images...")
#     for i in tqdm(range(0, len(real_paths), batch_size)):
#         batch = load_batch_cv2(real_paths, i, batch_size)
#         if batch is not None:
#             fid.update(batch.to(device), real=True)

#     # Process Fake Images
#     print(f"Processing {len(fake_paths)} fake images...")
#     for i in tqdm(range(0, len(fake_paths), batch_size)):
#         batch = load_batch_cv2(fake_paths, i, batch_size)
#         if batch is not None:
#             fid.update(batch.to(device), real=False)

#     # Calculate and return final score
#     fid_score = fid.compute()
#     return fid_score.item()

# # --- Run Script ---
# if __name__ == "__main__":
#     REAL_FOLDER = "fid_compute/real"
#     FAKE_FOLDER = "fid_compute/fake"

#     score = compute_fid_with_cv2(REAL_FOLDER, FAKE_FOLDER, batch_size=64)
#     print(f"\nFinal FID Score: {score:.4f}


# REAL_FOLDER = "./fid_compute/real"
# FAKE_FOLDER = "./fid_compute/fake"

# # Load corresponding images: fake_nir in real folder, fake_rgb in fake folder.
# def find_pairs(real_dir, fake_dir):
#     real_images = glob.glob(os.path.join(real_dir, "*fake_rgb*"))
#     pairs = []

#     for real_path in real_images:
#         filename = os.path.basename(real_path)
#         rgb_filename = filename.replace("fake_rgb", "fake_nir").replace("_pred", "")
#         fake_path = os.path.join(fake_dir, rgb_filename)

#         if os.path.exists(fake_path):
#             pairs.append((real_path, fake_path))

#     if not pairs:
#         raise ValueError("No corresponding fake_nir/fake_rgb image pairs found.")

#     return pairs


# def compute_ssim_lpips(real_dir, fake_dir):
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     lpips_model = lpips.LPIPS(net="alex").to(device)
#     lpips_model.eval()

#     pairs = find_pairs(real_dir, fake_dir)
#     ssim_scores = []
#     lpips_scores = []

#     with torch.no_grad():
#         for real_path, fake_path in pairs:
#             real_img = np.asarray(Image.open(real_path).convert("RGB"))
#             fake_img = np.asarray(Image.open(fake_path).convert("RGB"))

#             if real_img.shape != fake_img.shape:
#                 fake_pil = Image.open(fake_path).convert("RGB")
#                 fake_pil = fake_pil.resize(
#                     (real_img.shape[1], real_img.shape[0]),
#                     Image.Resampling.BILINEAR,
#                 )
#                 fake_img = np.asarray(fake_pil)

#             score = ssim(real_img, fake_img, channel_axis=2, data_range=255)
#             ssim_scores.append(score)

#             real_tensor = torch.from_numpy(real_img).permute(2, 0, 1).float()
#             fake_tensor = torch.from_numpy(fake_img).permute(2, 0, 1).float()

#             real_tensor = real_tensor.sub(127.5).div(127.5).unsqueeze(0).to(device)
#             fake_tensor = fake_tensor.sub(127.5).div(127.5).unsqueeze(0).to(device)

#             lpips_score = lpips_model(real_tensor, fake_tensor)
#             lpips_scores.append(lpips_score.item())

#     print(f"Compared {len(pairs)} image pairs")
#     print(f"Mean SSIM: {sum(ssim_scores) / len(ssim_scores):.4f}")
#     print(f"Mean LPIPS: {sum(lpips_scores) / len(lpips_scores):.4f}")


# if __name__ == "__main__":
#     compute_ssim_lpips(REAL_FOLDER, FAKE_FOLDER)




import torch.nn.functional as F


REAL_FOLDER = "./fid_compute/real"
FAKE_FOLDER = "./fid_compute/fake"


def load_images(folder):
    supported = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    paths = []
    for pattern in supported:
        paths.extend(glob.glob(os.path.join(folder, pattern)))

    if not paths:
        raise ValueError(f"No supported images found in {folder}")

    images = []
    for path in sorted(paths):
        try:
            image = np.asarray(Image.open(path).convert("RGB"))
            image = np.asarray(
                Image.fromarray(image).resize((299, 299), Image.Resampling.BILINEAR)
            )
            images.append(torch.from_numpy(image).permute(2, 0, 1))
        except Exception as error:
            print(f"Skipping unreadable image {path}: {error}")

    if not images:
        raise ValueError(f"No readable images found in {folder}")

    return torch.stack(images).to(torch.uint8)


def compute_kid(real_dir=REAL_FOLDER, fake_dir=FAKE_FOLDER, subset_size=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    real_images = load_images(real_dir)
    fake_images = load_images(fake_dir)

    if real_images.shape[0] < subset_size or fake_images.shape[0] < subset_size:
        subset_size = min(real_images.shape[0], fake_images.shape[0])

    kid = KernelInceptionDistance(
        feature=2048,
        subsets=100,
        subset_size=subset_size,
    ).to(device)
    kid.eval()

    batch_size = 32
    with torch.no_grad():
        for start in range(0, len(real_images), batch_size):
            kid.update(real_images[start:start + batch_size].to(device), real=True)
        for start in range(0, len(fake_images), batch_size):
            kid.update(fake_images[start:start + batch_size].to(device), real=False)

    mean, std = kid.compute()
    print(f"Compared {len(real_images)} real and {len(fake_images)} fake images")
    print(f"KID mean: {mean.item():.6f}")
    print(f"KID std: {std.item():.6f}")
    return mean.item(), std.item()


if __name__ == "__main__":
    compute_kid()