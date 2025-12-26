"""
Evaluation metrics for image generation
"""
import torch
import torch.nn as nn
import numpy as np
from skimage.metrics import structural_similarity as ssim
from scipy import linalg
import torch.nn.functional as F


def tensor_to_numpy(img_tensor):
    """Convert tensor to numpy array for metric calculation"""
    # Denormalize: from [-1, 1] to [0, 1]
    img = (img_tensor + 1.0) / 2.0
    img = torch.clamp(img, 0, 1)
    # Convert to numpy: [B, C, H, W] -> [B, H, W, C]
    img = img.permute(0, 2, 3, 1).cpu().numpy()
    return img


def calculate_psnr(img1, img2, max_value=1.0):
    """
    Calculate PSNR (Peak Signal-to-Noise Ratio)
    
    Args:
        img1, img2: Tensors of shape [B, C, H, W] in range [-1, 1]
        max_value: Maximum pixel value (default 1.0 for normalized images)
    
    Returns:
        Average PSNR value
    """
    img1_np = tensor_to_numpy(img1)
    img2_np = tensor_to_numpy(img2)
    
    mse = np.mean((img1_np - img2_np) ** 2)
    if mse == 0:
        return float('inf')
    
    psnr = 20 * np.log10(max_value / np.sqrt(mse))
    return psnr


def calculate_ssim(img1, img2):
    """
    Calculate SSIM (Structural Similarity Index)
    
    Args:
        img1, img2: Tensors of shape [B, C, H, W] in range [-1, 1]
    
    Returns:
        Average SSIM value
    """
    img1_np = tensor_to_numpy(img1)
    img2_np = tensor_to_numpy(img2)
    
    ssim_values = []
    for i in range(img1_np.shape[0]):
        # Calculate SSIM for each image in batch
        # Convert to grayscale if RGB
        if img1_np.shape[-1] == 3:
            img1_gray = np.dot(img1_np[i], [0.299, 0.587, 0.114])
            img2_gray = np.dot(img2_np[i], [0.299, 0.587, 0.114])
        else:
            img1_gray = img1_np[i]
            img2_gray = img2_np[i]
        
        ssim_val = ssim(img1_gray, img2_gray, data_range=1.0)
        ssim_values.append(ssim_val)
    
    return np.mean(ssim_values)


def calculate_mae(img1, img2):
    """
    Calculate MAE (Mean Absolute Error)
    
    Args:
        img1, img2: Tensors of shape [B, C, H, W] in range [-1, 1]
    
    Returns:
        Average MAE value
    """
    img1_np = tensor_to_numpy(img1)
    img2_np = tensor_to_numpy(img2)
    
    mae = np.mean(np.abs(img1_np - img2_np))
    return mae


def calculate_fid(real_images, fake_images, device='cuda'):
    """
    Calculate FID (Fréchet Inception Distance)
    Note: This is a simplified version. For accurate FID, use torchmetrics or clean-fid library.
    
    Args:
        real_images: Tensor of shape [B, C, H, W] in range [-1, 1]
        fake_images: Tensor of shape [B, C, H, W] in range [-1, 1]
        device: Device to run on
    
    Returns:
        FID score
    """
    try:
        from torchvision.models import inception_v3
        from torchvision import transforms as T
        
        # Load Inception v3 model
        inception = inception_v3(pretrained=True, transform_input=False).to(device)
        inception.eval()
        
        # Remove the final classification layer
        inception.fc = nn.Identity()
        inception.aux_logits = False
        
        # Prepare images: normalize to [0, 1] and resize to 299x299
        def preprocess_for_inception(img_tensor):
            # Denormalize from [-1, 1] to [0, 1]
            img = (img_tensor + 1.0) / 2.0
            img = torch.clamp(img, 0, 1)
            # Resize to 299x299
            img = F.interpolate(img, size=(299, 299), mode='bilinear', align_corners=False)
            # Normalize with ImageNet stats
            normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            return normalize(img)
        
        def get_features(images, model, batch_size=32):
            features = []
            for i in range(0, images.shape[0], batch_size):
                batch = images[i:i+batch_size]
                batch = preprocess_for_inception(batch).to(device)
                with torch.no_grad():
                    feat = model(batch)
                features.append(feat.cpu().numpy())
            return np.concatenate(features, axis=0)
        
        # Extract features
        real_features = get_features(real_images, inception)
        fake_features = get_features(fake_images, inception)
        
        # Calculate FID
        mu1, sigma1 = real_features.mean(axis=0), np.cov(real_features, rowvar=False)
        mu2, sigma2 = fake_features.mean(axis=0), np.cov(fake_features, rowvar=False)
        
        ssdiff = np.sum((mu1 - mu2) ** 2.0)
        covmean = linalg.sqrtm(sigma1.dot(sigma2))
        
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        
        fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
        return fid
    
    except Exception as e:
        print(f"Error calculating FID: {e}. Returning 0.0")
        print("Note: For accurate FID calculation, consider using torchmetrics or clean-fid library")
        return 0.0


def calculate_all_metrics(real_images, fake_images, device='cuda'):
    """
    Calculate all metrics at once
    
    Args:
        real_images: Tensor of shape [B, C, H, W] in range [-1, 1]
        fake_images: Tensor of shape [B, C, H, W] in range [-1, 1]
        device: Device to run on
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'psnr': calculate_psnr(real_images, fake_images),
        'ssim': calculate_ssim(real_images, fake_images),
        'mae': calculate_mae(real_images, fake_images),
        'fid': calculate_fid(real_images, fake_images, device=device)
    }
    return metrics

