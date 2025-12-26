"""
Visualization utilities for image generation
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import os


def denormalize(tensor):
    """Denormalize tensor from [-1, 1] to [0, 1]"""
    return (tensor + 1.0) / 2.0


def tensor_to_image(tensor):
    """Convert tensor to numpy image"""
    img = denormalize(tensor)
    img = torch.clamp(img, 0, 1)
    # Convert from [C, H, W] to [H, W, C]
    img = img.permute(1, 2, 0).cpu().numpy()
    return img


def save_triple_image(label, generated, ground_truth, save_path, title=None):
    """
    Save triple image: Label | Generated | Ground Truth
    
    Args:
        label: Tensor of shape [C, H, W]
        generated: Tensor of shape [C, H, W]
        ground_truth: Tensor of shape [C, H, W]
        save_path: Path to save the image
        title: Optional title for the image
    """
    # Convert tensors to numpy images
    label_img = tensor_to_image(label)
    gen_img = tensor_to_image(generated)
    gt_img = tensor_to_image(ground_truth)
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(label_img)
    axes[0].set_title('Label (Input)', fontsize=12)
    axes[0].axis('off')
    
    axes[1].imshow(gen_img)
    axes[1].set_title('Generated', fontsize=12)
    axes[1].axis('off')
    
    axes[2].imshow(gt_img)
    axes[2].set_title('Ground Truth', fontsize=12)
    axes[2].axis('off')
    
    if title:
        fig.suptitle(title, fontsize=14, y=1.02)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_batch_triple_images(labels, generated, ground_truths, save_dir, epoch, batch_idx=0, max_samples=8):
    """
    Save triple images for a batch of samples
    
    Args:
        labels: Tensor of shape [B, C, H, W]
        generated: Tensor of shape [B, C, H, W]
        ground_truths: Tensor of shape [B, C, H, W]
        save_dir: Directory to save images
        epoch: Current epoch number
        batch_idx: Batch index
        max_samples: Maximum number of samples to save
    """
    os.makedirs(save_dir, exist_ok=True)
    
    batch_size = min(labels.shape[0], max_samples)
    
    for i in range(batch_size):
        save_path = os.path.join(save_dir, f'epoch_{epoch:04d}_batch_{batch_idx}_sample_{i}.png')
        save_triple_image(
            labels[i],
            generated[i],
            ground_truths[i],
            save_path,
            title=f'Epoch {epoch} - Sample {i}'
        )


def plot_training_curves(history, save_path):
    """
    Plot training curves (losses)
    
    Args:
        history: Dictionary with keys like 'g_loss', 'd_loss', etc.
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot generator loss
    if 'g_loss' in history:
        axes[0].plot(history['g_loss'], label='Generator Loss')
    if 'g_loss_gan' in history:
        axes[0].plot(history['g_loss_gan'], label='GAN Loss')
    if 'g_loss_l1' in history:
        axes[0].plot(history['g_loss_l1'], label='L1 Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Generator Losses')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot discriminator loss
    if 'd_loss' in history:
        axes[1].plot(history['d_loss'], label='Discriminator Loss')
    if 'd_loss_real' in history:
        axes[1].plot(history['d_loss_real'], label='Real Loss')
    if 'd_loss_fake' in history:
        axes[1].plot(history['d_loss_fake'], label='Fake Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Discriminator Losses')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_metrics(metrics_history, save_path):
    """
    Plot evaluation metrics over epochs
    
    Args:
        metrics_history: Dictionary with keys like 'psnr', 'ssim', 'mae', 'fid'
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # PSNR
    if 'psnr' in metrics_history:
        axes[0, 0].plot(metrics_history['psnr'], 'b-')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('PSNR')
        axes[0, 0].set_title('Peak Signal-to-Noise Ratio')
        axes[0, 0].grid(True)
    
    # SSIM
    if 'ssim' in metrics_history:
        axes[0, 1].plot(metrics_history['ssim'], 'g-')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('SSIM')
        axes[0, 1].set_title('Structural Similarity Index')
        axes[0, 1].grid(True)
    
    # MAE
    if 'mae' in metrics_history:
        axes[1, 0].plot(metrics_history['mae'], 'r-')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('MAE')
        axes[1, 0].set_title('Mean Absolute Error')
        axes[1, 0].grid(True)
    
    # FID
    if 'fid' in metrics_history:
        axes[1, 1].plot(metrics_history['fid'], 'm-')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('FID')
        axes[1, 1].set_title('Fréchet Inception Distance')
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

