"""
Test/Evaluation script for Pix2Pix model
"""
import os
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import json
import argparse

from config import Config
from dataset import get_dataloader
from models.pix2pix import Generator, Discriminator
from utils.metrics import calculate_all_metrics
from utils.visualization import save_batch_triple_images


def load_model(checkpoint_path, device):
    """Load trained model from checkpoint"""
    generator = Generator(
        input_channels=Config.INPUT_CHANNELS,
        output_channels=Config.OUTPUT_CHANNELS,
        ngf=Config.NG_F
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.eval()
    
    epoch = checkpoint.get('epoch', 'unknown')
    print(f"Model loaded from checkpoint (epoch: {epoch})")
    
    return generator, epoch


def evaluate_model(generator, test_loader, device, output_dir, max_samples=100):
    """
    Evaluate model on test set
    
    Args:
        generator: Trained generator model
        test_loader: DataLoader for test set
        device: Device to run on
        output_dir: Directory to save results
        max_samples: Maximum number of samples to evaluate
    """
    generator.eval()
    
    all_generated = []
    all_real = []
    all_labels = []
    sample_paths = []
    
    os.makedirs(output_dir, exist_ok=True)
    sample_output_dir = os.path.join(output_dir, 'samples')
    os.makedirs(sample_output_dir, exist_ok=True)
    
    print("Generating images...")
    with torch.no_grad():
        sample_count = 0
        for batch_idx, batch in enumerate(tqdm(test_loader)):
            if sample_count >= max_samples:
                break
            
            label = batch['label'].to(device)
            photo = batch['photo'].to(device)
            paths = batch['path']
            
            # Generate fake photos
            fake_photo = generator(label)
            
            # Save samples (first batch only for visualization)
            if batch_idx == 0:
                save_batch_triple_images(
                    label.cpu(),
                    fake_photo.cpu(),
                    photo.cpu(),
                    sample_output_dir,
                    epoch=0,
                    batch_idx=batch_idx,
                    max_samples=min(16, label.shape[0])
                )
            
            # Collect all images for metric calculation
            batch_size = label.shape[0]
            remaining = max_samples - sample_count
            actual_batch_size = min(batch_size, remaining)
            
            all_generated.append(fake_photo[:actual_batch_size].cpu())
            all_real.append(photo[:actual_batch_size].cpu())
            all_labels.append(label[:actual_batch_size].cpu())
            sample_paths.extend(paths[:actual_batch_size])
            
            sample_count += actual_batch_size
    
    # Concatenate all images
    all_generated = torch.cat(all_generated, dim=0)
    all_real = torch.cat(all_real, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    print(f"\nEvaluated {len(all_generated)} samples")
    
    # Calculate metrics
    print("\nCalculating metrics...")
    metrics = calculate_all_metrics(all_real, all_generated, device=device)
    
    # Print results
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"PSNR: {metrics['psnr']:.4f} dB")
    print(f"SSIM: {metrics['ssim']:.4f}")
    print(f"MAE:  {metrics['mae']:.4f}")
    print(f"FID:  {metrics['fid']:.4f}")
    print("="*50)
    
    # Save metrics to JSON
    metrics_path = os.path.join(output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")
    
    # Save individual sample results
    individual_results = []
    for i in range(min(50, len(all_generated))):  # Save first 50 individual results
        with torch.no_grad():
            single_real = all_real[i:i+1]
            single_fake = all_generated[i:i+1]
            single_metrics = calculate_all_metrics(single_real, single_fake, device=device)
            individual_results.append({
                'path': sample_paths[i],
                'psnr': float(single_metrics['psnr']),
                'ssim': float(single_metrics['ssim']),
                'mae': float(single_metrics['mae'])
            })
    
    results_path = os.path.join(output_dir, 'individual_results.json')
    with open(results_path, 'w') as f:
        json.dump(individual_results, f, indent=2)
    
    return metrics


def generate_samples(generator, test_loader, device, output_dir, num_samples=20):
    """Generate and save sample images"""
    generator.eval()
    
    os.makedirs(output_dir, exist_ok=True)
    
    sample_count = 0
    with torch.no_grad():
        for batch in test_loader:
            if sample_count >= num_samples:
                break
            
            label = batch['label'].to(device)
            photo = batch['photo'].to(device)
            paths = batch['path']
            
            fake_photo = generator(label)
            
            # Save triple images for this batch
            batch_size = label.shape[0]
            remaining = num_samples - sample_count
            actual_batch_size = min(batch_size, remaining)
            
            save_batch_triple_images(
                label[:actual_batch_size].cpu(),
                fake_photo[:actual_batch_size].cpu(),
                photo[:actual_batch_size].cpu(),
                output_dir,
                epoch=0,
                batch_idx=sample_count // actual_batch_size,
                max_samples=actual_batch_size
            )
            
            sample_count += actual_batch_size
    
    print(f"Generated {sample_count} samples in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Test Pix2Pix model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--mode', type=str, default='val', choices=['val', 'train'],
                       help='Dataset mode to evaluate on')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for results (default: results/test_<epoch>)')
    parser.add_argument('--max_samples', type=int, default=500,
                       help='Maximum number of samples to evaluate')
    parser.add_argument('--generate_only', action='store_true',
                       help='Only generate samples without calculating metrics')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    generator, epoch = load_model(args.checkpoint, device)
    
    # Output directory
    if args.output_dir is None:
        args.output_dir = os.path.join(Config.RESULTS_DIR, f'test_epoch_{epoch}')
    
    # Data loader
    test_loader = get_dataloader(
        Config.DATA_ROOT,
        batch_size=Config.BATCH_SIZE,
        image_size=Config.IMAGE_SIZE,
        load_size=Config.LOAD_SIZE,
        mode=args.mode,
        augment=False,
        num_workers=Config.NUM_WORKERS,
        shuffle=False
    )
    
    print(f"Test samples: {len(test_loader.dataset)}")
    
    if args.generate_only:
        # Only generate samples
        print("\nGenerating samples only...")
        generate_samples(generator, test_loader, device, 
                        os.path.join(args.output_dir, 'samples'),
                        num_samples=args.max_samples)
    else:
        # Full evaluation
        metrics = evaluate_model(
            generator, test_loader, device,
            args.output_dir, max_samples=args.max_samples
        )
    
    print(f"\nResults saved in: {args.output_dir}")


if __name__ == '__main__':
    main()

