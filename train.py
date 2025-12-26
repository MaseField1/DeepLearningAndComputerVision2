"""
Training script for Pix2Pix model
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
import numpy as np

from config import Config
from dataset import get_dataloader
from models.pix2pix import Generator, Discriminator, init_weights
from utils.metrics import calculate_all_metrics
from utils.visualization import save_batch_triple_images, plot_training_curves, plot_metrics


class GANLoss(nn.Module):
    """GAN loss"""
    def __init__(self, target_real_label=1.0, target_fake_label=0.0):
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.loss = nn.BCELoss()
    
    def get_target_tensor(self, prediction, target_is_real):
        """Create label tensors with the same size as the input."""
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(prediction)
    
    def __call__(self, prediction, target_is_real):
        target_tensor = self.get_target_tensor(prediction, target_is_real)
        loss = self.loss(prediction, target_tensor)
        return loss


def train_epoch(generator, discriminator, train_loader, criterion_gan, criterion_l1, 
                optimizer_g, optimizer_d, device, config, epoch):
    """Train for one epoch"""
    generator.train()
    discriminator.train()
    
    total_g_loss = 0.0
    total_d_loss = 0.0
    total_g_loss_gan = 0.0
    total_g_loss_l1 = 0.0
    total_d_loss_real = 0.0
    total_d_loss_fake = 0.0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, batch in enumerate(pbar):
        label = batch['label'].to(device)
        photo = batch['photo'].to(device)
        
        # ============================================
        # Train Discriminator
        # ============================================
        optimizer_d.zero_grad()
        
        # Real pairs
        pred_real = discriminator(label, photo)
        loss_d_real = criterion_gan(pred_real, True)
        
        # Fake pairs (with generated images)
        with torch.no_grad():
            fake_photo = generator(label)
        pred_fake = discriminator(label, fake_photo.detach())
        loss_d_fake = criterion_gan(pred_fake, False)
        
        # Total discriminator loss
        loss_d = (loss_d_real + loss_d_fake) * 0.5
        loss_d.backward()
        optimizer_d.step()
        
        # ============================================
        # Train Generator
        # ============================================
        optimizer_g.zero_grad()
        
        # Generate fake photo
        fake_photo = generator(label)
        
        # GAN loss
        pred_fake = discriminator(label, fake_photo)
        loss_g_gan = criterion_gan(pred_fake, True)
        
        # L1 loss
        loss_g_l1 = criterion_l1(fake_photo, photo) * config.LAMBDA_L1
        
        # Total generator loss
        loss_g = loss_g_gan + loss_g_l1
        loss_g.backward()
        optimizer_g.step()
        
        # Accumulate losses
        total_g_loss += loss_g.item()
        total_d_loss += loss_d.item()
        total_g_loss_gan += loss_g_gan.item()
        total_g_loss_l1 += loss_g_l1.item()
        total_d_loss_real += loss_d_real.item()
        total_d_loss_fake += loss_d_fake.item()
        
        # Update progress bar
        pbar.set_postfix({
            'G_loss': f'{loss_g.item():.4f}',
            'D_loss': f'{loss_d.item():.4f}',
            'G_gan': f'{loss_g_gan.item():.4f}',
            'G_l1': f'{loss_g_l1.item():.4f}'
        })
    
    # Average losses
    avg_losses = {
        'g_loss': total_g_loss / len(train_loader),
        'd_loss': total_d_loss / len(train_loader),
        'g_loss_gan': total_g_loss_gan / len(train_loader),
        'g_loss_l1': total_g_loss_l1 / len(train_loader),
        'd_loss_real': total_d_loss_real / len(train_loader),
        'd_loss_fake': total_d_loss_fake / len(train_loader)
    }
    
    return avg_losses


def validate(generator, val_loader, device, config, epoch):
    """Validate the model"""
    generator.eval()
    
    all_generated = []
    all_real = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            label = batch['label'].to(device)
            photo = batch['photo'].to(device)
            
            # Generate fake photos
            fake_photo = generator(label)
            
            all_generated.append(fake_photo.cpu())
            all_real.append(photo.cpu())
            
            # Save first batch of triple images
            if batch_idx == 0:
                save_dir = os.path.join(config.SAMPLE_DIR, 'validation')
                os.makedirs(save_dir, exist_ok=True)
                save_batch_triple_images(
                    label.cpu(),
                    fake_photo.cpu(),
                    photo.cpu(),
                    save_dir,
                    epoch,
                    batch_idx=batch_idx,
                    max_samples=8
                )
    
    # Concatenate all images for metric calculation
    all_generated = torch.cat(all_generated, dim=0)
    all_real = torch.cat(all_real, dim=0)
    
    # Calculate metrics
    metrics = calculate_all_metrics(all_real, all_generated, device=device)
    
    return metrics


def save_checkpoint(generator, discriminator, optimizer_g, optimizer_d, epoch, 
                   loss_history, metrics_history, checkpoint_dir):
    """Save model checkpoint"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'optimizer_g_state_dict': optimizer_g.state_dict(),
        'optimizer_d_state_dict': optimizer_d.state_dict(),
        'loss_history': loss_history,
        'metrics_history': metrics_history
    }
    
    # Save latest checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, 'latest.pth')
    torch.save(checkpoint, checkpoint_path)
    
    # Save epoch checkpoint
    epoch_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch:04d}.pth')
    torch.save(checkpoint, epoch_path)
    
    print(f"Checkpoint saved at epoch {epoch}")


def load_checkpoint(generator, discriminator, optimizer_g, optimizer_d, checkpoint_path, device):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    generator.load_state_dict(checkpoint['generator_state_dict'])
    discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
    optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
    optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
    
    epoch = checkpoint['epoch']
    loss_history = checkpoint.get('loss_history', {})
    metrics_history = checkpoint.get('metrics_history', {})
    
    print(f"Checkpoint loaded from epoch {epoch}")
    
    return epoch, loss_history, metrics_history


def main():
    # Set random seed
    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(Config.SEED)
    
    # Device
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create directories
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)
    os.makedirs(Config.SAMPLE_DIR, exist_ok=True)
    
    # Data loaders
    print("Loading datasets...")
    train_loader = get_dataloader(
        Config.DATA_ROOT,
        batch_size=Config.BATCH_SIZE,
        image_size=Config.IMAGE_SIZE,
        load_size=Config.LOAD_SIZE,
        mode='train',
        augment=True,
        num_workers=Config.NUM_WORKERS,
        shuffle=True
    )
    
    val_loader = get_dataloader(
        Config.DATA_ROOT,
        batch_size=Config.BATCH_SIZE,
        image_size=Config.IMAGE_SIZE,
        load_size=Config.LOAD_SIZE,
        mode='val',
        augment=False,
        num_workers=Config.NUM_WORKERS,
        shuffle=False
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Models
    print("Initializing models...")
    generator = Generator(
        input_channels=Config.INPUT_CHANNELS,
        output_channels=Config.OUTPUT_CHANNELS,
        ngf=Config.NG_F
    ).to(device)
    
    discriminator = Discriminator(
        input_channels=Config.INPUT_CHANNELS,
        output_channels=Config.OUTPUT_CHANNELS,
        ndf=Config.ND_F
    ).to(device)
    
    # Initialize weights
    generator = init_weights(generator, init_type='normal', init_gain=0.02)
    discriminator = init_weights(discriminator, init_type='normal', init_gain=0.02)
    
    # Loss functions
    criterion_gan = GANLoss().to(device)
    criterion_l1 = nn.L1Loss()
    
    # Optimizers
    optimizer_g = optim.Adam(
        generator.parameters(),
        lr=Config.LEARNING_RATE_G,
        betas=(Config.BETA1, Config.BETA2)
    )
    
    optimizer_d = optim.Adam(
        discriminator.parameters(),
        lr=Config.LEARNING_RATE_D,
        betas=(Config.BETA1, Config.BETA2)
    )
    
    # Training history
    loss_history = {
        'g_loss': [],
        'd_loss': [],
        'g_loss_gan': [],
        'g_loss_l1': [],
        'd_loss_real': [],
        'd_loss_fake': []
    }
    
    metrics_history = {
        'psnr': [],
        'ssim': [],
        'mae': [],
        'fid': []
    }
    
    # Resume training if checkpoint exists
    start_epoch = 0
    latest_checkpoint = os.path.join(Config.CHECKPOINT_DIR, 'latest.pth')
    if os.path.exists(latest_checkpoint):
        print(f"Resuming from checkpoint: {latest_checkpoint}")
        start_epoch, loss_history, metrics_history = load_checkpoint(
            generator, discriminator, optimizer_g, optimizer_d,
            latest_checkpoint, device
        )
        start_epoch += 1
    
    # Training loop
    print("Starting training...")
    for epoch in range(start_epoch, Config.NUM_EPOCHS):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{Config.NUM_EPOCHS}")
        print(f"{'='*50}")
        
        # Train
        epoch_losses = train_epoch(
            generator, discriminator, train_loader,
            criterion_gan, criterion_l1,
            optimizer_g, optimizer_d,
            device, Config, epoch+1
        )
        
        # Update loss history
        for key, value in epoch_losses.items():
            loss_history[key].append(value)
        
        # Validate
        if (epoch + 1) % Config.EVAL_INTERVAL == 0:
            print("\nValidating...")
            metrics = validate(generator, val_loader, device, Config, epoch+1)
            
            # Update metrics history (convert to Python float to avoid JSON serialization issues)
            for key, value in metrics.items():
                metrics_history[key].append(float(value))
            
            print(f"\nValidation Metrics:")
            print(f"  PSNR: {metrics['psnr']:.4f}")
            print(f"  SSIM: {metrics['ssim']:.4f}")
            print(f"  MAE:  {metrics['mae']:.4f}")
            print(f"  FID:  {metrics['fid']:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % Config.SAVE_INTERVAL == 0:
            save_checkpoint(
                generator, discriminator,
                optimizer_g, optimizer_d,
                epoch + 1,
                loss_history,
                metrics_history,
                Config.CHECKPOINT_DIR
            )
        
        # Save training curves
        if (epoch + 1) % 10 == 0:
            plot_training_curves(
                loss_history,
                os.path.join(Config.RESULTS_DIR, 'training_curves.png')
            )
            plot_metrics(
                metrics_history,
                os.path.join(Config.RESULTS_DIR, 'metrics_curves.png')
            )
        
        # Save history to JSON (convert numpy types to Python native types)
        history_path = os.path.join(Config.RESULTS_DIR, 'training_history.json')
        
        def convert_to_native(obj):
            """Convert numpy types to Python native types for JSON serialization"""
            if isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_to_native(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            return obj
        
        with open(history_path, 'w') as f:
            json.dump({
                'loss_history': convert_to_native(loss_history),
                'metrics_history': convert_to_native(metrics_history)
            }, f, indent=2)
    
    print("\nTraining completed!")
    print(f"Results saved in: {Config.RESULTS_DIR}")
    print(f"Checkpoints saved in: {Config.CHECKPOINT_DIR}")


if __name__ == '__main__':
    main()

