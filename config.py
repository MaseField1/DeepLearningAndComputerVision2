"""
Configuration file for Pix2Pix training
"""
import os

class Config:
    # Paths
    DATA_ROOT = "cityscapes"
    TRAIN_DIR = os.path.join(DATA_ROOT, "train")
    VAL_DIR = os.path.join(DATA_ROOT, "val")
    
    # Model parameters
    INPUT_CHANNELS = 3  # RGB channels for label image
    OUTPUT_CHANNELS = 3  # RGB channels for photo image
    NG_F = 64  # Number of generator filters in first conv layer
    ND_F = 64  # Number of discriminator filters in first conv layer
    
    # Training parameters
    BATCH_SIZE = 4
    NUM_EPOCHS = 200
    LEARNING_RATE_G = 0.0002
    LEARNING_RATE_D = 0.0002
    BETA1 = 0.5
    BETA2 = 0.999
    LAMBDA_L1 = 100.0  # Weight for L1 loss
    
    # Image parameters
    IMAGE_SIZE = 256
    LOAD_SIZE = 286  # Load size for random crop
    
    # Training settings
    NUM_WORKERS = 4
    DEVICE = "cuda"  # Will be set to "cpu" in train.py if CUDA not available
    
    # Checkpoint and output
    CHECKPOINT_DIR = "checkpoints"
    RESULTS_DIR = "results"
    SAMPLE_DIR = os.path.join(RESULTS_DIR, "samples")
    
    # Evaluation
    EVAL_INTERVAL = 10  # Evaluate every N epochs
    SAVE_INTERVAL = 10  # Save checkpoint every N epochs
    
    # Loss weights (can be adjusted)
    USE_FEATURE_MATCHING = True
    USE_PERCEPTUAL_LOSS = False  # Set to True to use VGG perceptual loss
    
    # Seed for reproducibility
    SEED = 42

