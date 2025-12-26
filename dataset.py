"""
Dataset class for Cityscapes image-to-image translation
"""
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode


class CityscapesDataset(Dataset):
    """
    Cityscapes dataset for Label -> Photo translation.
    Each image is a concatenated image with photo on the left and label on the right.
    """
    
    def __init__(self, root_dir, image_size=256, load_size=286, mode='train', augment=True):
        """
        Args:
            root_dir: Root directory containing train or val folders
            image_size: Size to which images will be resized (square)
            load_size: Size for random crop (should be larger than image_size)
            mode: 'train' or 'val'
            augment: Whether to apply data augmentation
        """
        self.root_dir = os.path.join(root_dir, mode)
        self.image_size = image_size
        self.load_size = load_size
        self.mode = mode
        self.augment = augment and (mode == 'train')
        
        # Get all image files
        self.image_files = [
            f for f in os.listdir(self.root_dir) 
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        self.image_files.sort()
        
        # Define transforms
        self.transform = self._get_transform()
    
    def _get_transform(self):
        """Get image transformation pipeline"""
        transform_list = []
        
        # Resize to load_size for random crop
        transform_list.append(transforms.Resize(
            (self.load_size, self.load_size * 2), 
            interpolation=InterpolationMode.BICUBIC
        ))
        
        if self.augment:
            # Random horizontal flip
            transform_list.append(transforms.RandomHorizontalFlip())
            # Random crop
            transform_list.append(transforms.RandomCrop(
                (self.image_size, self.image_size * 2)
            ))
        else:
            # Center crop for validation
            transform_list.append(transforms.CenterCrop(
                (self.image_size, self.image_size * 2)
            ))
        
        # Convert to tensor and normalize
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        ))
        
        return transforms.Compose(transform_list)
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load concatenated image
        img_path = os.path.join(self.root_dir, self.image_files[idx])
        img = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        img_tensor = self.transform(img)
        
        # Split into photo (left) and label (right)
        # Image shape: [C, H, W*2]
        w = img_tensor.shape[2] // 2
        photo = img_tensor[:, :, :w]  # Left half: photo
        label = img_tensor[:, :, w:]  # Right half: label
        
        return {
            'label': label,
            'photo': photo,
            'path': self.image_files[idx]
        }


def get_dataloader(root_dir, batch_size=4, image_size=256, load_size=286, 
                   mode='train', augment=True, num_workers=4, shuffle=True):
    """
    Get DataLoader for Cityscapes dataset
    """
    dataset = CityscapesDataset(
        root_dir=root_dir,
        image_size=image_size,
        load_size=load_size,
        mode=mode,
        augment=augment
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if mode == 'train' else False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader

