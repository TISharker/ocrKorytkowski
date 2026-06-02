import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
import cv2

class OCRDataset(Dataset):
    def __init__(self, labels_path, img_dir, alphabet, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.alphabet = alphabet
        self.char_to_idx = {char: i + 1 for i, char in enumerate(alphabet)}
        self.idx_to_char = {i + 1: char for i, char in enumerate(alphabet)}
        
        # Load labels manually to handle commas in transcription
        self.data = []
        with open(labels_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            # Skip header
            for line in lines[1:]:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',', 1)
                if len(parts) == 2:
                    img_file = parts[0].strip()
                    transcription = parts[1].strip()
                    if os.path.exists(os.path.join(img_dir, img_file)):
                        self.data.append((img_file, transcription))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_name, transcription = self.data[idx]
        img_path = os.path.join(self.img_dir, img_name)
        image_cv = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        image_cv = clahe.apply(image_cv)
        
        # Convert back to PIL for torchvision transforms
        image = Image.fromarray(image_cv)
        
        if self.transform:
            image = self.transform(image)
        
        # Encode transcription
        target = [self.char_to_idx[char] for char in transcription if char in self.char_to_idx]
        target_len = len(target)
        
        return image, torch.LongTensor(target), torch.LongTensor([target_len])

def get_alphabet(labels_path):
    all_text = ""
    with open(labels_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines[1:]:
            parts = line.strip().split(',', 1)
            if len(parts) == 2:
                all_text += parts[1].strip()
    return sorted(list(set(all_text)))

def get_transform(img_h=32, img_w=128, augment=False):
    t_list = [transforms.Resize((img_h, img_w))]
    
    if augment:
        t_list.extend([
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            transforms.ElasticTransform(alpha=50.0),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
            transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 2.0)),
        ])
        
    t_list.extend([
        transforms.ToTensor(),
        # Add slight Gaussian Noise to the tensor
        transforms.Lambda(lambda x: x + torch.randn_like(x) * 0.02 if augment else x),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    return transforms.Compose(t_list)
