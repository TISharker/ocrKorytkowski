import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from data_utils import OCRDataset, get_transform, get_alphabet
import easyocr
from tqdm import tqdm
import argparse
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch):
    images, targets, target_lengths = zip(*batch)
    images = torch.stack(images, 0)
    targets = pad_sequence(targets, batch_first=True, padding_value=0)
    target_lengths = torch.cat(target_lengths, 0)
    return images, targets, target_lengths

class EasyOCRModel(nn.Module):
    def __init__(self, nclass):
        super(EasyOCRModel, self).__init__()
        # Initialize reader to get the model and weights
        # Using ['pl', 'en'] to get a good base for Polish
        reader = easyocr.Reader(['pl', 'en'], gpu=torch.cuda.is_available())
        self.recognizer = reader.recognizer
        
        # Original features size for EasyOCR Prediction layer is 256
        # Replace the Prediction layer to match our alphabet size
        # EasyOCR recognizer has: FeatureExtraction, (AdaptiveAvgPool), SequenceModeling, Prediction
        
        # Replace Prediction layer
        in_features = self.recognizer.module.Prediction.in_features
        self.recognizer.module.Prediction = nn.Linear(in_features, nclass)
        
    def forward(self, x, text=None):
        return self.recognizer(x, text)
    
    def set_freeze_backbone(self, freeze=True):
        # EasyOCR recognizer has modules: FeatureExtraction, SequenceModeling, Prediction
        # FeatureExtraction is the ResNet backbone
        for param in self.recognizer.module.FeatureExtraction.parameters():
            param.requires_grad = not freeze
        state = "Frozen" if freeze else "Unfrozen"
        print(f"Backbone (FeatureExtraction) is now {state}")

def train(epochs=100, batch_size=16, lr=0.0001, warmup_epochs=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data
    labels_path = 'labels.csv'
    img_dir = 'zdjecia'
    alphabet = get_alphabet(labels_path)
    nclass = len(alphabet) + 1 # +1 for blank
    
    # Transform with augmentation for training
    transform_train = get_transform(img_h=32, img_w=128, augment=True)
    transform_val = get_transform(img_h=32, img_w=128, augment=False)
    
    # Since we use random_split later, we handle transforms carefully
    full_dataset = OCRDataset(labels_path, img_dir, alphabet, transform=None)
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    # Custom wrapper to apply transforms to subsets
    class TransformedSubset(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        def __getitem__(self, idx):
            x, y, z = self.subset[idx]
            # Since dataset transform was None, x is Image
            if self.transform:
                x = self.transform(x)
            return x, y, z
        def __len__(self):
            return len(self.subset)
            
    train_loader = DataLoader(TransformedSubset(train_subset, transform_train), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(TransformedSubset(val_subset, transform_val), batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    # Model
    print("Loading pre-trained EasyOCR model...")
    model = EasyOCRModel(nclass).to(device)
    
    # Freeze backbone initially
    model.set_freeze_backbone(True)
    
    # Loss and Optimizer
    criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
    # Re-filter parameters as requires_grad has changed
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        # Stage Transition: Unfreeze backbone after warmup
        if epoch == warmup_epochs:
            model.set_freeze_backbone(False)
            # Re-initialize optimizer to include all parameters
            optimizer = optim.Adam(model.parameters(), lr=optimizer.param_groups[0]['lr'])
            # Re-initialize scheduler with new optimizer
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)
            print("Switched to full model fine-tuning.")

        model.train()
        train_loss = 0
        for i, (images, targets, target_lengths) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")):
            images = images.to(device)
            targets = targets.to(device)
            
            # Forward
            preds = model(images, None) # [B, W, C]
            # EasyOCR model might return [B, W, C], CTCLoss expects [W, B, C]
            preds = preds.permute(1, 0, 2)
            
            preds_size = torch.IntTensor([preds.size(0)] * images.size(0))
            loss = criterion(preds.log_softmax(2), targets, preds_size, target_lengths.view(-1))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, targets, target_lengths in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                preds = model(images, None).permute(1, 0, 2)
                preds_size = torch.IntTensor([preds.size(0)] * images.size(0))
                loss = criterion(preds.log_softmax(2), targets, preds_size, target_lengths.view(-1))
                val_loss += loss.item()
        
        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        scheduler.step(avg_val)
        
        print(f"Epoch {epoch+1}: Train loss: {avg_train:.4f}, Val loss: {avg_val:.4f}, LR: {optimizer.param_groups[0]['lr']}")
        
        if avg_val < best_loss:
            best_loss = avg_val
            torch.save({
                'model_state_dict': model.state_dict(),
                'alphabet': alphabet,
                'nclass': nclass
            }, 'easyocr_finetuned.pth')
            print("Saved best model.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.0001)
    args = parser.parse_args()
    train(epochs=args.epochs, warmup_epochs=args.warmup, lr=args.lr)
