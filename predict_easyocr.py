import os
import torch
import torch.nn as nn
from PIL import Image
from data_utils import get_transform
import sys
from train_easyocr import EasyOCRModel
from spellchecker import SpellChecker

def decode_predictions(preds, alphabet):
    """Greedy decoding of CTC predictions."""
    # preds: [B, W, C]
    _, max_indices = torch.max(preds, 2) # [B, W]
    idx_to_char = {i + 1: char for i, char in enumerate(alphabet)}
    
    results = []
    for i in range(max_indices.size(0)):
        res = []
        prev_idx = -1
        for idx in max_indices[i]:
            idx = idx.item()
            if idx != 0 and idx != prev_idx:
                res.append(idx_to_char.get(idx, '?'))
            prev_idx = idx
        results.append("".join(res))
    return results

def correct_text(text, spell):
    """Refine OCR output using Polish dictionary."""
    if not text: return text
    # Try to find the closest word
    corrected = spell.correction(text)
    return corrected if corrected else text

def predict(image_path, model_path='najlepszymodel.pth', labels_path='labels.csv'):
    # Load model info
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(model_path, map_location=device)
    alphabet = checkpoint['alphabet']
    nclass = checkpoint['nclass']
    
    # Init model
    model = EasyOCRModel(nclass).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load image
    transform = get_transform(img_h=32, img_w=128, augment=False)
    image = Image.open(image_path).convert('L')
    image = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        preds = model(image, None) # [B, W, C]
        results = decode_predictions(preds, alphabet)
    
    # Dictionary correction from labels.csv
    spell = SpellChecker(language=None) # Start empty
    words = []
    if os.path.exists(labels_path):
        # Using manual parsing to handle extra commas (error in line 454)
        with open(labels_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines[1:]: # Skip header
                line = line.strip()
                if not line: continue
                parts = line.split(',', 1)
                if len(parts) == 2:
                    transcription = parts[1].strip()
                    words.extend(transcription.lower().split())
        spell.word_frequency.load_words(list(set(words)))
    raw_text = results[0]
    corrected_text = correct_text(raw_text.lower(), spell) if words else raw_text
    return raw_text, corrected_text

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict_easyocr.py <image_path>")
    else:
        raw, corrected = predict(sys.argv[1])
        print(f"Raw Prediction: {raw}")
        print(f"Corrected Prediction: {corrected}")
        
# Note: Since EasyOCRModel initializes a Reader, it might download weights on first run.
