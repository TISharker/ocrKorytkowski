import os
import random

def prepare_easyocr_data(csv_path, img_dir, out_dir='easyocr_data'):
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    
    # Read labels
    data = []
    alphabet = set()
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines[1:]: # Skip header
            line = line.strip()
            if not line: continue
            parts = line.split(',', 1)
            if len(parts) == 2:
                img_file = parts[0].strip()
                transcription = parts[1].strip()
                img_path = os.path.join(img_dir, img_file)
                if os.path.exists(img_path):
                    # Format: full_path \t transcription
                    data.append(f"{os.path.abspath(img_path)}\t{transcription}")
                    for char in transcription:
                        alphabet.add(char)
    
    # Split data
    random.seed(42)
    random.shuffle(data)
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    
    # Save lists
    with open(os.path.join(out_dir, 'train_gt.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(train_data))
    
    with open(os.path.join(out_dir, 'val_gt.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(val_data))
        
    # Save alphabet
    with open(os.path.join(out_dir, 'alphabet.txt'), 'w', encoding='utf-8') as f:
        f.write(''.join(sorted(list(alphabet))))
            
    print(f"Dane przygotowane w folderze: {out_dir}/")
    print(f"Liczba próbek - Trening: {len(train_data)}, Walidacja: {len(val_data)}")
    print(f"Rozmiar alfabetu: {len(alphabet)}")

if __name__ == "__main__":
    prepare_easyocr_data('labels.csv', 'zdjecia')
