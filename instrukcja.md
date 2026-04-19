# Instrukcja obsługi systemu OCR (Fine-tuning EasyOCR)

Ten projekt zawiera kompletny system do rozpoznawania polskiego pisma odręcznego, oparty na zaawansowanym modelu **EasyOCR** z dodatkowym fine-tuningiem, preprocessingiem obrazu oraz inteligentną korektą słownikową.

## 1. Wymagane biblioteki
Upewnij się, że masz zainstalowane wszystkie zależności:
```powershell
pip install torch torchvision torchaudio
pip install easyocr opencv-python Pillow pandas tqdm pyspellchecker
```

## 2. Struktura plików
*   `train_easyocr.py` – Główny skrypt treningowy (ładowanie wag, fine-tuning).
*   `predict_easyocr.py` – Skrypt do rozpoznawania tekstu na zdjęciach.
*   `data_utils.py` – Funkcje pomocnicze: ładowanie danych, CLAHE (kontrast), augmentacja.
*   `prepare_easyocr_data.py` – Skrypt przygotowujący listy plików do treningu.
*   `labels.csv` – Plik źródłowy z nazwami plików i transkrypcją.
*   `zdjecia/` – Katalog zawierający obrazy `.jpg`.

## 3. Przygotowanie danych
Przed pierwszym treningiem uruchom skrypt przygotowujący dane:
```powershell
python prepare_easyocr_data.py
```
Skrypt ten utworzy folder `easyocr_data/` z listami plików oraz zidentyfikuje alfabet w Twoim zbiorze.

## 4. Trenowanie modelu (Fine-tuning)
Aby dostosować model do swojego pisma, uruchom skrypt treningowy. Wykorzystuje on Twoją kartę graficzną (CUDA).

```powershell
python train_easyocr.py --epochs 100 --warmup 10 --lr 0.0001
```
*   `--epochs`: Całkowita liczba epok.
*   `--warmup`: Liczba epok, w których trenowana jest tylko "głowa" modelu (zamrożony ResNet).
*   `--lr`: Tempo uczenia (Learning Rate).

Najlepszy model zostanie zapisany jako **`easyocr_finetuned.pth`**.

## 5. Rozpoznawanie tekstu (Predykcja)
Aby rozpoznać tekst na zdjęciu, użyj skryptu predykcji. Skrypt automatycznie poprawi drobne błędy na podstawie słownika stworzonego z Twojego pliku `labels.csv`.

```powershell
python predict_easyocr.py zdjecia/nazwa_pliku.jpg
```

**Wyniki zostaną wyświetlone w dwóch formach:**
1.  **Raw Prediction**: Wynik prosto z modelu.
2.  **Corrected Prediction**: Wynik po weryfikacji ze słownikiem (zazwyczaj dokładniejszy).

## 6. Kluczowe funkcje systemu
*   **Preprocessing (CLAHE)**: System automatycznie wyrównuje kontrast obrazu, co ułatwia czytanie liter na brudnym tło.
*   **Augmentacja**: Podczas treningu obrazy są losowo obracane, zniekształcane (ElasticTransform) i szumione, aby model był odporny na słabą jakość zdjęć.
*   **Korekta Słownikowa**: Dzięki `pyspellchecker` model potrafi domyślić się brakującej litery (np. zamiana `serc` na `sercu`), jeśli słowo występuje w Twoim zbiorze danych.

## 7. Rozwiązywanie problemów
*   **FileNotFoundError**: Upewnij się, że podajesz pełną ścieżkę do pliku wraz z rozszerzeniem (np. `.jpg`).
*   **CUDA out of memory**: Jeśli zabraknie pamięci na karcie graficznej, zmniejsz `batch_size` w pliku `train_easyocr.py` (domyślnie 32).
*   **Słaba celność**: Zwiększ liczbę epok treningu lub dodaj więcej przykładów do `labels.csv`.
