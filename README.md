# EchoSense - Deep Learning Audio Recognition

EchoSense is a desktop-friendly web app built with Streamlit and PyTorch. It classifies audio using a **CNN created and trained from scratch**. It does not load a pretrained audio model or pretrained CNN weights.

## 1. Project contents

- `app.py` - Streamlit interface for uploading/recording audio, prediction, and training.
- `src/model.py` - the CNN architecture (kept simple and trained from scratch).
- `src/audio_utils.py` - audio loading and Log-Mel Spectrogram feature extraction.
- `src/train.py` - training, data splitting, and final test evaluation.
- `dataset/` - one subfolder per sound class.
- `models/echosense_cnn.pt` - saved model checkpoint.
- `models/evaluation/` - generated test metrics and reports after training.

## 2. Requirements

- Windows 10/11 recommended.
- Python 3.10, 3.11, or 3.12 recommended.
- Internet connection for installing Python packages.

## 3. Installation (Windows)

Open Command Prompt in this project folder and run:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, use Command Prompt, or run the Python commands using your installed Python interpreter.

## 4. Run the application

Double-click `run_echoSense.bat`, or run:

```bash
python -m streamlit run app.py
```

Streamlit will print a local address (usually `http://localhost:8501`) and open the app in your browser.

## 5. Dataset folder structure

Put audio files inside a folder named after their class. For example:

```text
dataset/
  cat/
    cat_001.wav
  dog/
    dog_001.wav
  human/
    human_001.wav
```

Supported formats: WAV, MP3, OGG, FLAC, M4A, and AIFF. Use multiple varied recordings per class. The app needs at least two class folders, and the training split needs at least three files in each class; more data is strongly recommended.

The dataset currently included in this archive has these folders and file counts:

| Class | Audio files |
|---|---:|
| human | 969 |
| siren | 273 |
| dog | 199 |
| cat | 169 |
| cow | 117 |
| **Total** | **1,727** |

## 6. Train and test

1. Open the **Train Model** tab.
2. Keep the default settings for the first run (25 epochs, batch size 16, learning rate 0.001).
3. Click **Start Training** and wait for completion.
4. Training splits each class into approximately **70% training, 15% validation, and 15% test**. The split is stratified, so each set contains examples from every class.
5. The model checkpoint with the best validation accuracy is restored and evaluated once on the held-out test set.

The test set is not used to update model weights or choose the best epoch. Do not use test results to tune the model repeatedly; use validation results for development and reserve the test result for final evaluation.

## 7. Evaluation outputs

After training, the app shows Test Accuracy, weighted Precision, weighted Recall, and weighted F1-Score. Detailed files are saved in `models/evaluation/`:

- `test_metrics.json` - summary metrics.
- `classification_report.txt` - per-class precision, recall, F1-score, and sample counts.
- `confusion_matrix.png` - actual-vs-predicted class matrix.
- `test_predictions.csv` - actual and predicted label for each test sample.

Metrics are measurements on this dataset's held-out test split. They do not guarantee the same accuracy on every real-world recording. A class with fewer or less varied recordings may perform worse.

## 8. Model architecture

The CNN in `src/model.py` is defined directly in this project using ordinary PyTorch layers: convolution, batch normalization, ReLU, max pooling, adaptive average pooling, dropout, and fully connected layers. Its weights are initialized and learned during this project's training; no pretrained model is downloaded.

Audio is converted into a 64-band Log-Mel Spectrogram before it is passed to the CNN.

## 9. Important notes

- Train the model again after changing the dataset.
- Keep the dataset folder names consistent with the labels you want the model to predict.
- The model can only recognize classes represented in its training data.
- A confidence score is not proof that a prediction is correct.
