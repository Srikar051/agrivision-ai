# AgriVision AI — starter implementation

Image-only plant leaf disease classification and decision-support web app.

## What this version actually implements
- Upload a leaf image in the browser (no text/voice input).
- EfficientNet-B0 transfer-learning training script.
- Top-3 class predictions and a confidence-based caution message.
- Curated, rule-based advisory text in English, Hindi, and Telugu.
- Grad-CAM heatmap generation for the predicted class.
- FastAPI backend and HTML/CSS interface.

## What it does NOT claim
- It does not predict future disease outbreaks, quantify disease severity, or replace an agricultural expert.
- The confidence score is a model score, not a calibrated probability.
- Recommendations are general educational guidance; validate them with a local agriculture expert before applying chemicals.
- Model performance depends on the dataset and how well it represents real field images.

## 1. Requirements
- Python 3.10 or 3.11 recommended.
- Internet access once to install packages and download the dataset.
- Windows PowerShell commands are shown below. macOS/Linux commands are similar.

## 2. Create and activate a virtual environment (Windows PowerShell)
From the folder containing this README:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run this in the current terminal only:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Check Python:
```powershell
python --version
python -c "import torch, torchvision, fastapi; print('torch', torch.__version__); print('torchvision', torchvision.__version__)"
```

## 3. Put the dataset in the required folder layout
This starter expects an ImageFolder-style dataset already split into `train` and `val`:

```text
dataset/
  train/
    Tomato_Early_Blight/
    Tomato_Late_Blight/
    Tomato_Healthy/
    Potato_Early_Blight/
    Potato_Late_Blight/
    Potato_Healthy/
  val/
    Tomato_Early_Blight/
    Tomato_Late_Blight/
    Tomato_Healthy/
    Potato_Early_Blight/
    Potato_Late_Blight/
    Potato_Healthy/
```

Put the matching leaf images inside each class folder. The exact folder names are the class labels. Do not put all images in one folder.

### Dataset source
Use the PlantVillage dataset from its official/project source or a reputable repository. Check the dataset's license/terms and cite the actual source/version you use in your report. PlantVillage versions have different folder names; map/copy only the six classes above into this layout. Do not rename a disease incorrectly just to match a folder name.

Suggested class mapping:
- Tomato___Early_blight → Tomato_Early_Blight
- Tomato___Late_blight → Tomato_Late_Blight
- Tomato___healthy → Tomato_Healthy
- Potato___Early_blight → Potato_Early_Blight
- Potato___Late_blight → Potato_Late_Blight
- Potato___healthy → Potato_Healthy

Keep the split at the image level and avoid putting duplicate/near-identical images in both train and validation sets. A separate test set is recommended for final reporting; validation results are not test results.

## 4. Train the model
After adding data to `dataset/train` and `dataset/val`:

```powershell
python training/train.py --epochs 8 --batch-size 16
```

Optional arguments:
```powershell
python training/train.py --help
```

The script saves:
- `models/plant_disease_model.pth`
- `models/classes.json`

If your computer runs out of memory, try `--batch-size 8`. First training may take a while. The script uses a pretrained EfficientNet-B0 and may need to download its pretrained weights once.

## 5. Run the web application
In the same activated virtual environment, after training completes:

```powershell
uvicorn app.main:app --reload
```

Open this URL in your browser:
http://127.0.0.1:8000

Stop the server with `Ctrl+C`.

The app will show a clear message if the trained model files are missing. You must train a model before diagnosis works.

## 6. Quick project checks
```powershell
python -m compileall app training
```

Check that the expected model files exist:
```powershell
Test-Path models/plant_disease_model.pth
Test-Path models/classes.json
```

## Folder structure
```text
AgriVisionAI/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── predictor.py
│   ├── gradcam.py
│   ├── recommendations.py
│   └── translations.py
├── dataset/
│   └── README.md
├── models/
│   └── .gitkeep
├── static/
│   └── style.css
├── templates/
│   └── index.html
├── training/
│   ├── __init__.py
│   └── train.py
├── requirements.txt
└── README.md
```

## Troubleshooting
- `No module named app`: run Uvicorn from the project root, not from inside `app/`.
- Missing model files: complete training first.
- `torch` / `torchvision` installation error: check your Python version and install a compatible PyTorch/torchvision pair from the official PyTorch install selector.
- CUDA out-of-memory: rerun training with `--batch-size 8`; CPU training works but may be slow.
- Poor real-world predictions: this starter is trained on a limited set of classes and controlled images. Do not present it as field-validated without testing it on independent field photographs.
