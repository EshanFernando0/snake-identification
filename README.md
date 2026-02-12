# Snake Identification API

A TensorFlow/Keras-based snake identification model exposed via a simple API. Deployed on Azure.

## Features
- Image upload endpoint classifies snake species
- Uses pretrained model weights (`models/snake_model.h5` or `.keras`)
- Includes `class_mapping.json` for label translations

## Project Structure
```
.
├── src/app.py
├── assets/class_mapping.json
├── models/snake_model.h5
├── notebooks/
├── deployment/azure/
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

## Setup

### 1) Create and activate a virtual environment
```
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2) Install dependencies
```
pip install -r requirements.txt
```

### 3) Run locally
```
python src/app.py
```
Then visit `http://localhost:8000` (or whatever port your app uses).

## Notebooks
Jupyter notebooks live under `notebooks/`. Outputs should be stripped on commit (see `.gitattributes` + nbstripout).

## Models
Model weights are stored under `models/`. For large files, use Git LFS or host externally (Azure Blob) and download at runtime.

## Deployment
Azure deployment files and instructions live under `deployment/azure/`. Add your publish profile secrets to GitHub repository secrets for CI/CD if you set up workflows.

## License
Choose a license (e.g., MIT) and add it to `LICENSE`.