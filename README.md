# ISL Detection (Streamlit)

A Streamlit web app for predicting Indian Sign Language (ISL) alphabet gestures (A-Z) from an uploaded image or camera capture.

## Project Structure

- `app.py` - Streamlit application
- `isl_model_v1.h5` - Trained TensorFlow/Keras model used by the app
- `train_isl_model.ipynb` - Notebook used for model training/experiments

## Features

- Upload gesture image (`jpg`, `jpeg`, `png`) or capture from webcam
- Automatic preprocessing:
  - RGB conversion
  - Aspect-ratio-safe resize
  - Padding to `128x128`
  - Mild sharpening
- Predicts ISL letter from `A` to `Z`
- Clean, modern UI

## Requirements

- Python 3.9+ (recommended)
- Pip

Python packages:

- `streamlit`
- `tensorflow`
- `numpy`
- `Pillow`

## Setup

1. Clone the repository:

```bash
git clone https://github.com/ritesh-raushan/ISL-Detection-System.git
cd ISL-Detection-System
```

2. Create and activate a virtual environment:

Windows PowerShell:

```powershell
python -m venv venv
\venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install streamlit tensorflow numpy pillow
```

## Run the App

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`).

## Usage

1. Choose input method from sidebar:
   - `Upload Image`
   - `Take Photo`
2. Provide an image.
3. Click `Analyze Gesture`.
4. View the predicted ISL alphabet label.

## Notes

- Ensure `isl_model_v1.h5` is present in the project root.
- If webcam capture does not appear, check browser camera permissions.
