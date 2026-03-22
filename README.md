# Chest X-ray Disease Detection Web App

An AI-powered medical imaging web application for detecting:

- **Normal**
- **Pneumonia**
- **Tuberculosis**

from chest X-ray images using a trained deep learning model.

## Features

- Upload X-ray images (`.png`, `.jpg`, `.jpeg`, `.webp`)
- AI prediction with confidence score
- Grad-CAM visualization
- Suspected lesion region highlighting
- Medical-style Flask web interface

## Tech Stack

- Python
- TensorFlow / Keras
- Flask
- OpenCV
- NumPy
- Pillow

## Project Structure

```bash
.
├── app.py
├── trained_model.keras
├── requirements.txt
├── templates/
│   └── index.html
├── uploads/
└── static/