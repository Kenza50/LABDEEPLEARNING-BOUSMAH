# LAB 1: Deep Learning Models Deployment

This folder contains all the files for Lab 1, including ANN, CNN, LSTM, and RNN models with multiple deployment options.

## Directory Structure

```
LAB 1/
├── data/                    # Datasets
│   └── fruitsdataset/
├── models/                  # Trained models
│   ├── ann_model.keras
│   ├── cnn_model.keras
│   ├── lstm_model.keras
│   ├── rnn_model.keras
│   ├── scaler.pkl
│   └── class_names.json
├── scripts/                 # Training scripts
│   ├── train_ann.py
│   ├── train_cnn.py
│   ├── train_lstm.py
│   └── train_rnn.py
├── notebooks/               # Jupyter notebooks
├── legacy/                  # Legacy scripts
└── deploy/                  # Deployment files
    ├── streamlit/
    ├── fastapi/
    └── django/
```

## Training Models

Before deploying, you need to train the models:

```bash
# Navigate to the scripts directory
cd scripts

# Train ANN (Fashion MNIST)
python train_ann.py

# Train CNN (Fruits dataset)
python train_cnn.py

# Train LSTM (Stock prices)
python train_lstm.py

# Train RNN (Stock prices)
python train_rnn.py
```

Models will be saved in the `models/` directory.

## Deployment Options

### 1. Streamlit (Interactive Web App)

```bash
cd deploy/streamlit
streamlit run app.py
```

The app will open at `http://localhost:8501`

Features:
- Select different models (ANN, CNN, LSTM, RNN)
- Upload images for classification
- Enter data for stock price prediction

### 2. FastAPI (REST API)

```bash
cd deploy/fastapi
uvicorn main:app --reload
```

API will be available at `http://localhost:8000`

Interactive docs: `http://localhost:8000/docs`

**Endpoints:**
- `POST /predict/ann` - Fashion MNIST classification
- `POST /predict/cnn` - Fruits classification
- `POST /predict/lstm` - Stock price prediction
- `POST /predict/rnn` - Stock price prediction

### 3. Django (REST API)

```bash
cd deploy/django
python manage.py migrate
python manage.py runserver
```

API will be available at `http://localhost:8000/api/`

**Endpoints:**
- `POST /api/predict/ann` - Fashion MNIST classification
- `POST /api/predict/cnn` - Fruits classification
- `POST /api/predict/lstm` - Stock price prediction
- `POST /api/predict/rnn` - Stock price prediction

## Requirements

```bash
pip install tensorflow keras numpy pillow matplotlib pandas scikit-learn joblib streamlit fastapi uvicorn django djangorestframework
```

See individual deployment folders for specific requirements.

## Model Details

### ANN (Artificial Neural Network)
- Dataset: Fashion MNIST
- Input: 28x28 grayscale images
- Classes: 10 (clothing items)

### CNN (Convolutional Neural Network)
- Dataset: Fruits
- Input: 100x100 RGB images
- Classes: Multiple fruit types

### LSTM (Long Short-Term Memory)
- Dataset: Stock prices (TATA Global)
- Input: 60 timesteps of historical prices
- Output: Next day price prediction

### RNN (Recurrent Neural Network)
- Dataset: Stock prices (TATA Global)
- Input: 60 timesteps of historical prices
- Output: Next day price prediction
- Note: Converted from LSTM using SimpleRNN layers
