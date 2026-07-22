# Fashion MNIST Product Classification

A full-stack application for classifying fashion products using deep learning with a Flask backend and React frontend.

## 📋 Project Overview

This project implements a Fashion MNIST product classifier using a trained neural network model. It includes:
- **Backend**: Flask API for model inference
- **Frontend**: React + Vite web interface
- **Model**: Pre-trained PyTorch/scikit-learn classifier
- **Dataset**: Fashion MNIST dataset with 70,000 training samples

## 🏗️ Project Structure

```
.
├── app.py                          # Flask backend server
├── product_classification.ipynb    # Jupyter notebook with model training
├── best_product_classifier.pth     # Trained PyTorch model
├── best_product_classifier.pkl     # Trained scikit-learn model
├── Data/                           # Fashion MNIST dataset
│   ├── fashion-mnist_train.csv
│   ├── fashion-mnist_test.csv
│   ├── train-images-idx3-ubyte
│   ├── train-labels-idx1-ubyte
│   ├── t10k-images-idx3-ubyte
│   └── t10k-labels-idx1-ubyte
└── frontend/                       # React + Vite web application
    ├── src/
    ├── public/
    ├── index.html
    └── package.json
```

## 🚀 Getting Started

### Backend Setup

1. Install Python dependencies:
```bash
pip install flask torch scikit-learn numpy pandas
```

2. Start the Flask server:
```bash
python app.py
```

The API will be available at `http://localhost:5000`

### Frontend Setup

1. Navigate to the frontend directory:
```bash
cd frontend
```

2. Install dependencies:
```bash
npm install
```

3. Start the development server:
```bash
npm run dev
```

The frontend will be available at `http://localhost:5173`

## 📊 Model Details

- **Architecture**: Deep Neural Network (PyTorch/scikit-learn)
- **Input**: 28x28 grayscale images
- **Output**: 10 classes (clothing categories)
- **Classes**: T-shirt/Top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle Boot

## 🎯 Features

- Image classification with pre-trained model
- REST API endpoints for predictions
- Interactive web interface
- Real-time classification results
- Model training notebook included

## 📝 API Endpoints

- `POST /predict` - Classify an image
- `GET /health` - Health check

## 🔧 Technologies

- **Backend**: Flask, PyTorch, scikit-learn
- **Frontend**: React, Vite, CSS
- **Data**: Fashion MNIST
- **Version Control**: Git, Git LFS

## 📚 References

- [Fashion MNIST Dataset](https://github.com/zalandoresearch/fashion-mnist)
- [PyTorch Documentation](https://pytorch.org/)
- [Flask Documentation](https://flask.palletsprojects.com/)

## 👤 Author

Karan Dubey

## 📄 License

This project is open source and available under the MIT License.
