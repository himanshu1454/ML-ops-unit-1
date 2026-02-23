# MLOps Unit 1: End-to-End ML Project

This project demonstrates a simple MLOps workflow, including dataset preparation, model training, evaluation, and model serialization.

## Project Objective
The goal is to build a basic ML pipeline for the Iris classification task using a standard project structure.

## Dataset
The project uses the **Iris Dataset**, which contains 150 samples of three iris species (Setosa, Versicolor, and Virginica). Four features are used for classification:
- Sepal length
- Sepal width
- Petal length
- Petal width

The dataset is stored in `data/iris.csv`.

## Folder Structure
```
mlops-unit1/
├── data/           # Folder for datasets (includes iris.csv)
├── src/            # Folder for Python scripts (train.py, generate_data.py)
├── models/         # Folder to save trained models (.joblib)
├── requirements.txt # Python dependencies
└── README.md       # Project documentation
```

## How to Run the Project

### 1. Install Dependencies
Ensure you have Python installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Generate Data (Optional)
The data is already provided, but you can regenerate it using:
```bash
python src/generate_data.py
```

### 3. Run Training
Train the model and see evaluation metrics:
```bash
python src/train.py
```

### 4. Check Results
- Evaluation metrics (Accuracy, Precision, Recall, F1) will be printed to the console.
- The trained model will be saved as `models/iris_model.joblib`.

## GitHub Ready
This project includes a `.gitignore` to keep binary models and large data files out of your repository while keeping the necessary sample data.
