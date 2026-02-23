import pandas as pd
from sklearn.datasets import load_iris
import os

def generate_data():
    # Load dataset
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    
    # Map target numbers to species names for better readability
    target_names = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
    df['species'] = df['target'].map(target_names)
    df = df.drop(columns=['target'])
    
    # Save to data folder
    output_path = os.path.join('data', 'iris.csv')
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")

if __name__ == "__main__":
    generate_data()
