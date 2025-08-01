from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris()
data = pd.DataFrame(iris.data, columns=iris.feature_names)

def train_test_split(data, test_size=0.2):
    shuffled_data = data.sample(frac=1).reset_index(drop=True)
    split_index = int((1 - test_size) * len(data))
    return shuffled_data[:split_index], shuffled_data[split_index:]

train_data, test_data = train_test_split(data, test_size=0.2)

print("\nTraining set size:", train_data.shape)
print("Testing set size:", test_data.shape)