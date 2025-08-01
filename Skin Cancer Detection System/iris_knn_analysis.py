import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from math import sqrt
from random import shuffle

# 1. Add two more countries to the list
countries = ["USA", "India", "Australia", "UK", "Canada", "Germany"]
countries.extend(["France", "Japan"])  # Adding two more countries
print("Updated list of countries:", countries)

# 2. Create a DataFrame from a dictionary
data = {
    "Country": ["USA", "India", "Australia", "UK", "Canada", "Germany", "France", "Japan"],
    "Capital": ["Washington, D.C.", "New Delhi", "Canberra", "London", "Ottawa", "Berlin", "Paris", "Tokyo"],
    "Population (Millions)": [331, 1391, 25, 67, 38, 83, 67, 126]
}
df = pd.DataFrame(data)
print("\nDataFrame from dictionary:\n", df)

# 3. Load iris dataset without using sklearn modules and display stats
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"]
iris = pd.read_csv(url, header=None, names=columns)

# Display top 5 and bottom 5 elements and check dimensions
print("\nTop 5 elements of the iris dataset:\n", iris.head())
print("\nBottom 5 elements of the iris dataset:\n", iris.tail())
print("\nDimensions of the iris dataset:", iris.shape)

# 4. Generate a histogram to understand the distribution of a numerical variable
plt.figure(figsize=(8, 6))
plt.hist(iris["sepal_length"], bins=15, color='skyblue', edgecolor='black')
plt.title("Distribution of Sepal Length in the Iris Dataset")
plt.xlabel("Sepal Length")
plt.ylabel("Frequency")
plt.show()

# 5. Split the dataset into training and testing sets (80% training, 20% testing)
def train_test_split(data, test_size=0.2):
    shuffled_data = data.sample(frac=1).reset_index(drop=True)  # Shuffle the dataset
    split_index = int((1 - test_size) * len(data))
    return shuffled_data[:split_index], shuffled_data[split_index:]

train_data, test_data = train_test_split(iris, test_size=0.2)
print("\nTraining set size:", train_data.shape)
print("Testing set size:", test_data.shape)

# 6. Implement K-Nearest Neighbors (KNN) algorithm on the iris dataset and find accuracy
def euclidean_distance(row1, row2):
    return sqrt(sum((row1[i] - row2[i]) ** 2 for i in range(len(row1)-1)))

def knn(train, test_row, k):
    distances = [(train_row, euclidean_distance(test_row, train_row[:-1])) for train_row in train.values]
    distances.sort(key=lambda x: x[1])
    neighbors = [dist[0][-1] for dist in distances[:k]]
    most_common = Counter(neighbors).most_common(1)
    return most_common[0][0]

def knn_predict(train, test, k):
    predictions = []
    for _, test_row in test.iterrows():
        label = knn(train, test_row[:-1], k)
        predictions.append(label)
    return predictions

# KNN Accuracy calculation
k = 5  # Choosing k=5 for K-Nearest Neighbors
train_labels = train_data.iloc[:, -1].values
test_labels = test_data.iloc[:, -1].values
predictions = knn_predict(train_data, test_data, k)

accuracy = sum(predictions[i] == test_labels[i] for i in range(len(test_labels))) / len(test_labels)
print("\nKNN Accuracy on the iris dataset:", accuracy * 100, "%")