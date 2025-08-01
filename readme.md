# Iris Dataset Analysis and K-Nearest Neighbors (KNN) Classification

This project explores the classic Iris dataset using Python. It includes data loading, basic exploratory analysis, visualization, manual implementation of the K-Nearest Neighbors (KNN) algorithm, and evaluation of classification accuracy.

---

## 📁 Project Structure

```
iris_knn_analysis/
├── iris_knn_analysis.py            # Full script: data load, explore, custom KNN
├── iris_data_split.py              # Script to split iris data using sklearn
├── iris_data_visualization.py      # Script for plotting histograms
├── iris.csv                        # Local copy of the Iris dataset (optional)
├── README.md                       # Project documentation (this file)
```

---

## 📌 Features

- ✅ Load the Iris dataset (via URL, local CSV, and `sklearn.datasets`)
- ✅ Display dataset structure and basic statistics
- ✅ Visualize the distribution of features with histograms
- ✅ Split dataset into training and testing sets
- ✅ Manually implement the **K-Nearest Neighbors (KNN)** algorithm using Euclidean distance
- ✅ Evaluate accuracy of predictions on test data

---

## 📊 Dataset Description

The [Iris dataset](https://archive.ics.uci.edu/ml/datasets/iris) contains 150 instances of iris flowers. Each instance has:

- 4 numerical features:
  - Sepal Length (cm)
  - Sepal Width (cm)
  - Petal Length (cm)
  - Petal Width (cm)
- 1 categorical class:
  - `Iris-setosa`
  - `Iris-versicolor`
  - `Iris-virginica`

---

## 🚀 How to Run

### 1. Clone the repository or download the files

```bash
git clone https://github.com/your-username/iris-knn-analysis.git
cd iris-knn-analysis
```

### 2. Install dependencies

```bash
pip install pandas matplotlib numpy
```

> `sklearn` is optional if you're only using `load_iris()` in the 4th script.

### 3. Run the full pipeline

```bash
python iris_knn_analysis.py
```

### 4. (Optional) Run parts independently:

```bash
python iris_data_visualization.py
python iris_data_split.py
```

---

## 📈 Visualization

The project includes histograms of sepal length to understand the distribution of the data.

Example:

&#x20;*(Add this if you save a figure)*

---

## 🤖 K-Nearest Neighbors (KNN)

This project implements a **custom version** of KNN from scratch:

- Calculates Euclidean distances
- Picks the `k` closest neighbors
- Returns the most common class

You can adjust `k` in the script:

```python
k = 5  # Change this value to experiment
```

---

## ✅ Accuracy

Accuracy is calculated as:

```
Accuracy = Correct Predictions / Total Predictions
```

Results are printed after classification.

---

## 📚 Learning Objectives

- Understand how machine learning classification works
- Practice implementing algorithms from scratch
- Work with real-world datasets
- Learn data splitting, visualization, and performance evaluation

---

## 📌 References

- [UCI Machine Learning Repository – Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris)
- [scikit-learn documentation](https://scikit-learn.org/)
- [Pandas documentation](https://pandas.pydata.org/)
- [Matplotlib documentation](https://matplotlib.org/)

---

## 🧑‍💻 Author

Your Name – [GitHub Profile](https://github.com/your-username)

---

## 📝 License

This project is open-source and available under the MIT License.

