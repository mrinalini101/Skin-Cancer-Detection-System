iris_df = pd.read_csv('/content/iris.csv', header=None, names=["sepal_length", "sepal_width", "petal_length", "petal_width", "class"])

print("\nTop 5 elements of the iris dataset:\n", iris_df.head())
print("\nBottom 5 elements of the iris dataset:\n", iris_df.tail())
print("\nDimensions of the iris dataset:", iris_df.shape)