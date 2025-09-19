# --------------------------------------------
# Ubuntu Data Analysis Assignment
# Author: [Your Name]
# Objective: Load, analyze, and visualize data
# --------------------------------------------

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# --------------------------------------------
# Task 1: Load and Explore the Dataset
# --------------------------------------------

try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # DataFrame containing features + target
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))  # add species names

    print("✅ Dataset successfully loaded.\n")

    # Display first few rows
    print("First 5 rows of the dataset:")
    print(df.head(), "\n")

    # Check dataset info
    print("Dataset Info:")
    print(df.info(), "\n")

    # Check for missing values
    print("Missing values per column:")
    print(df.isnull().sum(), "\n")

    # Cleaning (Iris dataset has no missing values, but we show the process)
    df = df.dropna()

except FileNotFoundError:
    print("⚠️ Error: Dataset file not found.")
except Exception as e:
    print(f"⚠️ An error occurred while loading the dataset: {e}")

# --------------------------------------------
# Task 2: Basic Data Analysis
# --------------------------------------------

print("\n📊 Basic Statistics of Numerical Columns:")
print(df.describe(), "\n")

# Grouping: Average measurements per species
grouped = df.groupby("species").mean()
print("Average values per species:")
print(grouped, "\n")

# Observations
print("🔎 Observations:")
print("- Setosa generally has smaller petal length/width than other species.")
print("- Virginica tends to have the largest measurements overall.")
print("- Versicolor is intermediate between Setosa and Virginica.\n")

# --------------------------------------------
# Task 3: Data Visualization
# --------------------------------------------

# 1. Line Chart (trend over index, just as demo)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df['sepal length (cm)'], label="Sepal Length", color="blue")
plt.plot(df.index, df['petal length (cm)'], label="Petal Length", color="green")
plt.title("Line Chart: Sepal vs Petal Length over Index")
plt.xlabel("Sample Index")
plt.ylabel("Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart (average petal length per species)
plt.figure(figsize=(6, 5))
sns.barplot(x="species", y="petal length (cm)", data=df, palette="Set2")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal length)
plt.figure(figsize=(6, 5))
plt.hist(df["sepal length (cm)"], bins=15, color="orange", edgecolor="black")
plt.title("Histogram of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (Sepal Length vs Petal Length)
plt.figure(figsize=(6, 5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="Set1")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# --------------------------------------------
# Final Observations
# --------------------------------------------

print("\n📌 Final Findings:")
print("- Data is clean with no missing values.")
print("- Descriptive statistics highlight clear differences in features among species.")
print("- Visualizations show Setosa is distinctly separated from other species in petal size.")
print("- Scatter plot suggests petal length is a strong distinguishing feature.")
