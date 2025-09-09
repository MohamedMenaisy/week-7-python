# Import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# For error handling
import sys

# Task 1: Load and Explore the Dataset

try:
    # Load the Iris dataset from sklearn
    iris_data = load_iris()
    df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)
    df['species'] = pd.Categorical.from_codes(iris_data.target, iris_data.target_names)
    
    print("First 5 rows of the dataset:")
    print(df.head())

    print("\nData types and missing values:")
    print(df.info())

    print("\nChecking for missing values:")
    print(df.isnull().sum())

    # Clean data (fill/drop missing values if any)
    df_cleaned = df.dropna()  # Drop rows with missing values
    print("\nData cleaned (if needed).")

except FileNotFoundError:
    print("Error: Dataset file not found.")
    sys.exit()
except Exception as e:
    print(f"An error occurred while loading the data: {e}")
    sys.exit()

# Task 2: Basic Data Analysis

print("\nBasic statistics of the dataset:")
print(df_cleaned.describe())

# Grouping by species and calculating mean for each feature
grouped = df_cleaned.groupby('species').mean()
print("\nMean values per species:")
print(grouped)

# Observations
print("\nObservations:")
print("- Setosa has the shortest petal length and width.")
print("- Virginica has the longest petals.")
print("- Sepal dimensions vary less than petal dimensions between species.")

# Task 3: Data Visualization

sns.set(style="whitegrid")

# 1. Line chart - Mean petal length per species (Not a time-series, but for illustration)
plt.figure(figsize=(8, 5))
grouped['petal length (cm)'].plot(marker='o')
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.grid(True)
plt.tight_layout()
plt.show()

# 2. Bar chart - Average Sepal Width per Species
plt.figure(figsize=(8, 5))
sns.barplot(x='species', y='sepal width (cm)', data=df_cleaned, palette='muted')
plt.title("Average Sepal Width by Species")
plt.xlabel("Species")
plt.ylabel("Sepal Width (cm)")
plt.tight_layout()
plt.show()

# 3. Histogram - Distribution of Petal Length
plt.figure(figsize=(8, 5))
sns.histplot(df_cleaned['petal length (cm)'], kde=True, bins=20, color='purple')
plt.title("Distribution of Petal Length")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 4. Scatter plot - Sepal Length vs Petal Length
plt.figure(figsize=(8, 5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df_cleaned)
plt.title("Sepal Length vs. Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title='Species')
plt.tight_layout()
plt.show()