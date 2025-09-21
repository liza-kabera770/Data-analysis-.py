# Analyzing Data with Pandas and Visualizing Results with Matplotlib

# -----------------------------
# IMPORT LIBRARIES
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -----------------------------
# TASK 1: LOAD AND EXPLORE THE DATASET
# -----------------------------

try:
    # Load Iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame  # converts to pandas DataFrame
    df['species'] = df['target'].map(dict(zip(range(3), iris.target_names)))  # map species names

    print("✅ Dataset loaded successfully!\n")
except FileNotFoundError:
    print("❌ File not found. Please check dataset path.")
    df = pd.DataFrame()

# Display first rows
print("🔹 First 5 rows of dataset:")
print(df.head(), "\n")

# Check structure, types, and missing values
print("🔹 Dataset Info:")
print(df.info(), "\n")

print("🔹 Missing values:")
print(df.isnull().sum(), "\n")

# Clean dataset (if there were missing values)
df = df.dropna()

# -----------------------------
# TASK 2: BASIC DATA ANALYSIS
# -----------------------------

print("🔹 Summary statistics:")
print(df.describe(), "\n")

# Group by species and compute mean of numerical columns
grouped_means = df.groupby("species").mean()
print("🔹 Mean values by species:")
print(grouped_means, "\n")

# Example finding
print("📌 Observation: Iris-virginica generally has the highest petal measurements compared to the other species.\n")

# -----------------------------
# TASK 3: DATA VISUALIZATION
# -----------------------------

# Apply a clean Seaborn style
sns.set(style="whitegrid")

# 1. Line chart (simulated time trend using index)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length", color="blue")
plt.plot(df.index, df["petal length (cm)"], label="Petal Length", color="red")
plt.title("Line Chart: Sepal vs Petal Length Over Index")
plt.xlabel("Index")
plt.ylabel("Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart (average petal length per species)
plt.figure(figsize=(6, 5))
sns.barplot(x="species", y="petal length (cm)", data=df, palette="Set2")
plt.title("Bar Chart: Avg Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
plt.figure(figsize=(6, 5))
plt.hist(df["sepal width (cm)"], bins=15, color="green", alpha=0.7, edgecolor="black")
plt.title("Histogram: Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot (sepal length vs petal length)
plt.figure(figsize=(6, 5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="Dark2")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

print("✅ Analysis and visualizations completed successfully!")