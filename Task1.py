# Using the Pandas library, load a CSV file and perform basic data analysis tasks, such as
# calculating the average of a selected column. Additionally, use Matplotlib to create
# visualizations, including bar charts, scatter plots, and heatmaps, to analyze the data. Provide
# insights and observations based on the analysis and visualizations.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load CSV file
df = pd.read_csv("students.csv")

# 2. Display dataset
print("First 5 Records:")
print(df.head())

# 3. Dataset information
print("\nDataset Information:")
print(df.info())

# 4. Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 5. Calculate averages
print("\nAverage Marks:")
print(df[["Math", "Science", "English"]].mean())

# 6. Find maximum and minimum marks
print("\nMaximum Marks:")
print(df[["Math", "Science", "English"]].max())

print("\nMinimum Marks:")
print(df[["Math", "Science", "English"]].min())

# 7. Bar Chart - Average Marks
average_marks = df[["Math", "Science", "English"]].mean()

plt.figure(figsize=(8, 5))
average_marks.plot(kind="bar")
plt.title("Average Marks by Subject")
plt.xlabel("Subjects")
plt.ylabel("Average Marks")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 8. Scatter Plot - Math vs Science
plt.figure(figsize=(8, 5))
plt.scatter(df["Math"], df["Science"])
plt.title("Math vs Science Marks")
plt.xlabel("Math Marks")
plt.ylabel("Science Marks")
plt.grid(True)
plt.tight_layout()
plt.show()

# 9. Heatmap - Correlation between subjects
correlation = df[["Math", "Science", "English"]].corr()

plt.figure(figsize=(7, 5))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Subject Marks Correlation Heatmap")
plt.tight_layout()
plt.show()

# 10. Final observations
print("\nINSIGHTS AND OBSERVATIONS")

print("Highest average subject:", average_marks.idxmax())
print("Lowest average subject:", average_marks.idxmin())

print("Student with highest Math marks:",
      df.loc[df["Math"].idxmax(), "Name"])

print("Student with highest Science marks:",
      df.loc[df["Science"].idxmax(), "Name"])

print("\nAnalysis Completed Successfully!")
