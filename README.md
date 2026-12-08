
import pandas as pd
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo

# Step 1: Import the real-world dataset
dataset = fetch_ucirepo(id=320)

X = dataset.data.features
y = dataset.data.targets

df = pd.concat([X, y], axis=1)

print("Original Dataset:")
print(df.head())

# Step 2: Explore the dataset
print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Step 3: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 4: Clean the dataset
# Remove duplicate records
df = df.drop_duplicates()

# Fill missing numerical values with median
numeric_columns = df.select_dtypes(
    include="number"
).columns

df[numeric_columns] = df[numeric_columns].fillna(
    df[numeric_columns].median()
)

# Fill missing categorical values with mode
categorical_columns = df.select_dtypes(
    include="object"
).columns

for column in categorical_columns:
    if df[column].isnull().any():
        df[column] = df[column].fillna(
            df[column].mode()[0]
        )

print("\nCleaned Dataset:")
print(df.head())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum().sum())

# Step 5: Explore academic patterns

# Average final grade
print("\nAverage Final Grade:")
print(df["G3"].mean())

# Study time and final grade
print("\nStudy Time vs Final Grade:")
print(df.groupby("studytime")["G3"].mean())

# Absences and final grade
print("\nAbsences vs Final Grade:")
print(df.groupby("absences")["G3"].mean().head(10))

# Correlation between grades
print("\nGrade Correlation:")
print(df[["G1", "G2", "G3"]].corr())

# Step 6: Visualize the patterns

# Study time vs average grade
study_grade = df.groupby("studytime")["G3"].mean()

study_grade.plot(kind="bar")
plt.title("Study Time vs Average Final Grade")
plt.xlabel("Study Time Category")
plt.ylabel("Average Final Grade")
plt.show()

# Final grade distribution
df["G3"].plot(kind="hist", bins=10)
plt.title("Distribution of Final Grades")
plt.xlabel("Final Grade")
plt.ylabel("Number of Students")
plt.show()

# Attendance and final grade
plt.scatter(df["absences"], df["G3"])
plt.title("Absences vs Final Grade")
plt.xlabel("Number of Absences")
plt.ylabel("Final Grade")
plt.show()

# Step 7: Save cleaned data
df.to_csv("cleaned_student_data.csv", index=False)

print("\nCleaned dataset saved successfully!")
