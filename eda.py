
import os
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load dataset
df = pd.read_csv("data/diabetes_data_upload.csv")

# Clean column names
df.columns = df.columns.str.strip()

# Create output folder
os.makedirs("outputs", exist_ok=True)

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nClass Distribution:")
print(df["class"].value_counts())


# 2. Class distribution
df["class"].value_counts().plot(
    kind="bar",
    title="Diabetes Class Distribution"
)

plt.xlabel("Diabetes Class")
plt.ylabel("Number of People")
plt.tight_layout()
plt.savefig("outputs/class_distribution.png")
plt.close()


# 3. Age distribution
plt.figure(figsize=(8, 5))

plt.hist(df["Age"], bins=15, edgecolor="black")

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of People")

plt.tight_layout()
plt.savefig("outputs/age_distribution.png")
plt.close()


# 4. Gender and diabetes class
gender_class = pd.crosstab(df["Gender"], df["class"])

gender_class.plot(
    kind="bar",
    title="Diabetes Class by Gender"
)

plt.xlabel("Gender")
plt.ylabel("Number of People")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("outputs/gender_vs_class.png")
plt.close()


# 5. Symptom analysis
symptoms = [
    "Polyuria",
    "Polydipsia",
    "sudden weight loss",
    "weakness",
    "Polyphagia",
    "visual blurring",
    "partial paresis"
]

# Keep only symptom columns that exist in the dataset
symptoms = [col for col in symptoms if col in df.columns]

# Count Yes responses
symptom_counts = (
    df[symptoms]
    .apply(lambda col: col.astype(str).str.strip().str.lower().eq("yes").sum())
)

symptom_counts.sort_values().plot(
    kind="barh",
    title="Most Common Symptoms"
)

plt.xlabel("Number of People Reporting Symptom")
plt.tight_layout()
plt.savefig("outputs/symptom_analysis.png")
plt.close()


# 6. Correlation heatmap
encoded_df = df.copy()

# Convert categorical values into numbers
for col in encoded_df.columns:
    if encoded_df[col].dtype == "object":
        encoded_df[col] = (
            encoded_df[col]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "yes": 1,
                "no": 0,
                "male": 1,
                "female": 0,
                "positive": 1,
                "negative": 0
            })
        )

# Calculate correlation
correlation = encoded_df.corr(numeric_only=True)

plt.figure(figsize=(12, 9))

plt.imshow(correlation, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

print("\nEDA completed successfully!")
print("Graphs saved in the outputs folder.")
