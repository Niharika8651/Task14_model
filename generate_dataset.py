import pandas as pd
from sklearn.datasets import load_breast_cancer

# Load dataset from sklearn
data = load_breast_cancer()

# Create DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# Save to CSV
df.to_csv("breast_cancer.csv", index=False)

print("Dataset generated successfully: breast_cancer.csv")
