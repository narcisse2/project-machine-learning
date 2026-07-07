import pandas as pd

# Paths to the datasets
train_path = r"C:\Users\thuyt\Documents\laptop\EFREI\Efrei 2024_2025 M2\machine learning\TPml\KDDTrain+.txt"
test_path = r"C:\Users\thuyt\Documents\laptop\EFREI\Efrei 2024_2025 M2\machine learning\TPml\KDDTest+.txt"

# Load the datasets
train_data = pd.read_csv(train_path)
test_data = pd.read_csv(test_path)

# Display column names
print("Columns in Training Dataset:")
print(train_data.columns)

print("\nColumns in Test Dataset:")
print(test_data.columns)