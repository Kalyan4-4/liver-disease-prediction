# Importing Libraries
import pandas as pd
import numpy as np
import pickle
import warnings

# Suppress FutureWarnings from Scikit-learn
warnings.simplefilter(action='ignore', category=FutureWarning)

# Display all columns in DataFrame output
pd.set_option('display.max_columns', None)

# Load the dataset
dataset = pd.read_csv("Dataset/Liver_data.csv")

# Fill missing values in "Albumin_and_Globulin_Ratio" with median
dataset['Albumin_and_Globulin_Ratio'] = dataset['Albumin_and_Globulin_Ratio'].fillna(
    dataset['Albumin_and_Globulin_Ratio'].median()
)

# Encode 'Gender' column (Male = 1, Female = 0)
dataset['Gender'] = np.where(dataset['Gender'] == 'Male', 1, 0)

# Drop the 'Direct_Bilirubin' column (as it may be redundant)
dataset.drop(columns=['Direct_Bilirubin'], inplace=True)

# Splitting Features and Target Variable
X = dataset.iloc[:, :-1]  # Independent Variables
y = dataset.iloc[:, -1]   # Dependent Variable

# Handle class imbalance using SMOTETomek
from imblearn.combine import SMOTETomek
smote = SMOTETomek(random_state=42)
X_smote, y_smote = smote.fit_resample(X, y)

# Split data into Training and Testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_smote, y_smote, test_size=0.3, random_state=33)

# Train a RandomForestClassifier Model
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Save the trained model as a Pickle file
filename = 'Liver2.pkl'
with open(filename, 'wb') as file:
    pickle.dump(model, file)

print("Model training completed and saved as 'Liver2.pkl'")
