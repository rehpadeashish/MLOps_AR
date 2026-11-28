
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("SuperKart_project/data/SuperKart.csv")

# --------------------------------------------------
# 1. Remove unnecessary columns
# --------------------------------------------------
print("Original dataset shape:", df.shape)

if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)

# --------------------------------------------------
# 2. Handle missing values
# --------------------------------------------------
print("\nMissing values before cleaning:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# --------------------------------------------------
# 3. Fill missing values
# --------------------------------------------------

# Numerical columns
numerical_cols = [
    'Product_Weight',
    'Product_Allocated_Area',
    'Product_MRP',
    'Store_Establishment_Year'
]

for col in numerical_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

# Categorical columns
categorical_cols = [
    'Product_Id',
    'Product_Sugar_Content',
    'Product_Type',
    'Store_Id',
    'Store_Size',
    'Store_Location_City_Type',
    'Store_Type'
]

for col in categorical_cols:
    if col in df.columns:
        mode_value = df[col].mode()
        fill_value = mode_value[0] if not mode_value.empty else 'Unknown'
        df[col] = df[col].fillna(fill_value)

# --------------------------------------------------
# 4. Fix data inconsistencies
# --------------------------------------------------

# Standardize Sugar Content values
df['Product_Sugar_Content'] = df['Product_Sugar_Content'].replace({
    'reg': 'Regular',
    'REG': 'Regular',
    'regular': 'Regular',
    'Low sugar': 'Low Sugar',
    'low sugar': 'Low Sugar',
    'No sugar': 'No Sugar',
    'no sugar': 'No Sugar'
})

print("\nUnique Sugar Content values after cleaning:")
print(df['Product_Sugar_Content'].unique())

# --------------------------------------------------
# 5. Feature engineering
# --------------------------------------------------
print("\nFeature engineering...")

# Create store age feature
reference_year = 2026

df['Store_Age'] = (
    reference_year - df['Store_Establishment_Year']
)

# Extract product category prefix from Product_Id
df['Product_Category_Code'] = (
    df['Product_Id'].str[:2]
)

# Remove original establishment year after creating Store_Age
df = df.drop('Store_Establishment_Year', axis=1)

# --------------------------------------------------
# 6. Encode categorical variables
# --------------------------------------------------
label_encoders = {}

categorical_columns = df.select_dtypes(
    include=['object']
).columns

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

print("\nCategorical encoding completed.")

# --------------------------------------------------
# 7. Check missing values after cleaning
# --------------------------------------------------
print("\nMissing values after cleaning:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nFinal dataset shape:", df.shape)

# --------------------------------------------------
# 8. Split data
# --------------------------------------------------
print("\nSplitting data...")

# Target variable
y = df['Product_Store_Sales_Total']

# Features
X = df.drop('Product_Store_Sales_Total', axis=1)

# Regression problem: do not use stratify=y
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------------------------
# 9. Save train and test data
# --------------------------------------------------
Xtrain.to_csv(
    "SuperKart_project/data/Xtrain.csv",
    index=False
)

Xtest.to_csv(
    "SuperKart_project/data/Xtest.csv",
    index=False
)

ytrain.to_csv(
    "SuperKart_project/data/ytrain.csv",
    index=False
)

ytest.to_csv(
    "SuperKart_project/data/ytest.csv",
    index=False
)

print("\nData preparation completed successfully!")
print("Xtrain shape:", Xtrain.shape)
print("Xtest shape:", Xtest.shape)
print("ytrain shape:", ytrain.shape)
print("ytest shape:", ytest.shape)
