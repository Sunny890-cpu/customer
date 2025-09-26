import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import CountVectorizer


import warnings
# Plotting ko behtar banane ke liye aur warnings ko hide karne ke liye

sns.set(style="whitegrid")
warnings.filterwarnings('ignore')

#1.Data Preprocessing and Loading
print("--- 1. Data Preprocessing and Loading ---")

try:
    data = pd.read_csv("customer_support_tickets.csv")
    print("Dataset loaded successfully from 'customer_support_tickets.csv'.")
except FileNotFoundError:
    print("error: 'customer_support_tickets.csv' not found. ")
    try:
        data = pd.read_csv("cutomer_support_tickets.csv")
        print("Dataset loaded successfully.")
    except FileNotFoundError:
        print("Error: Dataset not found. Please provide the correct path to your CSV file.")
        exit()
# Dataset ke pehle kuch rows dikha rahe hain taaki data structure ka idea lag sake.
    
print("\nFirst 5 rows of the dataset:")
print(data.head())
# Dataset ki basic jaankari (jaise data types aur non-null counts) dikha rahe hain.

print("\nDataset Info:")
print(data.info())

print("\nDescriptive statistics:")
print(data.describe())

print("\nColumn names:")
print(data.columns)


print("\n Handling missing values by dropping rows where 'Customer Satisfaction Rating' is NaN..." )
data.dropna(subset=['Customer Satisfaction Rating'], inplace=True)
data.reset_index(drop=True, inplace=True)
print("\nRemaining data info after dropping NaNs in target column:")
print(data.info())


print("\nEncoding categorical variables using LabelEncoder...")
label_encoders = {}

for column in data.select_dtype(include=['object']).columns:
    if column != 'Customer Satisfaction Rating':
        le = LabelEncoder()

        data[column] =le.fit_transform(data[column])
        label_encoders[column] = le
print(f"Encoded column: {column}")

data.drop(['Ticket Description', 'Ticket Subject', 'Resoultion'], axis=1, inplace=True)
data['Data of purchase'] = pd.to_datetime(data['Data of purchase'])
data['First ResponeTime'] = pd.to_datetime(data['First Response Time'])
data['Time to response'] = pd.to_datetime(data['Time to Resolution'])

#2.  Exploratory Data Analysis (EDA)
print("\n--- 2. Exploratory Data Analysis (EDA) ---")

plt.figure(figsize=(10, 6))
sns.