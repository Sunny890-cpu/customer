# Zaroori libraries import kar rahe hain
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

# --- 1. Data Preprocessing aur Loading ---
print("--- 1. Data Preprocessing aur Loading ---")

# Dataset ko CSV file se load kar rahe hain. Pehle local path, phir Kaggle path try karenge.
# Isse code har jagah chalne ke liye flexible ho jayega.
try:
    data = pd.read_csv("customer_support_tickets.csv")
    print("Dataset 'customer_support_tickets.csv' se successfully load ho gaya hai.")
except FileNotFoundError:
    print("Error: 'customer_support_tickets.csv' file nahi mili. Kaggle path try kar rahe hain...")
    try:
        data = pd.read_csv("/kaggle/input/customer-support-ticket-dataset/customer_support_tickets.csv")
        print("Dataset Kaggle path se successfully load ho gaya hai.")
    except FileNotFoundError:
        print("Error: Dataset nahi mili. Kripya sahi CSV file path dein.")
        exit()

# Dataset ke pehle kuch rows dikha rahe hain taaki data structure ka idea lag sake.
print("\nDataset ke pehle 5 rows:")
print(data.head())

# Dataset ki basic jaankari (jaise data types aur non-null counts) dikha rahe hain.
print("\nDataset Info:")
print(data.info())

# Numerical columns ke descriptive statistics dikha rahe hain, jaise mean, std, min aur max.
print("\nDescriptive statistics:")
print(data.describe())

# Sabhi column names print kar rahe hain taaki koi galti na ho.
print("\nColumn names:")
print(data.columns)

# Missing values ko handle kar rahe hain, jahan target variable ('Customer Satisfaction Rating') mein koi value nahi hai, un rows ko hata rahe hain.
# Customer satisfaction ratings sirf unhi tickets ke liye available hote hain jo 'closed' ho.
print("\n'Customer Satisfaction Rating' mein missing values waali rows ko hata rahe hain...")
data.dropna(subset=['Customer Satisfaction Rating'], inplace=True)
data.reset_index(drop=True, inplace=True)
print("\nMissing values hatane ke baad data ki jaankari:")
print(data.info())

# Categorical variables ko LabelEncoder se encode kar rahe hain. Isse text labels numerical format mein convert ho jaate hain,
# jo machine learning models ke liye zaroori hai.
print("\nCategorical variables ko LabelEncoder se encode kar rahe hain...")
label_encoders = {}
# 'object' data type waale columns mein iterate kar rahe hain.
for column in data.select_dtypes(include=['object']).columns:
    # Un columns ko exclude kar rahe hain jo seedhe encoding ke liye theek nahi hain, jaise IDs, names aur text descriptions.
    if column not in ['Ticket ID', 'Customer Name', 'Customer Email', 'Date of Purchase', 'First Response Time', 'Time to Resolution', 'Resolution', 'Ticket Description', 'Ticket Subject']:
        le = LabelEncoder()
        # Column ko fit aur transform kar rahe hain, aur encoder ko store kar rahe hain taaki baad mein istemal kiya jaa sake.
        data[column] = le.fit_transform(data[column])
        label_encoders[column] = le
print("Categorical variables encode ho gaye hain.")

# Textual data columns ko hata rahe hain kyunki unke liye advanced NLP techniques ki zaroorat hoti hai, jo is basic model ka part nahi hai.
data.drop(['Ticket Description', 'Ticket Subject', 'Resolution'], axis=1, inplace=True)

# Date columns ko datetime objects mein convert kar rahe hain. Time-series analysis ke liye yeh ek acchi practice hai.
data['Date of Purchase'] = pd.to_datetime(data['Date of Purchase'])
data['First Response Time'] = pd.to_datetime(data['First Response Time'])
data['Time to Resolution'] = pd.to_datetime(data['Time to Resolution'])

# --- 2. Exploratory Data Analysis (EDA) ---
print("\n--- 2. Exploratory Data Analysis (EDA) ---")

# Customer satisfaction ratings ka distribution dekhne ke liye histogram plot kar rahe hain.
plt.figure(figsize=(10, 6))
sns.histplot(data['Customer Satisfaction Rating'], bins=5, kde=True, color='skyblue')
plt.title('Customer Satisfaction Distribution')
plt.xlabel('Satisfaction Rating')
plt.ylabel('Frequency')
plt.show()

# Ticket statuses ka distribution dikhane ke liye pie chart bana rahe hain.
ticket_status_distribution = data['Ticket Status'].value_counts()
plt.figure(figsize=(8, 8))
plt.pie(ticket_status_distribution, labels=ticket_status_distribution.index, autopct='%1.1f%%', colors=sns.color_palette('pastel'), startangle=140)
plt.title('Ticket Status Distribution')
plt.axis('equal')
plt.show()

# Customer age ka distribution dekhne ke liye histogram plot kar rahe hain.
plt.figure(figsize=(10, 6))
sns.histplot(data['Customer Age'], bins=20, kde=True, color='salmon')
plt.title('Customer Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()

# Customer gender ka distribution dikhane ke liye pie chart bana rahe hain.
customer_gender_distribution = data['Customer Gender'].value_counts()
plt.figure(figsize=(8, 8))
plt.pie(customer_gender_distribution, labels=customer_gender_distribution.index, autopct='%1.1f%%', colors=sns.color_palette('Set2'), startangle=90)
plt.title('Customer Gender Distribution')
plt.axis('equal')
plt.show()

# Ticket channels ka distribution dikhane ke liye bar chart plot kar rahe hain.
plt.figure(figsize=(10, 6))
ticket_channel_distribution = data['Ticket Channel'].value_counts()
sns.barplot(x=ticket_channel_distribution.index, y=ticket_channel_distribution, palette='rocket')
plt.title('Ticket Channel Distribution')
plt.xlabel('Ticket Channel')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()

# Alag-alag genders mein average customer satisfaction ko compare karne ke liye bar chart plot kar rahe hain.
average_satisfaction = data.groupby('Customer Gender')['Customer Satisfaction Rating'].mean().reset_index()
plt.figure(figsize=(8, 6))
sns.barplot(x='Customer Gender', y='Customer Satisfaction Rating', data=average_satisfaction, palette='muted', order=['Male', 'Female', 'Other'])
plt.title('Average Customer Satisfaction by Gender')
plt.xlabel('Gender')
plt.ylabel('Average Satisfaction Rating')
plt.ylim(1, 5) # Y-axis ko rating scale ke hisaab se set kar rahe hain.
plt.show()

# Top 10 sabse zyaada kharide gaye products ka bar chart plot kar rahe hain.
plt.figure(figsize=(10, 6))
product_purchased_distribution = data['Product Purchased'].value_counts().head(10)
sns.barplot(y=product_purchased_distribution.index, x=product_purchased_distribution, palette='magma')
plt.title('Top 10 Products Purchased')
plt.xlabel('Count')
plt.ylabel('Product')
plt.show()

# --- 3. Model Building & Evaluation ---
print("\n--- 3. Model Building & Evaluation ---")

# Features (X) aur target variable (y) define kar rahe hain.
# X mein woh sabhi columns hain jo prediction ke liye useful hain.
# y hamara 'Customer Satisfaction Rating' hai.
X = data.drop(['Ticket ID', 'Customer Name', 'Customer Email', 'Date of Purchase', 'First Response Time', 'Time to Resolution', 'Customer Satisfaction Rating'], axis=1)
y = data['Customer Satisfaction Rating']

# Dataset ko training aur testing sets mein split kar rahe hain (70% training ke liye, 30% testing ke liye)
# Isse model ki performance ko unseen data par evaluate kar sakte hain.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print("\nData training aur testing sets mein split ho gaya hai.")
print(f"Training set ka shape: {X_train.shape}, Test set ka shape: {X_test.shape}")

# StandardScaler ko initialize aur fit kar rahe hain taaki features ko scale kiya jaa sake.
# Isse data standardize ho jaata hai, jisse model behtar kaam karta hai.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features StandardScaler use karke scale ho gaye hain.")

# RandomForestClassifier model ko initialize kar rahe hain. Yeh ek ensemble learning method hai jo kai decision trees banata hai.
rfc = RandomForestClassifier(random_state=42)
# Model ko scaled training data par train kar rahe hain.
rfc.fit(X_train_scaled, y_train.astype(int))
print("\nRandom Forest Classifier successfully train ho gaya hai.")

# Trained model ka use karke scaled test data par predictions kar rahe hain.
y_pred = rfc.predict(X_test_scaled)
print("Test set par predictions ho gaye hain.")

# --- Model Evaluation ---
print("\n--- Model Evaluation ---")

# Model ki accuracy calculate aur print kar rahe hain, yaani kitni predictions sahi hain.
print("Accuracy:", accuracy_score(y_test, y_pred))
# Classification report print kar rahe hain, jo har class ke liye precision, recall aur F1-score ki detailed jaankari deta hai.
print("\nClassification Report:\n", classification_report(y_test, y_pred))
# Confusion matrix print kar rahe hain, jo har class ke liye sahi aur galat predictions ka number dikhata hai.
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# --- Visualization of Results (Feature Importance) ---
print("\nVisualizing Feature Importance...")

# Trained Random Forest model se feature importances nikal rahe hain.
feature_importances = pd.Series(rfc.feature_importances_, index=X.columns)
plt.figure(figsize=(10, 6))
# Top 10 sabse important features ko plot kar rahe hain. Isse pata chalta hai ki customer satisfaction ko kaunse factors sabse zyada affect karte hain.
feature_importances.nlargest(10).plot(kind='barh')
plt.title('Top 10 Feature Importances')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()