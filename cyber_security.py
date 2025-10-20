import pandas as pd
import seaborn as sns
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings("ignore")

# =======================================
# 1. LOAD DATA
# =======================================
data = pd.read_csv('cybersecurity.csv')
print(data.head())

# =======================================
# 2. CLEANING AND BASIC PREPROCESSING
# =======================================
df_unique = data.drop_duplicates()
df_unique['creation_time'] = pd.to_datetime(df_unique['creation_time'])
df_unique['end_time'] = pd.to_datetime(df_unique['end_time'])
df_unique['time'] = pd.to_datetime(df_unique['time'])
df_unique['src_ip_country_code'] = df_unique['src_ip_country_code'].str.upper()

print("Unique Datasets Information:")
print(df_unique.info())
print("Top 5 Unique Datasets Information:")
print(df_unique.head())

# =======================================
# 3. FEATURE ENGINEERING
# =======================================
df_unique['duration_seconds'] = (df_unique['end_time'] - df_unique['creation_time']).dt.total_seconds()

# Define target column early
df_unique['is_suspicious'] = (df_unique['detection_types'] == 'waf_rule').astype(int)

# Scaling numeric features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df_unique[['bytes_in', 'bytes_out', 'duration_seconds']])

# Encoding categorical features
encoder = OneHotEncoder(sparse_output=False)
encoded_features = encoder.fit_transform(df_unique[['src_ip_country_code']])

scaled_columns = ['scaled_bytes_in', 'scaled_bytes_out', 'scaled_duration_seconds']
encoded_columns = encoder.get_feature_names_out(['src_ip_country_code'])

scaled_df = pd.DataFrame(scaled_features, columns=scaled_columns, index=df_unique.index)
encoded_df = pd.DataFrame(encoded_features, columns=encoded_columns, index=df_unique.index)

transformed_df = pd.concat([df_unique, scaled_df, encoded_df], axis=1)
print(transformed_df.head())

# =======================================
# 4. CORRELATION HEATMAP
# =======================================
numeric_df = transformed_df.select_dtypes(include=['float64', 'int64'])
correlation_matrix_numeric = numeric_df.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix_numeric, annot=True, fmt=".2f", cmap='coolwarm')
plt.title('Correlation Matrix Heatmap')
plt.show()

# =======================================
# 5. EXTRA ATTRACTIVE VISUALIZATIONS
# =======================================

# 5.1 Daily Suspicious Activity Trend
data['creation_time'] = pd.to_datetime(data['creation_time'])
data['is_suspicious'] = (data['detection_types'] == 'waf_rule').astype(int)
data.set_index('creation_time', inplace=True)

plt.figure(figsize=(12,6))
attack_trend = data.resample('D')['is_suspicious'].sum()
attack_trend.plot(kind='line', marker='o', color='crimson')
plt.title('Daily Suspicious Activity Trend')
plt.xlabel('Date')
plt.ylabel('Number of Attacks Detected')
plt.grid(True)
plt.show()

# 5.2 Attack Distribution by Country (Pie Chart)
plt.figure(figsize=(8,8))
country_attack_counts = transformed_df.groupby('src_ip_country_code')['is_suspicious'].sum()
country_attack_counts = country_attack_counts[country_attack_counts > 0]
country_attack_counts.sort_values(ascending=False).plot.pie(
    autopct='%1.1f%%', startangle=140, colormap='Set3')
plt.title('Attack Distribution by Country')
plt.ylabel('')
plt.show()

# 5.3 Bytes In vs Bytes Out Scatter Plot
plt.figure(figsize=(10,6))
sns.scatterplot(data=transformed_df, x='bytes_in', y='bytes_out',
                hue='is_suspicious', palette=['skyblue','red'])
plt.title('Bytes In vs Bytes Out (Suspicious vs Normal)')
plt.xlabel('Bytes In')
plt.ylabel('Bytes Out')
plt.legend(title='Is Suspicious')
plt.grid(True)
plt.show()

# 5.4 Duration Distribution: Normal vs Suspicious
plt.figure(figsize=(10,6))
sns.boxplot(data=transformed_df, x='is_suspicious', y='duration_seconds',
            palette='coolwarm')
plt.title('Duration Distribution: Normal vs Suspicious')
plt.xlabel('Is Suspicious (0 = No, 1 = Yes)')
plt.ylabel('Connection Duration (Seconds)')
plt.show()

# 5.5 Detection Types by Country Code (Stacked Bar)
detection_types_by_country = pd.crosstab(transformed_df['src_ip_country_code'], transformed_df['detection_types'])
detection_types_by_country.plot(kind='bar', stacked=True, figsize=(12, 6))
plt.title('Detection Types by Country Code')
plt.xlabel('Country Code')
plt.ylabel('Frequency of Detection Types')
plt.xticks(rotation=45)
plt.legend(title='Detection Type')
plt.show()

# 5.6 Network Interaction Graph
G = nx.Graph()
for idx, row in data.iterrows():
    G.add_edge(row['src_ip'], row['dst_ip'])
plt.figure(figsize=(14, 10))
nx.draw_networkx(G, with_labels=True, node_size=20, font_size=8,
                 node_color='skyblue', font_color='darkblue')
plt.title('Network Interaction between Source and Destination IPs')
plt.axis('off')
plt.show()

# =======================================
# 6. MACHINE LEARNING - RANDOM FOREST
# =======================================
X = transformed_df[['bytes_in', 'bytes_out', 'scaled_duration_seconds']]
y = transformed_df['is_suspicious']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_train, y_train)
y_pred = rf_classifier.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
classification = classification_report(y_test, y_pred)

print("Model Accuracy:", accuracy)
print("Classification Report:\n", classification)

# Feature Importance Plot
importances = rf_classifier.feature_importances_
features = X.columns
plt.figure(figsize=(8,6))
sns.barplot(x=importances, y=features, palette='viridis')
plt.title('Feature Importance (Random Forest)')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.show()

# Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Random Forest Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# =======================================
# 7. NEURAL NETWORK MODELS
# =======================================
X = data[['bytes_in', 'bytes_out']].values 
y = data['is_suspicious'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Simple NN
model = Sequential([
    Dense(8, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train_scaled, y_train, epochs=10, batch_size=8, verbose=1)
loss, accuracy = model.evaluate(X_test_scaled, y_test)
print(f"Test Accuracy: {accuracy*100:.2f}%")

# Deep NN
model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train_scaled, y_train, epochs=10, batch_size=32, verbose=1, validation_split=0.2)
loss, accuracy = model.evaluate(X_test_scaled, y_test)
print(f"Test Accuracy: {accuracy*100:.2f}%")

# NN Training Curves
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

# =======================================
# 8. CONVOLUTIONAL MODEL (1D)
# =======================================
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_scaled = np.expand_dims(X_train_scaled, axis=2)
X_test_scaled = np.expand_dims(X_test_scaled, axis=2)

model = Sequential([
    Conv1D(32, kernel_size=1, activation='relu', input_shape=(X_train_scaled.shape[1], 1)),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train_scaled, y_train, epochs=10, batch_size=32, verbose=1, validation_split=0.2)
loss, accuracy = model.evaluate(X_test_scaled, y_test)
print(f"Test Accuracy: {accuracy*100:.2f}%")

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()
