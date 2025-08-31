#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import re
import joblib
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')


# In[2]:


fake_df = pd.read_csv("D:\\Chrome_Downloads\\archive (1)\\News _dataset\\Fake.csv")
true_df = pd.read_csv("D:\\Chrome_Downloads\\archive (1)\\News _dataset\\True.csv")


# In[3]:


# Add labels (0 - Fake, 1 - Real)
fake_df["label"] = 0
true_df["label"] = 1


# In[4]:


# Combine datasets
df = pd.concat([fake_df, true_df], ignore_index=True)


# In[5]:


# Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)


# In[6]:


# Stopwords & Lemmatization Setup
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# In[7]:


# Text Cleaning Function
def clean_text(text):
    text = re.sub(r'http\S+', '', text)  # Remove URLs
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Remove special characters
    text = text.lower()  # Convert to lowercase
    words = word_tokenize(text)  # Tokenization
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]  # Lemmatization & Stopword Removal
    return " ".join(words)


# In[8]:


df["clean_text"] = df["text"].apply(clean_text)


# In[9]:


# Tokenization & Padding for Deep Learning
tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
tokenizer.fit_on_texts(df["clean_text"])


# In[10]:


X = tokenizer.texts_to_sequences(df["clean_text"])
X = pad_sequences(X, maxlen=500, padding="post", truncating="post")
y = df["label"]


# In[11]:


# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build LSTM Model


# In[12]:


model = Sequential([
    Embedding(10000, 128, input_length=500),
    LSTM(64, return_sequences=True),
    Dropout(0.3),
    LSTM(32),
    Dense(1, activation="sigmoid")
])


# In[13]:


model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])


# In[14]:


# Train Model
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=2, batch_size=32)


# In[15]:


# Evaluate Model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Model Accuracy: {accuracy:.4f}")


# In[16]:


# Save Model & Tokenizer
model.save("fake_news_lstm_model.h5")
joblib.dump(tokenizer, "tokenizer.pkl")


# In[17]:


# User Input Prediction Function
def predict_news(news_text):
    news_text = clean_text(news_text)
    news_sequence = tokenizer.texts_to_sequences([news_text])
    news_padded = pad_sequences(news_sequence, maxlen=500, padding="post")
    prediction = model.predict(news_padded)[0][0]
    confidence = round(prediction * 100, 2) if prediction > 0.5 else round((1 - prediction) * 100, 2)
    return "Real" if prediction > 0.5 else "Fake", confidence


# In[ ]:


# Example Usage
while True:
    user_input = input("\nEnter a news article (or type 'exit' to stop): ")
    if user_input.lower() == "exit":
        break
    result, confidence = predict_news(user_input)
    print(f"\nPrediction: {result} (Confidence: {confidence}%)")


# In[ ]:





# In[ ]:




