import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 1. Create a Sample Dataset (Or load a CSV like 'spam.csv')
data = {
    'text': [
        'Free entry in 2 a weekly comp to win FA Cup final tickets!',
        'Hi, are we still meeting for lunch today?',
        'WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!',
        'Can you send me the report by 5 PM?',
        'URGENT! Your mobile number has been awarded a £2000 prize. Call 09061701461 to claim.',
        'Hey, I will be home late tonight. Do not wait up.'
    ],
    'label': ['spam', 'ham', 'spam', 'ham', 'spam', 'ham']
}

df = pd.DataFrame(data)

# 2. Feature Extraction (Text to Numbers)
cv = CountVectorizer()
X = cv.fit_transform(df['text'])
y = df['label']

# 3. Split & Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = MultinomialNB()
model.fit(X_train, y_train)

# 4. Test the Model
sample_email = ["Congratulations! You've won a free vacation! Click here."]
sample_vec = cv.transform(sample_email)
prediction = model.predict(sample_vec)

print(f"Prediction for sample: {prediction[0]}")
print(f"Overall Model Accuracy: {accuracy_score(y_test, model.predict(X_test)) * 100}%")

