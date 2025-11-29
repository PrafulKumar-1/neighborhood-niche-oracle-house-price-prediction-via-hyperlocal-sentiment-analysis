import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from textblob import TextBlob
import nltk

# Download required NLTK data (only needed once)
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

# Synthetic data generation
np.random.seed(42)
n_samples = 100

# Traditional features
data = {
    'sqft': np.random.randint(800, 2500, n_samples),
    'bedrooms': np.random.randint(1, 5, n_samples),
    'bathrooms': np.random.randint(1, 4, n_samples),
    'location_quality': np.random.rand(n_samples) * 10, #Scale of 1-10
    'age': np.random.randint(1, 50, n_samples)
}

df = pd.DataFrame(data)

# Synthetic hyperlocal discussion data (simulated text)
neighborhood_discussions = [
    "Great neighborhood, very walkable!",
    "Schools are excellent, but traffic is terrible.",
    "Love the parks, but crime is increasing.",
    "Quiet and peaceful, a great place to raise a family.",
    "Lots of construction, very noisy these days.",
    "The area is improving, new shops opening.",
    "Not very safe at night, avoid walking alone.",
    "Friendly neighbors, strong community spirit.",
    "Expensive but worth it, great investment.",
    "Getting crowded, hard to find parking."
]

# Assign random discussions to each house
df['discussion'] = [neighborhood_discussions[np.random.randint(0, len(neighborhood_discussions))] for _ in range(n_samples)]

# Sentiment analysis function using TextBlob
def get_sentiment_textblob(text):
    analysis = TextBlob(text)
    return analysis.sentiment.polarity

# Sentiment analysis function using VADER
def get_sentiment_vader(text):
    sid = SentimentIntensityAnalyzer()
    scores = sid.polarity_scores(text)
    return scores['compound']

# Apply sentiment analysis
df['sentiment_textblob'] = df['discussion'].apply(get_sentiment_textblob)
df['sentiment_vader'] = df['discussion'].apply(get_sentiment_vader)

# Generate house prices (dependent variable) - based on features and sentiment
df['price'] = (
    50000 +
    df['sqft'] * 150 +
    df['bedrooms'] * 10000 +
    df['bathrooms'] * 15000 +
    df['location_quality'] * 5000 +
    df['sentiment_textblob'] * 20000 + #TextBlob Sentiment
    df['sentiment_vader'] * 25000 + #Vader Sentiment
    np.random.normal(0, 50000, n_samples) # Add some noise
)

# Feature selection
features = ['sqft', 'bedrooms', 'bathrooms', 'location_quality', 'age', 'sentiment_textblob', 'sentiment_vader']
X = df[features]
y = df['price']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# Example prediction
example_house = pd.DataFrame({
    'sqft': [1500],
    'bedrooms': [3],
    'bathrooms': [2],
    'location_quality': [7],
    'age': [10],
    'discussion': ["Nice neighborhood, close to everything"],
})

example_house['sentiment_textblob'] = example_house['discussion'].apply(get_sentiment_textblob)
example_house['sentiment_vader'] = example_house['discussion'].apply(get_sentiment_vader)

example_features = ['sqft', 'bedrooms', 'bathrooms', 'location_quality', 'age', 'sentiment_textblob', 'sentiment_vader']
predicted_price = model.predict(example_house[example_features])[0]
print(f"Predicted price for example house: {predicted_price}")