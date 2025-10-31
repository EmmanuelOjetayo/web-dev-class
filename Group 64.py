# Install necessary libraries if not already installed
# !pip install snscrape textblob gensim nltk matplotlib pandas

# Import required libraries
import snscrape.modules.twitter as sntwitter
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
from gensim import corpora, models
from nltk.tokenize import word_tokenize
import matplotlib.pyplot as plt
import argparse

# Download necessary NLTK datasets
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')

# ------------------- SCRAPE TWEETS -------------------
# Initialize a list to store tweet data
tweets = []

# Scrape 100 tweets related to "Python programming" since January 1, 2023
# Adjust the query and number of tweets as needed
for i, tweet in enumerate(sntwitter.TwitterSearchScraper(
        'Python programming since:2023-01-01').get_items()):
    if i >= 100:  # Stop after 100 tweets
        break
    tweets.append([tweet.date, tweet.user.username, tweet.content])

# Convert scraped data to a DataFrame
df = pd.DataFrame(tweets, columns=['Date', 'Username', 'Tweet'])
print("Sample of scraped tweets:")
print(df.head())

# ------------------- TEXT PREPROCESSING -------------------
def preprocess_text(text):
    """
    Cleans and preprocesses input text by removing URLs, mentions,
    hashtags, special characters, stopwords, and performing lemmatization.
    """
    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)

    # Remove user mentions (@username) and hashtags (#hashtag)
    text = re.sub(r'@\w+|#', '', text)

    # Remove special characters and numbers
    text = re.sub(r'[^A-Za-z\s]', '', text)

    # Convert text to lowercase and split into tokens
    tokens = text.lower().split()

    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]

    # Lemmatize tokens (convert words to their base form)
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # Return the cleaned text as a single string
    return ' '.join(tokens)

# Preprocess tweets
df['Cleaned_Tweet'] = df['Tweet'].apply(preprocess_text)

# ------------------- SENTIMENT ANALYSIS -------------------
def get_sentiment(text):
    """
    Analyzes the sentiment of the text using TextBlob.
    Returns 'Positive', 'Neutral', or 'Negative'.
    """
    analysis = TextBlob(text)
    polarity = analysis.sentiment.polarity  # Polarity score ranges from -1 to 1
    if polarity > 0:
        return 'Positive'
    elif polarity == 0:
        return 'Neutral'
    else:
        return 'Negative'

# Apply sentiment analysis to tweets
df['Sentiment'] = df['Cleaned_Tweet'].apply(get_sentiment)

print("\nSample sentiment analysis results:")
print(df[['Cleaned_Tweet', 'Sentiment']].head())

# ------------------- TOPIC MODELING (LDA) -------------------
# Tokenize cleaned tweets for topic modeling
tokenized_texts = [word_tokenize(text) for text in df['Cleaned_Tweet'] if text]

# Create a dictionary and corpus for LDA
dictionary = corpora.Dictionary(tokenized_texts)
corpus = [dictionary.doc2bow(text) for text in tokenized_texts]

# Train an LDA model to extract 3 topics
lda = models.LdaModel(corpus, num_topics=3, id2word=dictionary, passes=15)

print("\nLDA Topics:")
for idx, topic in lda.print_topics(-1):
    print(f"Topic {idx}: {topic}")

# ------------------- TREND DETECTION -------------------
# Group tweets by date to analyze keyword trends over time
trend_df = df.groupby(df['Date'].dt.date).size().reset_index(name='tweet_count')
trend_df['rolling_avg'] = trend_df['tweet_count'].rolling(window=7).mean()

# Plot daily tweet count and rolling average
plt.figure(figsize=(10, 5))
plt.plot(trend_df['Date'], trend_df['tweet_count'], label='Daily Tweet Count', alpha=0.5)
plt.plot(trend_df['Date'], trend_df['rolling_avg'], label='7-Day Rolling Average', linewidth=2)
plt.title('Tweet Trend Over Time')
plt.xlabel('Date')
plt.ylabel('Number of Tweets')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ------------------- SENTIMENT DISTRIBUTION PIE CHART -------------------
# Count sentiment distribution
sentiment_counts = df['Sentiment'].value_counts()
labels = sentiment_counts.index.tolist()
sizes = sentiment_counts.values.tolist()

# Plot a pie chart of sentiment distribution
plt.figure(figsize=(6, 6))
plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140)
plt.axis('equal')  # Equal aspect ratio ensures the pie is circular
plt.title('Sentiment Distribution')
plt.show()

# ------------------- COMMAND LINE INTERFACE -------------------
def cli_sentiment_analysis():
    """
    Provides a simple CLI for sentiment analysis.
    Run this script with: python script_name.py --text "Your text here"
    """
    parser = argparse.ArgumentParser(description="Analyze text sentiment from the command line.")
    parser.add_argument('--text', type=str, help='Input text for sentiment analysis')
    args = parser.parse_args()

    if args.text:
        clean_text = preprocess_text(args.text)
        sentiment = get_sentiment(clean_text)
        print("Sentiment:", sentiment)
    else:
        print("Please use --text to provide input text.")

# Uncomment below if you want to run the CLI functionality directly
# if __name__ == "__main__":
#     cli_sentiment_analysis()
