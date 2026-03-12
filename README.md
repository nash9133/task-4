import re
import pandas as pd
from textblob import TextBlob
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk
import warnings

warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')


class SentimentAnalyzer:
    """
    A comprehensive sentiment analysis class for analyzing tweets, reviews, and other text data.
    Uses multiple NLP approaches: TextBlob and VADER (NLTK).
    """
    
    def __init__(self):
        """Initialize the sentiment analyzer with VADER and TextBlob."""
        self.sia = SentimentIntensityAnalyzer()
        self.stop_words = set(stopwords.words('english'))
    
    def clean_text(self, text):
        """
        Clean and preprocess the text data.
        
        Args:
            text (str): Raw text to clean
            
        Returns:
            str: Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def analyze_with_textblob(self, text):
        """
        Perform sentiment analysis using TextBlob.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Polarity, subjectivity, and sentiment label
        """
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        # Determine sentiment label
        if polarity > 0.1:
            sentiment = 'Positive'
        elif polarity < -0.1:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'
        
        return {
            'polarity': round(polarity, 4),
            'subjectivity': round(subjectivity, 4),
            'sentiment': sentiment
        }
    
    def analyze_with_vader(self, text):
        """
        Perform sentiment analysis using VADER (Valence Aware Dictionary and sEntiment Reasoner).
        Better for social media text (tweets, reviews).
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Compound score and sentiment label
        """
        scores = self.sia.polarity_scores(text)
        compound = scores['compound']
        
        # Determine sentiment label based on compound score
        if compound >= 0.05:
            sentiment = 'Positive'
        elif compound <= -0.05:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'
        
        return {
            'positive': round(scores['pos'], 4),
            'negative': round(scores['neg'], 4),
            'neutral': round(scores['neu'], 4),
            'compound': round(compound, 4),
            'sentiment': sentiment
        }
    
    def analyze_single_text(self, text, method='vader'):
        """
        Analyze sentiment of a single text.
        
        Args:
            text (str): Text to analyze
            method (str): 'vader' or 'textblob'
            
        Returns:
            dict: Complete analysis results
        """
        cleaned_text = self.clean_text(text)
        
        if not cleaned_text:
            return {'error': 'Text is empty after cleaning'}
        
        result = {
            'original_text': text,
            'cleaned_text': cleaned_text,
            'method': method
        }
        
        if method == 'vader':
            result.update(self.analyze_with_vader(cleaned_text))
        elif method == 'textblob':
            result.update(self.analyze_with_textblob(cleaned_text))
        else:
            return {'error': 'Invalid method. Use "vader" or "textblob"'}
        
        return result
    
    def analyze_batch(self, texts, method='vader'):
        """
        Analyze sentiment of multiple texts.
        
        Args:
            texts (list): List of texts to analyze
            method (str): 'vader' or 'textblob'
            
        Returns:
            pd.DataFrame: Results with sentiment analysis
        """
        results = []
        
        for text in texts:
            result = self.analyze_single_text(text, method)
            results.append(result)
        
        return pd.DataFrame(results)
    
    def analyze_csv(self, filepath, text_column, method='vader'):
        """
        Analyze sentiment from a CSV file.
        
        Args:
            filepath (str): Path to CSV file
            text_column (str): Name of column containing text
            method (str): 'vader' or 'textblob'
            
        Returns:
            pd.DataFrame: Original data with sentiment analysis results
        """
        df = pd.read_csv(filepath)
        
        if text_column not in df.columns:
            return f"Column '{text_column}' not found in CSV"
        
        results = []
        for text in df[text_column]:
            result = self.analyze_single_text(text, method)
            results.append(result)
        
        results_df = pd.DataFrame(results)
        
        # Combine original data with sentiment analysis
        output_df = pd.concat([df, results_df[['sentiment', 'compound' if method == 'vader' else 'polarity']]], axis=1)
        
        return output_df
    
    def get_sentiment_distribution(self, texts, method='vader'):
        """
        Get distribution of sentiments across multiple texts.
        
        Args:
            texts (list): List of texts to analyze
            method (str): 'vader' or 'textblob'
            
        Returns:
            dict: Count and percentage of each sentiment
        """
        df = self.analyze_batch(texts, method)
        sentiment_counts = df['sentiment'].value_counts()
        sentiment_percentage = (df['sentiment'].value_counts() / len(df) * 100).round(2)
        
        return {
            'counts': sentiment_counts.to_dict(),
            'percentages': sentiment_percentage.to_dict()
        }


# Example usage
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = SentimentAnalyzer()
    
    # Example 1: Single text analysis
    print("=" * 60)
    print("SINGLE TEXT ANALYSIS")
    print("=" * 60)
    
    tweet = "I absolutely love this product! It's amazing and works perfectly!"
    result = analyzer.analyze_single_text(tweet, method='vader')
    print(f"\nTweet: {tweet}")
    print(f"Sentiment: {result['sentiment']}")
    print(f"Compound Score: {result['compound']}")
    print(f"Positive: {result['positive']}, Negative: {result['negative']}, Neutral: {result['neutral']}")
    
    # Example 2: Multiple texts analysis
    print("\n" + "=" * 60)
    print("MULTIPLE TEXTS ANALYSIS")
    print("=" * 60)
    
    reviews = [
        "This product is terrible. Complete waste of money!",
        "It's okay, nothing special but does the job.",
        "Outstanding quality and excellent customer service!",
        "I'm very disappointed with this purchase.",
        "Best investment I've made this year!"
    ]
    
    results_df = analyzer.analyze_batch(reviews, method='vader')
    print("\n" + results_df.to_string())
    
    # Example 3: Sentiment distribution
    print("\n" + "=" * 60)
    print("SENTIMENT DISTRIBUTION")
    print("=" * 60)
    
    distribution = analyzer.get_sentiment_distribution(reviews, method='vader')
    print(f"\nSentiment Counts: {distribution['counts']}")
    print(f"Sentiment Percentages: {distribution['percentages']}")
    
    # Example 4: TextBlob analysis
    print("\n" + "=" * 60)
    print("TEXTBLOB ANALYSIS")
    print("=" * 60)
    
    text = "The movie was fantastic! I really enjoyed every moment."
    textblob_result = analyzer.analyze_single_text(text, method='textblob')
    print(f"\nText: {text}")
    print(f"Polarity: {textblob_result['polarity']}")
    print(f"Subjectivity: {textblob_result['subjectivity']}")
    print(f"Sentiment: {textblob_result['sentiment']}")# task-4
