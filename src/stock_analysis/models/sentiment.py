from textblob import TextBlob

def analyze_sentiment(texts):
    """
    Analyzes multiple financial/news sentences.
    Returns average sentiment score between -1 and +1.
    """
    if not texts:
        return 0.0
        
    scores = []
    for text in texts:
        blob = TextBlob(text)
        scores.append(blob.sentiment.polarity)
        
    average_score = sum(scores) / len(scores)
    return average_score

def get_sample_sentiment():
    """Returns sentiment based on hardcoded sample sentences."""
    sample_texts = [
        "The company's revenue grew significantly this quarter, beating expectations.",
        "There are concerns about supply chain disruptions affecting future profitability.",
        "Management announced a massive share buyback program, boosting investor confidence.",
        "Inflation and interest rate hikes could put pressure on margins."
    ]
    return analyze_sentiment(sample_texts)
