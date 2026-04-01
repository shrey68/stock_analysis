def generate_decision(predicted_price: float, current_price: float, sentiment_score: float) -> str:
    """
    Combine: predicted price, current price, and sentiment score.
    Rules:
    * If predicted_price > current_price AND sentiment > 0 -> BUY
    * If predicted_price < current_price AND sentiment < 0 -> SELL
    * Else -> HOLD
    """
    if predicted_price > current_price and sentiment_score > 0:
        return "BUY"
    elif predicted_price < current_price and sentiment_score < 0:
        return "SELL"
    else:
        return "HOLD"
