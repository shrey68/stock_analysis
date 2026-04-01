import argparse
import sys
import os

# Add the project directory to sys.path so 'src' can be found regardless of how it's executed
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.stock_analysis.models.rf_model import fetch_and_predict
from src.stock_analysis.models.sentiment import get_sample_sentiment
from src.stock_analysis.models.decision import generate_decision
from src.stock_analysis.utils.visualization import plot_stock_data
from src.stock_analysis.crew import run_crew_analysis

def main():
    parser = argparse.ArgumentParser(description="Hybrid Stock Analysis System")
    parser.add_argument("symbol", type=str, help="Stock symbol to analyze (e.g., AAPL, TSLA)")
    args = parser.parse_args()
    
    symbol = args.symbol.upper()
    print(f"Starting analysis for {symbol}...\n")
    
    # 1. Machine Learning Prediction
    try:
        print("[1/5] Running Machine Learning Prediction (Random Forest)...")
        predicted_price, data, mse, rmse, current_price, importances = fetch_and_predict(symbol)
    except Exception as e:
        print(f"Error during ML prediction: {e}")
        sys.exit(1)
        
    print(f"  Current Price:   ${current_price:.2f}")
    print(f"  Predicted Price: ${predicted_price:.2f}")
    print(f"  MSE: {mse:.4f} | RMSE: {rmse:.4f}")
    print("  Feature Importances:")
    for feat, imp in importances:
        print(f"    - {feat}: {imp:.4f}")
    print()

    # 2. Sentiment Analysis
    print("[2/5] Running Sentiment Analysis...")
    sentiment_score = get_sample_sentiment()
    print(f"  Sentiment Score: {sentiment_score:.4f} (Scale: -1.0 to 1.0)\n")

    # 3. Decision Logic
    print("[3/5] Generating ML-based Decision...")
    ml_decision = generate_decision(predicted_price, current_price, sentiment_score)
    print(f"  Preliminary ML Decision: {ml_decision}\n")

    # 4. Visualization
    print("[4/5] Generating Visualization...")
    output_filename = f"{symbol}_stock_plot.png"
    plot_stock_data(data, symbol, predicted_price, current_price, output_filename)
    print()
    
    # 5. Multi-Agent AI System
    print("[5/5] Running Multi-Agent AI (CrewAI) for final report...")
    try:
        final_report = run_crew_analysis(
            symbol=symbol,
            predicted_price=predicted_price,
            current_price=current_price,
            mse=mse,
            rmse=rmse,
            sentiment_score=sentiment_score,
            ml_decision=ml_decision
        )
    except Exception as e:
        print(f"Error during CrewAI execution: {e}")
        print("Please ensure Ollama is running and 'mistral' model is installed.")
        sys.exit(1)
        
    print("\n" + "="*80)
    print(f"FINAL AI GENERATED REPORT FOR {symbol}")
    print("="*80)
    print(final_report)
    print("="*80)

if __name__ == "__main__":
    main()
