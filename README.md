# Hybrid Stock Analysis System

A hybrid stock analysis pipeline that combines **Machine Learning (Random Forest)** price prediction, **Sentiment Analysis (TextBlob)**, **rule-based trading signals**, **Matplotlib visualization**, and a **multi-agent AI system (CrewAI + Ollama)** to generate structured investment reports from a single CLI command.

## Features

- **Historical Data & ML Forecasting**: Fetches 2 years of historical stock data using `yfinance`, engineers technical features (`Close`, `MA10`, `MA50`, `Daily_Return`), and trains a `RandomForestRegressor` to predict the next trading day's closing price.
- **Model Evaluation**: Evaluates predictions on a chronological 80/20 train/test split using **MSE**, **RMSE**, and feature importances.
- **Sentiment Analysis**: Computes average polarity scores (`-1.0` to `+1.0`) across financial text using `TextBlob`.
- **Preliminary Decision Engine**: Combines the predicted price trend and sentiment polarity into a clear `BUY`, `HOLD`, or `SELL` signal.
- **Visualization**: Saves a PNG chart (`<SYMBOL>_stock_plot.png`) comparing historical closing prices against the current and predicted prices.
- **Multi-Agent AI Reporting**: Orchestrates three sequential `CrewAI` agents powered by a local `Ollama` (`mistral`) model to produce a plain-text investment analysis report.

## How It Works

Running `src/stock_analysis/main.py <SYMBOL>` executes a 5-stage pipeline:

```mermaid
flowchart LR
    A["1. Random Forest ML<br/>(yfinance + scikit-learn)"] --> C["3. Decision Engine<br/>(BUY / HOLD / SELL)"]
    B["2. Sentiment Analysis<br/>(TextBlob)"] --> C
    A --> D["4. Visualization<br/>(Matplotlib PNG)"]
    A --> E["5. CrewAI Multi-Agent Report<br/>(Ollama / Mistral)"]
    B --> E
    C --> E
```

### Decision Logic

Implemented in `src/stock_analysis/models/decision.py`:

| Condition | Preliminary Decision |
| --- | --- |
| `predicted_price > current_price` **and** `sentiment_score > 0` | `BUY` |
| `predicted_price < current_price` **and** `sentiment_score < 0` | `SELL` |
| Otherwise | `HOLD` |

### CrewAI Agent Workflow

Defined in `src/stock_analysis/crew.py` and configured via YAML files in `src/stock_analysis/config/`:

1. **Expert Financial Analyst** (`financial_analyst`): Reviews the current price, predicted price, MSE, and RMSE to assess model confidence and price trajectory.
2. **Market Research Analyst** (`research_analyst`): Interprets the sentiment score alongside broader market trends to highlight catalysts and risks.
3. **Lead Investment Advisor** (`investment_advisor`): Synthesizes the previous outputs and the preliminary ML decision into a final report containing:
   - Financial Insights
   - Market Trends & Sentiment
   - Key Risks
   - Final Recommendation (`BUY` / `HOLD` / `SELL`)

## Project Structure

```text
stock_analysis_system/
├── requirements.txt
├── AMZN_stock_plot.png
├── MBG_stock_plot.png
├── TSLA_stock_plot.png
└── src/
    └── stock_analysis/
        ├── main.py                 # CLI entry point orchestrating the 5-step pipeline
        ├── crew.py                 # CrewAI sequential agent & task runner (Ollama/Mistral)
        ├── config/
        │   ├── agents.yaml         # Agent roles, goals, and backstories
        │   └── tasks.yaml          # Task descriptions and expected outputs
        ├── models/
        │   ├── rf_model.py         # Data fetching, feature engineering, Random Forest model
        │   ├── evaluation.py       # MSE and RMSE metrics
        │   ├── sentiment.py        # TextBlob polarity scoring
        │   └── decision.py         # Rule-based BUY/HOLD/SELL logic
        └── utils/
            └── visualization.py    # Matplotlib stock price plotting
```

## Prerequisites

- **Python** 3.10+ (recommended)
- **[Ollama](https://ollama.com/)** installed and running locally
- The **`mistral`** model pulled in Ollama:

```bash
ollama pull mistral
```

## Installation

1. **Clone the repository:**

```bash
git clone https://github.com/shrey68/stock_analysis.git
cd stock_analysis
```

2. **Create and activate a virtual environment (optional, recommended):**

```bash
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

## Usage

Make sure Ollama is running (`ollama serve` if it is not already running as a background service), then run:

```bash
python src/stock_analysis/main.py TSLA
```

Replace `TSLA` with any valid Yahoo Finance ticker symbol (e.g., `AAPL`, `AMZN`, `MSFT`, `MBG`).

### What You Get

1. **Console output** showing:
   - Current price, predicted next-day price, MSE, RMSE, and Random Forest feature importances
   - Sentiment score (`-1.0` to `1.0`)
   - Preliminary ML decision (`BUY`, `HOLD`, or `SELL`)
   - Final AI-generated investment report from CrewAI
2. **Chart image** saved in the working directory as `<SYMBOL>_stock_plot.png`.

## Sample Output Chart

Example plot generated for `TSLA`:

![TSLA Stock Price Prediction](TSLA_stock_plot.png)

*(Sample charts for `AMZN` and `MBG` are also included in the repository.)*

## Customization

- **Change the LLM**: Update `llm_model = "ollama/mistral"` in `src/stock_analysis/crew.py` to any model supported by Ollama / LiteLLM.
- **Customize agent prompts**: Edit `src/stock_analysis/config/agents.yaml` and `src/stock_analysis/config/tasks.yaml`.
- **Use custom sentiment texts**: Call `analyze_sentiment(texts)` from `src/stock_analysis/models/sentiment.py` with your own list of headlines or financial snippets.

## Current Limitations & Potential Improvements

- **Sample Sentiment Data**: `main.py` currently calls `get_sample_sentiment()`, which scores four hardcoded sample sentences rather than fetching live news for the requested ticker.
- **Basic Feature Set**: The Random Forest model uses `Close`, `MA10`, `MA50`, and `Daily_Return` for next-day prediction; adding indicators like RSI, MACD, or trading volume could be explored.
- **Unpinned Dependencies**: `requirements.txt` lists package names without fixed versions.

## Disclaimer

This project is intended for **educational and research purposes only**. Stock price predictions and AI-generated reports do not constitute financial or investment advice. Always conduct your own research before making investment decisions.
