import matplotlib.pyplot as plt

def plot_stock_data(data, symbol, predicted_price, current_price, output_filename="stock_plot.png"):
    """
    Plot historical stock prices and visualize the predicted price
    as a horizontal line.
    """
    plt.figure(figsize=(10, 6))
    
    # Plot historical closing prices
    plt.plot(data.index, data['Close'], label='Historical Close Price', color='blue')
    
    # Add a horizontal line for the predicted price
    plt.axhline(y=predicted_price, color='red', linestyle='--', label=f'Predicted Price: ${predicted_price:.2f}')
    
    # Optional: Plot Current price line for comparison
    plt.axhline(y=current_price, color='green', linestyle=':', label=f'Current Price: ${current_price:.2f}')
    
    plt.title(f"{symbol} Stock Price Prediction")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    
    plt.savefig(output_filename)
    print(f"Visualization saved to {output_filename}")
    plt.close()
