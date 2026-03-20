import requests
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# =========================
# Load Model (FLAN-T5)
# =========================
model_name = "google/flan-t5-small"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=100
)

llm = HuggingFacePipeline(pipeline=pipe)

# =========================
# Tool 1: Stock Data
# =========================
def get_stock_price(symbol: str) -> str:
    """
    Fetch current stock data (price, high, low, volume)
    for a given stock symbol from Node API.
    """
    try:
        res = requests.get(f"http://localhost:3000/stock/{symbol}")
        data = res.json()

        return f"""
        Current Price: {data.get("price")}
        High: {data.get("high")}
        Low: {data.get("low")}
        Volume: {data.get("volume")}
        """

    except Exception as e:
        return f"Error fetching stock data: {str(e)}"


# =========================
# Tool 2: ML Prediction
# =========================
def get_stock_prediction(symbol: str) -> str:
    """
    Fetch predicted stock price and model error (MAE)
    from ML service for a given stock symbol.
    """
    try:
        res = requests.get(f"http://localhost:8000/predict/{symbol}")
        data = res.json()

        return f"""
        Predicted Price: {data.get("predicted_next_close")}
        Model Error: {data.get("model_error_mae")}
        """

    except Exception as e:
        return f"Error fetching prediction: {str(e)}"


# =========================
# Main AI Function
# =========================
def get_ai_response(symbol: str, question: str) -> str:
    """
    Generate AI-based financial analysis for a stock
    using real-time data + ML predictions.
    """

    # 1. Fetch data
    stock_data = get_stock_price(symbol)
    prediction_data = get_stock_prediction(symbol)

    # 2. Build prompt
    prompt = f"""
    Answer as a financial analyst in simple terms.

    Stock: {symbol}

    {stock_data}

    {prediction_data}

    Question: {question}
    """

    try:
        # 3. Generate response
        answer = llm.invoke(prompt)

        return answer.strip() if answer else "Sorry, I couldn't generate an answer."

    except Exception as e:
        return f"Error generating AI response: {str(e)}"
    

