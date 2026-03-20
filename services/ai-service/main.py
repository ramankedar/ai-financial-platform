from fastapi import FastAPI
import requests
from transformers import pipeline
from ai_chain import get_ai_response
from ai_graph import run_graph
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

app = FastAPI()

# Load local model (lightweight)
# generator = pipeline("text-generation", model="distilgpt2")
# generator = pipeline('text-generation', model='google/flan-t5-base')
# generator = pipeline('text-generation', model='tiiuae/falcon-rw-1b')
generator = pipeline('text-generation', model='google/flan-t5-small')

ML_API = "http://localhost:8000"
NODE_API = "http://localhost:3000"


@app.get("/")
def home():
    return {"message": "AI Service is up and running!"}

@app.get("/ask/{symbol}")
def ask(symbol: str, question: str):
    try:
        answer = run_graph(symbol, question)
        return {
            "symbol": symbol,
            "question": question,
            "answer": answer
        }
    except Exception as e:
        return f"Error: {str(e)}"

# @app.get("/ask/{symbol}")
# def ask_ai(symbol: str, question: str):
#     try:
#         # 1. Get ML data
#         ml_res = requests.get(f"{ML_API}/predict/{symbol}").json()

#         # 2. Get stock data
#         stock_res = requests.get(f"{NODE_API}/stock/{symbol}").json()

#         # 3. Create prompt
#         prompt = f"""
#         Answer the following question as a financial analyst.

#         Stock: {symbol}
#         Current Price: {stock_res.get("price")}
#         Predicted Price: {ml_res.get("predicted_next_close")}
#         Model Error: {ml_res.get("model_error_mae")}

#         Question: {question}

#         Give a clear and simple explanation.
#         """

#         # 4. Generate answer
#         result = generator(prompt, max_length=200, do_sample=True, temperature=0.7)
#         answer = result[0]["generated_text"].strip()

#         if not answer:
#             answer = "Sorry, I couldn't generate an answer based on the data provided."

#         return {
#             "symbol": symbol,
#             "answer": answer
#         }

#     except Exception as e:
#         return {"error": str(e)}


# commenting below code and adding new run_graph code to test graph execution
# def ask(symbol:str, question:str):
#     try:
#         answer = get_ai_response(symbol, question)
#         return {
#             "symbol": symbol,
#             "question": question,
#             "answer": answer
#         }
#     except Exception as e:
#         return f"Error: {str(e)}"




