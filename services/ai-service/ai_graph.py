from typing import TypedDict
import requests
from langgraph.graph import StateGraph, END
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# 1. load model
model_name = 'google/flan-t5-small'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

pipe = pipeline(
    'text-generation',
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=100
)

llm = HuggingFacePipeline(pipeline=pipe)

# defining state
class GraphState(TypedDict):
    symbol: str
    question: str
    stock_data: str
    prediction_data: str
    answer: str
    use_prediction: bool

# nodel 1: get stock data
def fetch_stock(state: GraphState):
    try:
        symbol = state.get('symbol')

        if not symbol:
            return {"error": "Error: Stock symbol is required."}

        res = requests.get(f'http://localhost:3000/stock/{symbol}')
        data = res.json()

        stock_data = f"""
        Current Price: {data.get("price")}
        High: {data.get("high")}
        Low: {data.get("low")}
        Volume: {data.get("volume")}
        """
        return {'stock_data': stock_data}
    
    except Exception as e:
        return f"Error fetching stock data: {str(e)}"
    
# node 2: get ml prediction
def fetch_prediction(state: GraphState):
    try:
        symbol = state.get('symbol')

        if not symbol:
            return {"error": "Error: Stock symbol is required."}
        
        res = requests.get(f'http://localhost:8000/predict/{symbol}')
        data = res.json()

        prediction_data = f"""
        Predicted Price: {data.get("predicted_next_close")}
        Model Error: {data.get("model_error_mae")}
        """
        return {'prediction_data': prediction_data}
    
    except Exception as e:
        return f"Error fetching prediction data: {str(e)}"
    
# node 3: generate answer
def generate_answer(state: GraphState):
    try:
        prompt = f"""
        Answer the following question as a financial analyst.

        Stock: {state['symbol']}
        Current Price: {state['stock_data']}
        Predicted Price: {state['prediction_data']}
        
        Question: {state['question']}

        Give a clear and simple explanation.
        """
        answer = llm.invoke(prompt)

        if not answer:
            answer = "Sorry, I couldn't generate an answer based on the data provided."

        return {'answer': answer}
    
    except Exception as e:
        return f"Error generating answer: {str(e)}"

# node 4: analyse question
def analyze_question(state: GraphState):
    try:
        question = state.get('question', '').lower()

        prompt = f"""
        You are an AI assistant.

        Decide whether the question requires stock price prediction to answer.
        
        Question: {question}

        Answer only with: "YES" if prediction is needed, or "NO" if it's not.
        """

        response = llm.invoke(prompt).strip().upper()

        if "YES" in response:
            return {'use_prediction': True}
        else:
            return {'use_prediction': False}

        # if 'predict' in question or 'future' in question:
        #     return {'use_prediction': True}
        # else:
        #     return {'use_prediction': False}
    
    except Exception as e:
        return f"Error analyzing question: {str(e)}"
    
def route_after_analysis(state: GraphState):
    if state.get('use_prediction'):
        return 'fetch_prediction'
    else:        
        return 'generate_answer'
    
# build graph
builder = StateGraph(GraphState)

builder.add_node('fetch_stock', fetch_stock)
builder.add_node('fetch_prediction', fetch_prediction)
builder.add_node('generate_answer', generate_answer)

# builder.set_entry_point('fetch_stock')
builder.set_entry_point('analyze_question')

builder.add_edge('analyze_question', 'fetch_stock')
builder.add_conditional_edges('analyze_question', route_after_analysis)
builder.add_edge('fetch_stock', 'fetch_prediction')
builder.add_edge('fetch_prediction', 'generate_answer')
builder.add_edge('generate_answer', END)

graph = builder.compile()

# run graph
def run_graph(symbol: str, question: str):
    result = graph.invoke({
        'symbol': symbol,
        'question': question
    })

    return result['answer']

