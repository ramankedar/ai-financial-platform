from typing import TypedDict
import requests # pyright: ignore[reportMissingModuleSource]
from langgraph.graph import StateGraph, END # pyright: ignore[reportMissingImports]
from langchain_huggingface import HuggingFacePipeline # pyright: ignore[reportMissingImports]
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from vector_store import store_news, search_news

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
    news_data: str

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

        Stock: {state.get('symbol')}
        
        {state.get('stock_data')}

        {state.get('prediction_data')}

        Recent News:
        {state.get('news_data')}
        
        Question: {state.get('question')}

        Explain clearly using stock data and news.
        """
        answer = llm.invoke(prompt)

        if not answer:
            answer = "Sorry, I couldn't generate an answer based on the data provided."

        return {'answer': answer}
    
    except Exception as e:
        return f"Error generating answer: {str(e)}"

# node 4: analyze question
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
    
# node 5: news api node
# def fetch_news(state: GraphState):
#     try:
#         symbol = state.get('symbol')

#         if not symbol:
#             return {"error": "Error: Stock symbol is required."}
        
#         NEWS_API_KEY = '59fab7f06fbe4924ae6a0f9f58a01890'
#         url = f'https://newsapi.org/v2/everything?q={symbol}&apiKey={NEWS_API_KEY}'
        
#         res = requests.get(url)
#         articles = res.json().get('articles', [])[:5]  # Get top 5 news articles

#         news_text = ""

#         for article in articles:
#             news_text += f"Title: {article.get('title')}\n"
#             news_text += f"Description: {article.get('description')}\n"
#             news_text += f"URL: {article.get('url')}\n\n"
        
#         return {'news_data': news_text if news_text else "No recent news found."}
    
#     except Exception as e:
#         return {'news_data': f"Error fetching news data: {str(e)}"}

def fetch_news(state: GraphState):
    try:
        symbol = state.get("symbol")

        API_KEY = "59fab7f06fbe4924ae6a0f9f58a01890"

        url = f"https://newsapi.org/v2/everything?q={symbol}&apiKey={API_KEY}"

        res = requests.get(url)
        articles = res.json().get("articles", [])[:5]

        news_list = [article.get("title") for article in articles]

        return {"news_data": news_list}

    except Exception as e:
        return {"news_data": [f"Error: {str(e)}"]}

# node 6: vector search
def process_news(state: GraphState):
    try:
        news_list = state.get("news_data", [])
        question = state.get("question", "")

        if not news_list:
            return {"news_data": "No news data available for vector search."}

        index = store_news(news_list)

        question = state.get("question", "")
        relevant_news = search_news(index, question)

        formatted_news = "\n".join(relevant_news)

        return {"news_data": formatted_news}

    except Exception as e:
        return {"news_data": f"Error processing news data: {str(e)}"}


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
builder.add_node('analyze_question', analyze_question)
builder.add_node('fetch_news', fetch_news)
builder.add_node('process_news', process_news)

# builder.set_entry_point('fetch_stock')
builder.set_entry_point('analyze_question')

builder.add_edge('analyze_question', 'fetch_stock')
builder.add_edge('fetch_stock', 'fetch_news')
builder.add_edge('fetch_news', 'process_news')
builder.add_conditional_edges('process_news', route_after_analysis)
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

