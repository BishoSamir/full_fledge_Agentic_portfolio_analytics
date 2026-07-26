from workflow.graph import app 
import json 
from langchain.messages import HumanMessage

with open("./data/portfolio_holdings.json", "r") as f:
    portfolio_data = json.load(f)

with open("./data/output_analytics.json", "r") as f:
    portfolio_analytics = json.load(f)
user_input = """
tell me what is my name
"""

initial_state = {
    "messages": [HumanMessage(content=user_input)],
    "portfolio_data": portfolio_data,
    "portfolio_analytics": portfolio_analytics
}

for s in app.stream(initial_state):
    print(s)