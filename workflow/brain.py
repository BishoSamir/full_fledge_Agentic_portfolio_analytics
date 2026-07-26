import os
from langchain_core.messages import AIMessage , BaseMessage

from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
'''
To Do : 
   1) implement Fallback Model To prevent errors and delaying the responses
   2) add the cache mechinism to speed up the responses
   3) add the retry mechinism to retry the failed requests
'''
class AIBrain:
    def __init__(self, model: str = "openai/gpt-oss-120b" , api_key: str = "GROQ_API_KEY" , tools = None):
        self.model = model
        self.api_key =  os.getenv(api_key)
        self.tools = tools
        self.chat = ChatGroq(model=self.model , groq_api_key=self.api_key)
        self.binding_tools(tools)

    def binding_tools(self , tools):
        if tools:
            self.chat = self.chat.bind_tools(tools)

    def trigger_brain(self, full_input:list[BaseMessage] , structured_response) -> AIMessage:
        brain = self.chat.with_structured_output(structured_response)
        return brain.invoke(full_input)
        
        
        