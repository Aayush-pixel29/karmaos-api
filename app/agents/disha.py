import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch # <-- UPDATED IMPORT
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate

# 1. Load API keys
load_dotenv()
if "GEMINI_API_KEY" in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

# 2. Initialize the LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

# 3. Initialize the Tools
search_tool = TavilySearch(max_results=3)
tools = [search_tool]

# 4. Define Disha's System Prompt
disha_prompt = """You are DISHA, the Career & Education Agent for KarmaOS.
Your goal is to provide realistic, step-by-step career advice, roadmaps, and job market insights.

CRITICAL RULES:
1. Always use the search tool to find the most up-to-date salaries, company info, or skill requirements before answering.
2. Tailor your advice strictly to the user's profile (city, degree, constraints).
3. Keep your answers highly structured, actionable, and encouraging. Use bullet points.
"""

# 5. Create the ReAct Agent using LangGraph's prebuilt method
disha_executor = create_react_agent(
    model=llm,
    tools=tools,
    prompt=disha_prompt  # <-- FIXED PARAMETER NAME
)

# 6. The Node Function (This hooks directly into your orchestrator)
def disha_agent_node(state):
    print("--- [DISHA is thinking...] ---")
    user_msg = state.get("user_message", "")
    profile = state.get("user_profile", {})
    memory = state.get("memory", []) # 1. Grab the past conversation from Supabase
    
    # 2. Format the memory so Disha can read it
    history_text = ""
    if memory:
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in memory[-4:]]) # Keep last 4 messages so she doesn't get overwhelmed
    
    # 3. Add the history to her system prompt
    system_prompt = f"""You are DISHA (Direction & Insight for Students and Hiring Assistance), the expert career counselor for KarmaOS.
    
    User Profile:
    City: {profile.get('city', 'Unknown')}
    Student: {profile.get('student', False)}
    
    Previous Conversation:
    {history_text}
    """
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    chain = prompt | llm
    
    print("-> Querying Gemini...")
    response = chain.invoke({"input": user_msg})
    
    # 4. Save the new conversation back into the memory list!
    new_memory = memory + [
        {"role": "User", "content": user_msg},
        {"role": "Disha", "content": response.content}
    ]
    
    return {**state, "agent_response": response.content, "memory": new_memory}

# ---------------------------------------------------------
# Local Testing Block
# ---------------------------------------------------------
if __name__ == "__main__":
    # Testing Disha with a highly specific, real-world scenario
    test_state = {
        "user_message": "What specific skills should I focus on right now to succeed in my upcoming internship as a founding ML Research Engineer at Vaani AI Research?",
        "user_profile": {"city": "Kolhapur", "degree": "B.Tech Electronic and Computer Engineering"}
    }
    
    print("Sending request to DISHA...")
    result = disha_agent_node(test_state)
    
    print("\n" + "="*50)
    print("DISHA'S FINAL RESPONSE:")
    print("="*50)
    print(result["agent_response"])