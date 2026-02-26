import os
from dotenv import load_dotenv
from typing import TypedDict, List
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI

from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver

# 1. IMPORT YOUR REAL AGENTS HERE
from app.agents.disha import disha_agent_node as real_disha_node
from app.agents.vivek import vivek_agent_node as real_vivek_node
from app.agents.paisa import paisa_agent_node as real_paisa_node

load_dotenv()
if "GEMINI_API_KEY" in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

class KarmaState(TypedDict):
    user_id:       str
    user_message:  str
    user_profile:  dict
    agent_decided: str
    tool_calls:    List[dict]
    tool_results:  List[dict]
    agent_response: str
    memory:        List[dict]
    confidence:    float

class AgentDecision(BaseModel):
    agent: str = Field(description="Must be one of: 'disha', 'paisa', or 'vivek'.")
    confidence: float = Field(description="Confidence score from 0.0 to 1.0")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
router_llm = llm.with_structured_output(AgentDecision)

def karma_router(state: KarmaState) -> KarmaState:
    msg = state.get("user_message", "")
    profile = state.get("user_profile", {})
    
    prompt = f"""You are the KarmaOS router. Classify this message and route it to the correct expert agent.
    
    Agents:
    - disha: Career, job market, skills, internships, education.
    - paisa: Finance, money, bank statements, reading PDFs, summarizing documents, extracting info from files.
    - vivek: General decision making, pros/cons, life choices, purchasing decisions.
    
    Message: {msg}
    User Profile: {profile}
    """
    
    result = router_llm.invoke(prompt)
    
    if isinstance(result, dict):
        agent_name = result.get("agent", "vivek")
        conf_score = result.get("confidence", 0.0)
    else:
        agent_name = result.agent # type: ignore
        conf_score = result.confidence # type: ignore
        
    return {**state, "agent_decided": agent_name, "confidence": conf_score}

def route_to_agent(state: KarmaState) -> str:
    return state.get("agent_decided", "vivek")

# We leave Paisa as a mock because we haven't built him yet!
##def paisa_agent_node(state: KarmaState): return {**state, "agent_response": "Paisa (Finance Agent) will handle this!"}

# BUILD THE GRAPH WITH REAL AGENTS
graph = StateGraph(KarmaState)
graph.add_node("router",  karma_router)
graph.add_node("disha",   real_disha_node)   # <--- REAL DISHA CONNECTED
graph.add_node("paisa",   real_paisa_node)
graph.add_node("vivek",   real_vivek_node)   # <--- REAL VIVEK CONNECTED

graph.set_entry_point("router")
graph.add_conditional_edges("router", route_to_agent, {"disha": "disha", "paisa": "paisa", "vivek": "vivek"})

graph.add_edge("disha", END)
graph.add_edge("paisa", END)
graph.add_edge("vivek", END)

# ---------------------------------------------------------
# Connect Supabase Memory
# ---------------------------------------------------------
db_uri = os.getenv("SUPABASE_DB_URL")

if db_uri:
    # 1. Create a connection pool to Supabase
    pool = ConnectionPool(conninfo=db_uri, kwargs={"autocommit": True})
    
    # 2. Initialize the Postgres checkpointer
    checkpointer = PostgresSaver(pool)
    
    # 3. Create the required tables in Supabase (only runs the very first time)
    checkpointer.setup()
    
    # 4. Compile the graph with cloud memory!
    app = graph.compile(checkpointer=checkpointer)
    print("✅ Supabase Memory Connected!")
else:
    app = graph.compile()
    print("⚠️ Running without memory (No SUPABASE_DB_URL found).")