from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.agents.orchestrator import app as karma_brain
from langchain_core.runnables.config import RunnableConfig

# 1. Initialize FastAPI
api = FastAPI(title="KarmaOS Mini API", version="1.0")

# 2. Define the exact JSON structure the frontend will send us
class ChatRequest(BaseModel):
    user_id: str
    message: str
    city: str = "Unknown"
    student: bool = False

# 3. Create the API Endpoint
@api.post("/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        # LangGraph will automatically fetch the past memory from Supabase.
        update_state = {
            "user_id": request.user_id,
            "user_message": request.message,
            "user_profile": {"city": request.city, "student": request.student}
        }
        
        print(f"\n📩 Incoming message from {request.user_id}: {request.message}")
        
        # 1. Explicitly declare this as a RunnableConfig to satisfy Pylance
        config: RunnableConfig = {"configurable": {"thread_id": request.user_id}}
        
        # 2. Add '# type: ignore' so Pylance stops yelling about the partial state dictionary
        result = karma_brain.invoke(update_state, config=config) # type: ignore
        
        # Return the final data back to the frontend
        return {
            "status": "success",
            "routed_agent": result.get("agent_decided", "unknown").upper(),
            "confidence": result.get("confidence", 0.0),
            "response": result.get("agent_response", "")
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 4. A simple health check endpoint
@api.get("/")
async def root():
    return {"message": "KarmaOS Backend is running!"}