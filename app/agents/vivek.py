import os
import json
from dotenv import load_dotenv
from typing import List
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Load API keys
load_dotenv()
if "GEMINI_API_KEY" in os.environ:
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

# 2. Define the STRICT Output Schema using Pydantic
class DecisionResult(BaseModel):
    pros: List[str] = Field(description="A list of 3 to 5 strong pros for this decision.")
    cons: List[str] = Field(description="A list of 3 to 5 strong cons or risks for this decision.")
    risk_score: int = Field(description="A score from 1 to 10 evaluating the risk level (10 is extremely risky).")
    final_recommendation: str = Field(description="A concise, 2-sentence final verdict on what the user should do.")

# 3. Initialize the LLM (Low temperature for logical, analytical thinking)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)

# 4. Bind the schema to the LLM
# This is the magic line that forces Gemini to return JSON instead of text
vivek_llm = llm.with_structured_output(DecisionResult)

# 5. The Node Function
def vivek_agent_node(state):
    print("--- [VIVEK is analyzing the decision...] ---")
    
    user_msg = state.get("user_message", "")
    profile = state.get("user_profile", {})
    
    prompt = f"""You are VIVEK, the Decision Analysis Agent for KarmaOS.
    Analyze the user's dilemma and provide a highly objective breakdown.
    
    User Profile: {profile}
    User Dilemma: {user_msg}
    
    You MUST respond using the strict JSON schema provided.
    """
    
    # Invoke the LLM. It will return a validated Python object!
    result = vivek_llm.invoke([HumanMessage(content=prompt)])
    
    # For now, we will format this JSON into a nice readable string for the terminal.
    # Later, in the FastAPI layer, we will send the raw JSON straight to Flutter!
    if isinstance(result, dict):
         # Sometimes LangChain returns a dict directly
         formatted_response = json.dumps(result, indent=2)
    else:
         # Usually it returns the Pydantic object
         formatted_response = f"""
VIVEK'S ANALYSIS:
-----------------
✅ PROS:
{chr(10).join(['- ' + p for p in result.pros])}

❌ CONS:
{chr(10).join(['- ' + c for c in result.cons])}

⚠️ RISK SCORE: {result.risk_score}/10

💡 RECOMMENDATION: 
{result.final_recommendation}
"""
    
    return {**state, "agent_response": formatted_response.strip()}

# ---------------------------------------------------------
# Local Testing Block
# ---------------------------------------------------------
if __name__ == "__main__":
    test_state = {
        "user_message": "I am thinking about taking a 1-month remote internship at Cognifyz Technologies while simultaneously studying for my final year engineering exams. Should I do it?",
        "user_profile": {"city": "Chakan", "degree": "Electronic and Computer Engineering", "age": 21}
    }
    
    print("Sending dilemma to VIVEK...")
    result = vivek_agent_node(test_state)
    print("\n" + result["agent_response"])