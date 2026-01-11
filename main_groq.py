import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# 1. Setup Groq LLM
llm = ChatGroq(
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
)

# 2. Setup Google Serper Tool
os.environ["SERPER_API_KEY"] = os.getenv("SERPER_API_KEY")
serper = GoogleSerperAPIWrapper()

# ==============================================================================
# 🤖 ROUTER: Decide what action to take
# ==============================================================================

def router_agent(query: str):
    """
    Routes queries to:
    - Search: for factual/current information
    - Code: for programming questions
    - Answer: for general knowledge
    """
    router_prompt = ChatPromptTemplate.from_template(
        """You are an intelligent router. Analyze this user question and determine what type of response is needed.

Question: {question}

Return ONLY ONE of these actions:
- SEARCH: For current events, recent news, or factual information
- CODE: For programming or code generation requests
- ANSWER: For general knowledge or conceptual questions

Return just the action name, nothing else."""
    )
    
    router_chain = router_prompt | llm | StrOutputParser()
    action = router_chain.invoke({"question": query}).strip().upper()
    
    return action

# ==============================================================================
# 📝 STEP 1: Router - Decide Action
# ==============================================================================

print("🚀 Starting Intelligent ReAct Agent...")
print("=" * 60)

# Change this to test with different questions!
query = "Who won the Best Actor Oscar in 2025?"
print(f"\n❓ Question: {query}\n")

print("📍 Step 1: Router - Determining action needed...\n")
action = router_agent(query)
print(f"✓ Action Determined: {action}\n")

# ==============================================================================
# 🔍 STEP 2: Execute Action (Conditional)
# ==============================================================================

web_results = ""

if action == "SEARCH":
    print("🔍 Step 2: Searching the web dynamically...\n")
    
    # Ask LLM to generate the search query (not hardcoded!)
    search_prompt = ChatPromptTemplate.from_template(
        """Generate the BEST search query for this question. 
        
Question: {question}

Return ONLY the search query string. No explanation, no quotes.
Example: "Best Actor Oscar 2024 winner" or "Super Bowl 2024 champion" """
    )
    
    search_chain = search_prompt | llm | StrOutputParser()
    search_query = search_chain.invoke({"question": query}).strip()
    
    print(f"Generated Search Query: \"{search_query}\"\n")
    
    # DYNAMIC SEARCH: Uses the LLM-generated query, not hardcoded!
    web_results = serper.run(search_query)
    print(f"✓ Results found: {len(web_results)} characters\n")

elif action == "CODE":
    print("💻 Step 2: Generating code...\n")
    web_results = "[Code generation mode - no web search needed]"

else:
    print("🧠 Step 2: Using general knowledge...\n")
    web_results = "[General knowledge mode - no web search needed]"

# ==============================================================================
# ✍️ STEP 3: Generate Answer with Action-Specific Prompt
# ==============================================================================

print("✍️  Step 3: Generating answer with context...\n")

# Use different prompts based on the action type
if action == "CODE":
    # Specialized prompt for coding
    answer_prompt = ChatPromptTemplate.from_template(
        """You are an expert Senior Developer. 
Write clean, efficient, and well-commented code for the following request.

Request: {question}

Provide the code in a markdown code block with the appropriate language specified."""
    )
else:
    # Standard prompt for Search/General Knowledge
    answer_prompt = ChatPromptTemplate.from_template(
        """You are a knowledgeable AI assistant. Based on the available context, answer the question accurately.

Context / Search Results:
{web_results}

Question: {question}

Provide a clear, complete answer."""
    )

answer_chain = answer_prompt | llm | StrOutputParser()

final_answer = answer_chain.invoke({
    "web_results": web_results,
    "question": query
})

print("=" * 60)
print("✅ FINAL ANSWER:")
print("=" * 60)
print(final_answer)
print("=" * 60)
