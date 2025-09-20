from typing import Optional, Dict, List, Any

from pydantic import BaseModel, Field

from langchain_core.utils.function_calling import tool_example_to_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnableLambda
from langgraph.graph import StateGraph, START, END
import mlflow

# Enabling tracing for LangGraph (LangChain)
mlflow.langchain.autolog()

# Optional: Set a tracking URI and an experiment
mlflow.set_tracking_uri("http://localhost:8080")
mlflow.set_experiment("LangGraph")

# Define the Pydantic model for structured output
class LMP(BaseModel):
    """Information about a Lifing document."""
    # This doc-string is sent to the LLM as the description of the schema,
    # and it can help to improve extraction results.
    document_type: Optional[str] = Field(
        default=None, description="Document type provided with = sign in the query"
    )
    engine: Optional[str] = Field(
        default=None, description="The Engine type of the air craft"
    )

# The examples are converted into a list of messages.
# This helps the LLM learn the correct structure and content for extraction.
examples = [
    (
        "What the base cycle for Trent 1000 TEN for document type =Technical document",
        LMP(document_type="Technical document", engine="Trent 1000 TEN"),
    ),
    (
        "Maximum life of HPTB for Trent 7000 for document type =LMP",
        LMP(document_type="LMP", engine="Trent 7000"),
    ),
    (
        "Lifng documents of Trent 7000 for document type =LMP",
        LMP(document_type="LMP", engine="Trent 7000"),
    ),
    (
        "Cycles capacity for Trent 7000 for document type =LMP",
        LMP(document_type="LMP", engine="Trent 7000"),
    ),
    (
        "Regulations of HPTB for Trent 7000 for document type =LMP",
        LMP(document_type="LMP", engine="Trent 7000"),
    ),
    (
        "Redtops of  Trent 7000 for document type =LMP",
        LMP(document_type="LMP", engine="Trent 7000"),
    ),
    (
        "Maximum life of HPTB for Trent 7000 for document type =LMP",
        LMP(document_type="LMP", engine="Trent 7000"),
    ),
]

messages = []
for txt, tool_call in examples:
    # The tool_example_to_messages function formats the examples correctly for the LLM
    # so that it understands the desired output.
    messages.extend(tool_example_to_messages(txt, [tool_call]))

# Define a custom prompt to provide instructions and any additional context.
# The 'MessagesPlaceholder' is used here to insert the example messages.
# This is a key step to make the in-context learning work.
prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert extraction algorithm. "
            "Only extract relevant information from the text. "
            "If you do not know the value of an attribute asked to extract, "
            "Please use example provided to learn the format of the output."
            "The value of a field is indicated by an equal sign (=) followed by the value. "
            "For example, 'document_type = LMP' means the document type is 'LMP'."
        ),
        # This placeholder is where the messages from the 'examples' list will be inserted.
        MessagesPlaceholder("examples"),
        ("human", "{text}"),
    ]
)

# Initialize the Ollama model.
llm = ChatOllama(
    model="mistral:latest",
    validate_model_on_init=True,
    temperature=0.1,
)

# Use with_structured_output to bind the Pydantic schema to the LLM.
# This prepares the LLM to output a structured JSON object.
structured_llm = llm.with_structured_output(schema=LMP)

# Create a chain that combines the prompt template and the structured LLM.
# This is the correct way to pass both the text and the examples to the model.
chain = prompt_template | structured_llm

# This function acts as the LangGraph node.
# It takes the graph's state and performs the extraction.
def extraction_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    A LangGraph node that performs structured information extraction from text.
    """
    # The state contains the 'text' to be processed and the 'examples' for context.
    text = state["text"]
    examples_for_node = state["examples"]
    
    # Invoke the pre-built chain to get the structured response.
    response = chain.invoke({"text": text, "examples": examples_for_node})
    
    # Return a dictionary to update the graph's state.
    # We now also return the original text to the state.
    return {"extracted_info": response, "text": text}

# Define the new LangGraph node for generating the final response.
def llm_response_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    A LangGraph node that generates a human-readable response based on extracted information.
    """
    # Get the original text and the extracted info from the state.
    original_query = state["text"]
    extracted_info = state["extracted_info"]
    
    # Create a new prompt for the final response.
    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the extracted information and the original query to generate a concise and relevant response. If you cannot find a value for an attribute, state that it is not available."),
        ("human", f"Original Query: {original_query}\nExtracted Filters: {extracted_info}"),
    ])
    
    # Create a new LLM chain for the final response.
    response_chain = final_prompt | llm
    
    # Invoke the chain to get the final response text.
    response_text = response_chain.invoke({})
    
    # Return the final response to update the state.
    return {"final_response": response_text.content}

# Define the LangGraph workflow.
graph_builder = StateGraph(Dict[str, Any])

# Add the extraction and response nodes to the graph.
graph_builder.add_node("extract", extraction_node)
graph_builder.add_node("llm_response", llm_response_node)

# Define the edges to connect the nodes in a sequence.
graph_builder.add_edge(START, "extract")
graph_builder.add_edge("extract", "llm_response")
graph_builder.add_edge("llm_response", END)

# Compile the graph.
graph = graph_builder.compile()

# Define the text to be processed.
text = "what the life of a HPTB for Trent 8000, document type = LMP"

# The state dictionary for the LangGraph invocation.
# This must contain all the inputs required by the nodes.
input_state = {
    "text": text,
    "examples": messages,
}

# Invoke the compiled graph with the initial state.
# The `stream()` method provides an iterator over the node outputs.
print("--- LangGraph Node Invocation Result ---")
for s in graph.stream(input_state):
    print(s)
print("--- End of LangGraph Node Invocation Result ---")
