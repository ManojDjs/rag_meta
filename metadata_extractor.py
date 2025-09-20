from typing import Optional

from pydantic import BaseModel, Field

from langchain_core.utils.function_calling import tool_example_to_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langchain_core.output_parsers.openai_tools import JsonOutputToolsParser
from langchain_core.runnables import RunnableLambda

class LMP(BaseModel):
    """Information about a Lifing document."""
    # This doc-string is sent to the LLM as the description of the schema,
    # and it can help to improve extraction results.

    # Note that:
    # 1. Each field is an `Optional` -- this allows the model to decline to extract it!
    # 2. Each field has a `description` -- this description is used by the LLM.
    # Having a good description can help improve extraction results.
    document_type: Optional[str] = Field(default=None, description="Document type provided with = sign in the query")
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

# Define the text to be processed.
text = "what the life of a HPTB for Trent 7000, document type = ESSAY"

# Invoke the chain with the text and the pre-formatted examples.
# The chain handles passing the inputs to the correct parts of the prompt and model.
response = chain.invoke({"text": text, "examples": messages})

print(response)
