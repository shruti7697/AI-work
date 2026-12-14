from typing import TypedDict, Literal, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class LumiState(TypedDict, total=False):
    user_id: str
    message: str
    generatedResp: str
    response: str
    memory_context: str
    memory_retrieval_failed: bool
    memory_store_failed: bool
    

    input_validate: bool
    output_validate: bool

    risk_category: str
    generation_failed: bool

    messages : Annotated[list[BaseMessage],add_messages]
    status: Literal["success","fallback","error"]


