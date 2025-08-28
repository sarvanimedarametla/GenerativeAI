from typing import Optional, Literal, List, Dict
from pydantic import BaseModel, Field

class NewsGenieState(BaseModel):

    #input/routing
    user_query: str
    intent: Optional[Literal["news","general"]] = None
    category: Optional[Literal["technology","finance","sports","world","local"]] = None
    
    # conversation history
    messages: List[Dict] = Field(default_factory=list)
    
    # NLP/enrichment
    entities: List[str] = Field(default_factory=list)

    #fetched data
    news_items: List[Dict] = Field(default_factory=list)
    web_results: List[Dict] = Field(default_factory=list)

    #generation
    draft: str = ""
    final_answer: str = ""
    # source tracking
    response_source: str = ""

    #ops&telemetry
    errors: List[str] = Field(default_factory=list)
    flags: Dict[str, bool] = Field(default_factory=dict)
