import json
from pydantic import BaseModel

class CompletionResult(BaseModel):
    """
    Encapsulates the result from a completion request.
    
    Attributes:
        content (str): The primary completion content.
        reasoning (str): Additional reasoning content if provided.
    """
    content: str
    reasoning: str = "" 
    
    def model_dump_json(self, **kwargs):
        """Return a JSON string representation of the model"""
        return json.dumps(self.model_dump(), **kwargs)
    
    def model_dump(self):
        """Return a dict representation of the model"""
        return {"content": self.content, "reasoning": self.reasoning} 