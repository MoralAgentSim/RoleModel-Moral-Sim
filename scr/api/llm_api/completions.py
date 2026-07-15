from scr.api.llm_api.providers.completion_result import CompletionResult
from scr.models.prompt_manager.messages import Messages
from typing import Literal, Optional, Dict, Any

def get_completions(client, 
                   messages: Messages, 
                   model: str,
                   stream: bool = False,
                   response_format: Optional[Dict[str, str]] = None,
                   **kwargs) -> CompletionResult:
    """
    Get completions from the LLM client.
    
    Args:
        client: The LLM client instance
        messages (Messages): Message container
        model (str): Model to use for completion
        stream (bool, optional): Whether to stream the response. Defaults to True.
        response_format (Optional[Dict[str, str]]): Response format configuration.
            Example: {'type': 'json_object'} for JSON responses.
        **kwargs: Additional arguments to pass to the client
        
    Returns:
        str: The completion response
    """
    # Only add response_format to kwargs if it's provided
    if response_format is not None:
        kwargs['response_format'] = response_format
        
    return client.get_completion(messages.messages, model, stream=stream, **kwargs)