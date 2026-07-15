from scr.api.llm_api.config import load_config_from_env, ProviderConfig
from scr.api.llm_api.providers import get_provider
from scr.api.llm_api.providers.completion_result import CompletionResult
from typing import List, Dict

class LLMClient:
    """Client for interacting with LLM providers."""
    
    def __init__(self, config: ProviderConfig):
        """Initialize the client with a provider configuration."""
        self.config = config
        ProviderClass = get_provider(config.provider)
        self.provider = ProviderClass(config)
    
    def get_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        stream: bool = False,
        **kwargs: any
    ) -> CompletionResult:
        """
        Get a completion from the provider.
        
        Args:
            messages (List[Dict[str, str]]): List of message dictionaries
            model (str): Model to use for completion
            stream (bool, optional): Whether to stream the response. Defaults to False.
            **kwargs: Additional arguments to pass to the API
            
        Returns:
            CompletionResult: The completion response containing content and optional reasoning
        """
        return self.provider.get_completion(messages, model, stream=stream, **kwargs)

def get_client(provider: str):
    """
    Get a client instance for the specified provider.
    
    Args:
        provider (str): Name of the provider
        
    Returns:
        BaseProvider: An instance of the provider's client
    """
    config = load_config_from_env(provider)
    ProviderClass = get_provider(provider)
    return ProviderClass(config)