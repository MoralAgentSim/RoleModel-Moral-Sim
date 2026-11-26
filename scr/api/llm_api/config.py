from pydantic import BaseModel
import os
from typing import Dict, List

class ProviderConfig(BaseModel):
    """
    Configuration for an LLM provider.
    
    Attributes:
        provider (str): Name of the provider (e.g., "deepseek", "openai")
        api_key (str): API key for authentication
        base_url (str): Base URL for the provider's API
    """
    provider: str
    api_key: str
    base_url: str

# Provider settings configuration
PROVIDER_SETTINGS = {
    "openai": {
        # "base_url": "https://api.openai.com/v1",
          "base_url": "https://xiaoai.plus/v1",
        # "base_url": "https://api.huaapi.asia/v1" ,
        # "base_url":"https://openrouter.ai/api/v1",
        "models": [
            #"gpt-4o-mini",
            "deepseek/deepseek-chat-v3.1:free"
            "gpt-4o",
            "gpt-4o-2024-08-06",
            "gpt-4o-2024-05-13"
        ]
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "models": [
            "deepseek-chat",
            "deepseek-coder"
        ]
    },
    "tongyuan": {
        #"base_url": "https://api.tonggpt.mybigai.ac.cn/proxy/eastus2", #region needs to be corresponding to the model
        "base_url": "https://litellm.mybigai.ac.cn/",
        "models": [
            "gpt-4o-mini-2024-07-18",#eastus
            "gpt-4o-2024-11-20",#eastus2
            "gpt-4.1-2025-04-14",#eastus2
            "gpt-4.1-mini-2025-04-14",#eastus2
            "o4-mini-2025-04-16",#eastus2
            "o3-mini-2025-01-31",#eastus
            "o1-mini-2024-09-12",#westus
        ]
    },
    "alibaba": {
        "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "models": [
            "qwen-plus"
        ]
    }
}

# Environment variable mappings for each provider
PROVIDER_ENV_KEYS = {
    "openai": "OPENAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "alibaba": "ALIBABA_CLOUD_API_KEY",
    "tongyuan": "TONGYUAN_OPENAI_API_KEY"
}

def load_config_from_env(provider: str) -> ProviderConfig:
    """
    Load provider configuration from environment variables.
    
    Args:
        provider (str): The name of the provider (e.g., "deepseek", "openai")
        
    Returns:
        ProviderConfig: Configuration object for the specified provider
        
    Raises:
        ValueError: If the provider is not supported
        EnvironmentError: If required environment variables are not set
        KeyError: If provider settings are not properly configured
    """
    # Validate provider
    if provider not in PROVIDER_ENV_KEYS:
        raise ValueError(f"Unsupported provider: {provider}")
    
    # Get API key from environment
    env_key = PROVIDER_ENV_KEYS[provider]
    api_key = os.getenv(env_key)
    if not api_key:
        raise EnvironmentError(f"{env_key} not found in environment variables")
    
    # Get provider settings
    try:
        provider_settings = PROVIDER_SETTINGS[provider]
        base_url = provider_settings["base_url"]
    except KeyError as e:
        raise KeyError(f"Provider settings not found for: {provider}") from e
    
    # Create and return configuration
    return ProviderConfig(
        provider=provider,
        api_key=api_key,
        base_url=base_url
    )

def get_base_url(provider: str) -> str:
    """
    Get the base URL for a provider.
    
    Args:
        provider (str): The name of the provider
        
    Returns:
        str: The base URL for the provider's API
        
    Raises:
        KeyError: If the provider is not found in settings
    """
    try:
        return PROVIDER_SETTINGS[provider]["base_url"]
    except KeyError as e:
        raise KeyError(f"Provider not found: {provider}") from e

def get_available_models(provider: str) -> List[str]:
    """
    Get the list of available models for a provider.
    
    Args:
        provider (str): The name of the provider
        
    Returns:
        List[str]: List of available model names
        
    Raises:
        KeyError: If the provider is not found in settings
    """
    try:
        return PROVIDER_SETTINGS[provider]["models"]
    except KeyError as e:
        raise KeyError(f"Provider not found: {provider}") from e