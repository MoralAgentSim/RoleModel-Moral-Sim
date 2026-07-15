from scr.api.llm_api.providers.openai_provider import OpenAIProvider
from scr.api.llm_api.providers.deepseek_provider import DeepSeekProvider
from scr.api.llm_api.providers.alibaba_provider import AlibabaProvider
from scr.api.llm_api.providers.tongyuan_provider import TongyuanProvider

def get_provider(name: str):
    if name.lower() == "openai":
        return OpenAIProvider
    elif name.lower() == "deepseek":
        return DeepSeekProvider
    elif name.lower() == "tongyuan":
        return TongyuanProvider
    elif name.lower() == "siliconflow":
        return OpenAIProvider
    elif name.lower() == "alibaba":
        return AlibabaProvider
    raise ValueError(f"Unknown provider: {name}")