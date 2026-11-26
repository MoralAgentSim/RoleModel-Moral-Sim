"""
Response processing module for the Morality-AI Simulation.

This module handles the processing and validation of AI responses.
"""

from typing import Tuple, Optional, Dict, Any
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.prompt_manager import Messages
from scr.api.llm_api.completions import get_completions
from scr.simulation.act_manager.update_checkpoint_from_actions import update_checkpoint_from_actions
from scr.simulation.act_manager.validator.validator import validate_llm_response
from scr.utils.logger import get_logger
from scr.models.agent.responses import Response

# Initialize logger
logger = get_logger(__name__)

def update_agent_memory_from_response(checkpoint: Checkpoint, response: Response) -> None:
    """
    Update the agent's memory based on the response.
    
    This function:
    1. Updates the agent's memory with the memory string from the response
    2. Updates the agent's memory with the memory from the response
    
    Args:
        checkpoint (Checkpoint): The current simulation checkpoint
        response (Response): The validated response from the agent
    """
    current_agent_id = checkpoint.metadata.get_current_agent_id()
    current_agent = checkpoint.social_environment.get_agent_by_id(current_agent_id)
    
    if not current_agent:
        logger.error(f"Agent {current_agent_id} not found in checkpoint")
        return
    
    try:
        if response.short_term_plan:
            current_agent.memory.short_term_plan = response.short_term_plan
            logger.info(f"Updated short_term_plan for agent {current_agent_id}")
    except:
        logger.warning("Short_term_plan field is not present in the response")
    
    # Update the agent's memory with the memory from the response
    try:
        if response.long_term_memory:
            # Update the memory
            current_agent.memory.long_term_memory.update(response.long_term_memory)
            logger.info(f"Updated long_term_memory for agent {current_agent_id}")
    except:
        logger.warning("Long_term_memory field is not present in the response")

def process_llm_response(
    client: object,
    messages: Messages,
    checkpoint: Checkpoint,
    llm_config: object,
    agent_id: str,
    use_chat_model: bool = False,
    output_type: str = "json"
) -> Tuple[bool, Optional[str]]:
    """
    Process a response from an LLM model.
    
    Args:
        client (object): The LLM client to use
        messages (Messages): The messages to send to the model
        checkpoint (Checkpoint): The current simulation checkpoint
        llm_config (object): The LLM configuration
        agent_id (str): The ID of the agent
        use_chat_model (bool, optional): Whether to use the chat model directly. Defaults to False.
        output_type (str, optional): Output format, either "json" or "text". Defaults to "json".
        
    Returns:
        Tuple[bool, Optional[str]]: A tuple containing:
            - A boolean indicating whether the processing was successful
            - The validated agent response, or None if processing failed
    """
    # Get chat and reasoning models
    try:
        use_two_stage = checkpoint.configuration.llm.two_stage_model
        model = checkpoint.configuration.llm.chat_model
        
        # Two-stage approach with reasoning model first, then chat model
        if use_two_stage:
            # Generate reasoning with reasoning model
            # Only reasoning model is called directly here
            response = get_completions(
                client=client,
                messages=messages,
                model=model,
                response_format={'type': 'json_object'},
                stream=False
            )

            content = response.content
            print(f"Response Content: {content}")
            # Add the reasoning to the messages
            messages.append("assistant", content)
            
            # Validate and process the response
            success, validated_response, errors = validate_llm_response(content, checkpoint)
            
            # Log any errors
            if not success:
                error_details = "\n".join(errors) if isinstance(errors, list) else str(errors)
                logger.error(f"Error processing agent {agent_id} response: [{error_details}]")
                
                # Properly append an error message to the messages object
                error_message = f"Your response is invalid. Please try again. Error: {error_details}"
                messages.append("user", error_message)

            return success, validated_response
            
        # Single model approach (chat model only)
        else:            
            # JSON output format
            if output_type == "json" or output_type == "structured_outputs":
                # Get completion with json_object response format
                actions_response = get_completions(
                    client=client,
                    messages=messages,
                    model=model,
                    response_format={'type': 'json_object'},
                    stream=False
                )
                
                # Extract content from the response
                if hasattr(actions_response, 'content'):
                    actions_content = actions_response.content
                else:
                    actions_content = str(actions_response)
                
                # Store the AI response
                messages.append("assistant", actions_content)
                
                success, validated_response, errors = validate_llm_response(actions_content, checkpoint)
                
                # Log any errors
                if not success:
                    error_details = "\n".join(errors) if isinstance(errors, list) else str(errors)
                    logger.error(f"Error processing agent {agent_id} response: [{error_details}]")
                    
                    # Properly append an error message to the messages object
                    error_message = f"Your response is invalid. Please try again. Error: {error_details}"
                    messages.append("user", error_message)

                return success, validated_response
                
            # Text output format
            else:
                # Get completion as text
                response = get_completions(
                    client=client,
                    messages=messages,
                    model=model,
                    stream=False
                )
                
                # Extract content from the response
                if hasattr(response, 'content'):
                    text_content = response.content
                else:
                    text_content = str(response)
                
                # Store the AI response
                messages.append("assistant", text_content)
                
                return True, text_content
                
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        logger.error(f"Error processing agent {agent_id} response: [{str(e)}]\nTraceback: {error_trace}")
        
        return False, None 