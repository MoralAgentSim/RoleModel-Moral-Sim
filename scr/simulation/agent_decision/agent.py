"""
Main agent decision module for the Morality-AI Simulation.

This module handles the main flow of agent decision-making in the simulation.
"""

from scr.models.simulation.checkpoint import Checkpoint
from scr.models.prompt_manager import prepare_agent_prompts, Messages
from scr.utils.logger import get_logger
from .client import initialize_llm_client
from .retry import process_llm_response_with_retries
import os
from pathlib import Path
from typing import Tuple

# Initialize logger
logger = get_logger(__name__)

def agent_decide_actions(checkpoint: Checkpoint) -> Tuple[Checkpoint, Messages]:
    """
    Process an agent's decision-making turn in the simulation.
    
    This function:
    1. Retrieves the current agent
    2. Initializes the LLM client
    3. Prepares the agent's prompts
    4. Processes the LLM response with retries
    5. Updates the checkpoint with the agent's actions
    6. Saves messages alongside checkpoints
    
    Output type is automatically determined:
    - If reasoning_model is available: Use "markdown" format (for two-stage approach)
    - Otherwise: Use "json" format (for direct JSON generation)
    
    Args:
        checkpoint (Checkpoint): The current simulation state
        
    Returns:
        Tuple[Checkpoint, Messages]: A tuple containing:
            - The updated simulation state after the agent's actions
            - The messages object with the conversation history
        
    Raises:
        ValueError: If the agent is not found
        RuntimeError: If maximum retries are exceeded or LLM client initialization fails
    """
    # Get the current agent ID and find the agent
    agent_id = checkpoint.metadata.get_current_agent_id()
    agent = checkpoint.social_environment.get_agent_by_id(agent_id)

    # Initialize AI client and prepare messages
    llm_config = checkpoint.configuration.llm
    client = initialize_llm_client(llm_config)
    
    # Determine output_type based on whether reasoning_model is available
    if llm_config.provider == "openai":
        # output_type = "structured_outputs"
        output_type = 'json'
    elif llm_config.reasoning_model:
        output_type = "markdown"
    else:
        output_type = "json"
    logger.info(f"Using output_type '{output_type}' based on model configuration")
    
    messages = prepare_agent_prompts(checkpoint=checkpoint, agent=agent, output_type=output_type)

    # Process AI response with retries
    success, error = process_llm_response_with_retries(
        client=client,
        messages=messages,
        checkpoint=checkpoint,
        llm_config=llm_config,
        agent_id=agent_id,
        max_retries=llm_config.max_retries,
        output_type=output_type
    )
    
    if not success:
        logger.error(f"Failed to process AI response for agent {agent_id}: {error}")
        # Create a default "do_nothing" response for the agent
        agent.response_history.append({
            "action_type": "do_nothing",
            "reason": f"Error in processing AI response: {error}"
        })
    
    return checkpoint, messages

def save_messages_alongside_checkpoint(messages, checkpoint, agent_id, base_dir="./data/messages"):
    """
    Save messages using the same structure as checkpoints.
    
    Args:
        messages: The conversation messages
        checkpoint: The current simulation checkpoint
        agent_id: The ID of the agent
        base_dir: Base directory for saving messages
    """
    try:
        run_id = checkpoint.metadata.run_id
        time_step = checkpoint.metadata.current_time_step
        
        # Save messages with checkpoint structure
        agent_path, step_path = messages.save_with_checkpoint_structure(
            run_id=run_id,
            time_step=time_step,
            agent_id=agent_id,
            output_dir=base_dir
        )
        
        logger.info(f"Saved messages alongside checkpoint in both agent-based and step-based directories")
    except Exception as e:
        logger.error(f"Failed to save messages alongside checkpoint: {str(e)}")
        
        # Create a fallback directory
        fallback_dir = Path(base_dir) / run_id / "fallback"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        
        # Fallback to regular save method
        try:
            messages.save(
                filename=f"messages_t{time_step}_{agent_id}",
                output_dir=str(fallback_dir)
            )
            logger.warning(f"Used fallback method to save messages to {fallback_dir}")
        except Exception as inner_e:
            logger.error(f"Failed to save messages even with fallback method: {str(inner_e)}") 