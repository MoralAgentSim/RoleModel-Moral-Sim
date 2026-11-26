"""
Prompt Manager Module for the Morality-AI Simulation.

This module provides functions for loading and constructing prompts
for agent decision-making.
"""

import json
from typing import Dict, List, Any

from scr.models.agent import Agent
from scr.models.simulation.checkpoint import Checkpoint
from scr.utils.logger import get_logger

from .constructor import construct_system_prompt
from .agent_view import create_agent_view
from .messages import Messages

# Initialize logger
logger = get_logger(__name__)

def prepare_agent_prompts(checkpoint: Checkpoint, agent: Agent, output_type: str = "json") -> Messages:
    """
    Prepare all prompts needed for an agent's decision-making.
    
    This function:
    1. Creates an agent-specific view of the simulation
    2. Constructs the full system prompt by combining:
       - Agent-specific prompt (moral/immoral)
       - Simulation rules
       - Strategies
       - Response schema (for JSON) or markdown format (for markdown)
    3. Concatenates the system prompt with the user prompt
    4. Creates the message format for the API request
    5. Stores messages in agent logs
    
    Args:
        checkpoint (Checkpoint): The current simulation checkpoint
        agent (Agent): The agent making the decision
        output_type (str, optional): Output format type, either "json" or "markdown". Defaults to "json".
        
    Returns:
        Messages: The Messages object containing the conversation history
        
    Raises:
        ValueError: If the checkpoint's config or prompts are not properly loaded
    """
    try:            
        # Validate config and prompts
        if not checkpoint.configuration:
            raise ValueError("Checkpoint configuration not loaded")
            
        if not checkpoint.configuration.prompts:
            raise ValueError("Prompts not loaded in checkpoint configuration")
            
        if not checkpoint.configuration.prompts.morality:
            raise ValueError("Morality prompts not loaded")
            
        if not checkpoint.configuration.prompts.rules:
            raise ValueError("Simulation rules not loaded")
            
        if not checkpoint.configuration.prompts.strategies:
            raise ValueError("Strategies not loaded")
        
        # 1. Get the current phase from the config
        current_step = checkpoint.metadata.current_time_step
        current_phase = checkpoint.configuration.get_current_phase(current_step)
        logger.debug(f"STEP: {current_step} - PHASE: {current_phase.value}")

        # 2. Get the phase-specific prompt and allowed actions from config
        # The .value gets the string from the enum (e.g., "production")
        critical_prompt = checkpoint.configuration.prompts.phase_prompts.get(
            current_phase.value, 
            "<CRITICAL>No specific instructions for this phase.</CRITICAL>"
        )
        
        allowed_actions = checkpoint.configuration.prompts.allowed_actions.get(
            current_phase.value, []
        )
        
        # You can enhance the prompt with the list of allowed actions
        actions_str = ", ".join(allowed_actions)
        full_critical_prompt = f"{critical_prompt}\nAllowed actions: {actions_str}."

        # 3. Construct the messages
        user_view = create_agent_view(checkpoint, agent.id)
        combined_prompt = f"{user_view}\n\n{full_critical_prompt}"

        messages = Messages()
        system_prompt = construct_system_prompt(agent, checkpoint.configuration.prompts, output_type)
        messages.append("system", system_prompt)
        messages.append("user", combined_prompt)
        
        #with open("all_prompts.log", "a", encoding="utf-8") as f: f.write(f"--- STEP START ---\n{messages}\n--- STEP END ---\n\n")
      
        return messages
    
    except Exception as e:
        logger.error(f"Error preparing agent prompts: {str(e)}")
        raise

__all__ = [
    'prepare_agent_prompts',
    'create_agent_view',
    'Messages'
] 