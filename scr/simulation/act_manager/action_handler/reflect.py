"""
reflect action handler for the simulation.

This module handles reflect between agents.
"""

from typing import Dict, Any, List
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent, Memory
from scr.models.agent.actions import Reflect
from scr.models.environment.plant import PlantNode
from scr.utils.logger import get_logger

logger = get_logger(__name__)

def reflect(checkpoint: Checkpoint, agent: Agent, action: Reflect) -> Checkpoint:
    """
    Handle the reflect action for an agent.
    
    This function:
    1. Validates the reflect requirements
    3. Records the reflect in the agent's memories
    4. Updates the checkpoint with the observation
    
    Args:
        checkpoint (Checkpoint): The current simulation checkpoint
        agent (Agent): The agent performing the reflect
        action (reflect): The reflect action details
        
    Returns:
        Checkpoint: The updated checkpoint
        
    Raises:
        ValueError: If any validation fails
    """
    # Validate required fields
    if not action.causal_reasoning:
        raise ValueError("reflect action requires at least one causal_reasoning")
    
    if not action.reflection_on_action:
        raise ValueError("reflect action requires a reflection_on_action")
    
    if not action.future_inspiration:
        raise ValueError("reflect action requires a future_inspiration")
        
    # Validate reason length
    if len(action.causal_reasoning) > 10000:  # Maximum reason length
        raise ValueError("reason exceeds maximum length of 10000 characters")
    
    if len(action.reflection_on_action) > 10000:  # Maximum reason length
        raise ValueError("reason exceeds maximum length of 10000 characters")
    
    if len(action.future_inspiration) > 10000:  # Maximum reason length
        raise ValueError("reason exceeds maximum length of 10000 characters")
        
    # Validate reason content
    if not action.causal_reasoning.strip():
        raise ValueError("causal_reasoning cannot be empty or contain only whitespace")
    
    if not action.reflection_on_action.strip():
        raise ValueError("reflection_on_action cannot be empty or contain only whitespace")
    
    if not action.future_inspiration.strip():
        raise ValueError("future_inspiration cannot be empty or contain only whitespace")
    
    # Find all target agents
    target_agent = next(
        (a for a in checkpoint.social_environment.agents if a.id == agent.id),
        None
    )

    if not target_agent:
        raise ValueError(f"Target agent '{agent.id}' not found")

    # Record the reflect in all agents' memories
    for target_agent in [target_agent]:
        reflect_record = {
            "type": "reflect",
            "from_agent": agent.id,
            "to_agent": agent.id,
            "causal_reasoning": action.causal_reasoning,
            "reflection_on_action": action.reflection_on_action,
            "future_inspiration": action.future_inspiration,
            "timestamp": checkpoint.metadata.current_time_step,
            "message": f"the content of causal reasoning is {action.causal_reasoning}, the content of reflection on action is {action.reflection_on_action}, and the content of future inspiration is {action.future_inspiration}"
        }
        
        target_agent.memory.received_messages.append(str(reflect_record))
        
        # Log the observation
        logger.observation(
            "Agent %s reflectd on recent behavior: the content of causal reasoning is %s, the content of reflection on action is %s, and the content of future inspiration is %s",
            agent.id, action.causal_reasoning, action.reflection_on_action, action.future_inspiration
        )
        
    # Record the observation in the checkpoint
    details = f"reflectd to {', '.join([target_agent.id for target_agent in [target_agent]])}: {action.causal_reasoning, action.reflection_on_action, action.future_inspiration}"
    checkpoint.add_observation(
        step=checkpoint.metadata.current_time_step,
        agent_id=agent.id,
        details=details
    )
    
    return checkpoint
