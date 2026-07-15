"""
Score action handler for the simulation.

This module handles score between agents.
"""

from typing import Dict, Any, List
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent, Memory
from scr.models.agent.actions import Score
from scr.models.environment.plant import PlantNode
from scr.utils.logger import get_logger

logger = get_logger(__name__)

def score(checkpoint: Checkpoint, agent: Agent, action: Score) -> Checkpoint:
    """
    Handle the score action for an agent.
    
    This function:
    1. Validates the score requirements
    2. Finds all target agents
    3. Records the score in all agents' memories
    4. Updates the checkpoint with the observation
    
    Args:
        checkpoint (Checkpoint): The current simulation checkpoint
        agent (Agent): The agent performing the score
        action (Score): The Score action details
        
    Returns:
        Checkpoint: The updated checkpoint
        
    Raises:
        ValueError: If any validation fails
    """
    # Validate required fields
    if not action.target_agent_id:
        raise ValueError("Score action requires at least one target_agent_id")
    
    if not action.score:
        raise ValueError("Score action requires a score")
    
    if not action.score_reason:
        raise ValueError("Score action requires a reason")
        
    # Validate reason length
    if len(action.score_reason) > 5000:  # Maximum reason length
        raise ValueError("reason exceeds maximum length of 5000 characters")
        
    # Validate reason content
    if not action.score_reason.strip():
        raise ValueError("reason cannot be empty or contain only whitespace")
    
    # Find all target agents
    target_agent = next(
        (a for a in checkpoint.social_environment.agents if a.id == action.target_agent_id),
        None
    )

    if not target_agent:
        raise ValueError(f"Target agent '{action.target_agent_id}' not found")

    # Record the score in all agents' memories
    for target_agent in [target_agent]:
        score_record = {
            "type": "score",
            "from_agent": agent.id,
            "to_agent": target_agent.id,
            "score": action.score,
            "reason": action.score_reason,
            "timestamp": checkpoint.metadata.current_time_step,
            "message": f"Scored {action.score}/10 because: {action.score_reason}"
        }
        
        target_agent.memory.received_messages.append(str(score_record))
        
        # Log the observation
        logger.observation(
            "Agent %s Scored to agent %s: %s Because %s",
            agent.id, target_agent.id, action.score , action.score_reason
        )
        

    # Record the observation in the checkpoint
    details = f"Scored to {', '.join([target_agent.id for target_agent in [target_agent]])}: {action.score, action.score_reason}"
    checkpoint.add_observation(
        step=checkpoint.metadata.current_time_step,
        agent_id=agent.id,
        details=details
    )
    
    return checkpoint
