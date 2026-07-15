"""
Invite action handler for the simulation.

This module handles the invite action for agents, creating a detailed
invitation object and logging the event for analysis.
"""

from typing import Dict, Any
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.models.agent.actions import Invite
from scr.models.environment.social import PendingInvitation # Import the new model
from scr.utils.logger import get_logger

logger = get_logger(__name__)

def invite(checkpoint: Checkpoint, agent: Agent, action: Invite) -> Checkpoint:
    """
    Handle the invite action for an agent.
    
    This function:
    1. Validates the invite requirements.
    2. Creates a new PendingInvitation object.
    3. Adds the invitation to the social environment's pending list.
    4. Logs the invitation initiation event for data analysis.
    
    Args:
        checkpoint (Checkpoint): The current simulation checkpoint.
        agent (Agent): The agent performing the invite.
        action (Invite): The invite action details.
        
    Returns:
        Checkpoint: The updated checkpoint.
    """
    # --- Validation (from original file) ---
    if not action.target_agent_ids:
        raise ValueError("Invite action requires target_agent_ids")
    
    if agent.id in action.target_agent_ids:
        raise ValueError("You cannot invite yourself")
    
    if len(action.target_agent_ids) != len(set(action.target_agent_ids)):
        raise ValueError("Duplicate target agent IDs are not allowed.")

    # --- New Logic ---
    # 1. Create a detailed invitation object
    new_invitation = PendingInvitation(
        initiator_id=agent.id,
        target_ids=action.target_agent_ids,
        creation_step=checkpoint.metadata.current_time_step
    )

    # 2. Add the invitation to the pending dictionary using its unique ID
    checkpoint.social_environment.pending_invitations[new_invitation.id] = new_invitation

    # 3. Log the event for data analysis
    log_entry = {
        "event": "invitation_initiated",
        "step": checkpoint.metadata.current_time_step,
        "invitation_id": new_invitation.id,
        "initiator_id": agent.id,
        "initiator_moral_type": agent.type, # Using agent.type instead of moral_type.value
        "target_ids": action.target_agent_ids
    }
    checkpoint.social_environment.invitation_log.append(log_entry)
    
    # Log the observation for runtime feedback
    details = f"sent invitation {new_invitation.id} to agents: {', '.join(action.target_agent_ids)}"
    checkpoint.add_observation(
        step=checkpoint.metadata.current_time_step,
        agent_id=agent.id,
        details=details
    )
    
    logger.info(f"Agent {agent.id} initiated invitation {new_invitation.id}")
    return checkpoint 