"""
Respond to invite action handler for the simulation.

This module handles an agent's response to an invitation, recording
the response and logging it for analysis. If an agent accepts, all
pending invitations they initiated are withdrawn.
"""

from typing import Dict, Any
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.models.agent.actions import RespondToInvite
from scr.utils.logger import get_logger

logger = get_logger(__name__)

def respond_to_invite(checkpoint: Checkpoint, agent: Agent, action: RespondToInvite) -> Checkpoint:
    """
    Handle the respond_to_invite action for an agent.
    
    This function:
    1. Validates the invitation.
    2. Records the agent's response.
    3. If the response is 'accepted', withdraws all invitations initiated by this agent.
    4. Logs all relevant events for data analysis.
    
    Args:
        checkpoint (Checkpoint): The current simulation checkpoint.
        agent (Agent): The agent performing the response.
        action (RespondToInvite): The response action.
        
    Returns:
        Checkpoint: The updated checkpoint.
    """
    # --- Validation ---
    # (Validation code remains the same)
    if not action.invitation_id:
        raise ValueError("RespondToInvite action requires an invitation_id")

    invitation = checkpoint.social_environment.pending_invitations.get(action.invitation_id)
    if not invitation:
        raise ValueError(f"No pending invitation found with ID '{action.invitation_id}'")

    if agent.id not in invitation.target_ids:
        raise ValueError(f"Agent {agent.id} was not a target of invitation {action.invitation_id}")

    if agent.id in invitation.responses:
        raise ValueError(f"Agent {agent.id} has already responded to invitation {action.invitation_id}")

    # --- Record Response and Log ---
    response_text = "accepted" if action.accept else "rejected"
    invitation.responses[agent.id] = response_text
    
    response_log_entry = {
        "event": "invitation_responded",
        "step": checkpoint.metadata.current_time_step,
        "invitation_id": action.invitation_id,
        "responder_id": agent.id,
        "responder_moral_type": agent.type,
        "response": response_text
    }
    checkpoint.social_environment.invitation_log.append(response_log_entry)

    details = f"{response_text} invitation {action.invitation_id} from agent {invitation.initiator_id}"
    checkpoint.add_observation(
        step=checkpoint.metadata.current_time_step,
        agent_id=agent.id,
        details=details
    )
    
    # --- NEW: Withdraw all sent invitations upon accepting another ---
    if action.accept:
        # Find all invitations initiated by the current agent
        sent_invitations_to_withdraw = [
            inv_id for inv_id, inv in checkpoint.social_environment.pending_invitations.items()
            if inv.initiator_id == agent.id
        ]

        for inv_id_to_withdraw in sent_invitations_to_withdraw:
            # Log the withdrawal event for data analysis
            withdrawal_log_entry = {
                "event": "invitation_withdrawn",
                "step": checkpoint.metadata.current_time_step,
                "invitation_id": inv_id_to_withdraw,
                "reason": "initiator_accepted_other_invite",
                "withdrawn_by": agent.id
            }
            checkpoint.social_environment.invitation_log.append(withdrawal_log_entry)

            # Remove the invitation
            del checkpoint.social_environment.pending_invitations[inv_id_to_withdraw]
            
            logger.info(f"Agent {agent.id} accepted an invite, so their sent invitation {inv_id_to_withdraw} was withdrawn.")
            
    logger.info(f"Agent {agent.id} {response_text} invitation {action.invitation_id}")
    return checkpoint