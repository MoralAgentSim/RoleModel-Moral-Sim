# scr/simulation/act_manager/action_handler/formAlliance.py

"""
FormAlliance action handler for the simulation.

This handler acts as a wrapper, translating the simplified FormAlliance action
into the core Invite action and using its robust handler.
"""

from .invite import invite # Import the core handler
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.models.agent.actions import FormAlliance, Invite # Corrected import path
from scr.utils.logger import get_logger

logger = get_logger(__name__)

def form_alliance(checkpoint: Checkpoint, agent: Agent, action: FormAlliance) -> Checkpoint:
    """
    Handles the FormAlliance action by converting it to an Invite action
    and calling the invite handler.

    Args:
        checkpoint (Checkpoint): The current simulation checkpoint.
        agent (Agent): The agent performing the action.
        action (FormAlliance): The FormAlliance action details.

    Returns:
        Checkpoint: The updated checkpoint from the invite handler.
    """
    logger.observation(
        f"Agent {agent.id} is processing a FormAlliance action for {action.target_agent_id}."
    )

    # 1. Validate the simplified action
    if not action.target_agent_id:
        raise ValueError("FormAlliance requires a target_agent_id.")

    # 2. Create the equivalent core 'Invite' action
    # The core 'Invite' action takes a list of IDs.
    invite_action = Invite(
        action_type="invite",
        reason=action.reason,
        target_agent_ids=[action.target_agent_id]
    )

    # 3. Call the existing, robust invite handler with the new action
    return invite(checkpoint, agent, invite_action)
