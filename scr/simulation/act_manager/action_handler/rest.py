# scr/simulation/act_manager/action_handler/rest.py

"""
Rest action handler for the simulation.

This handler allows an agent to rest, recovering a small amount of HP.
"""
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.models.agent.actions import Rest # Corrected import path
from scr.utils.logger import get_logger

logger = get_logger(__name__)

HP_RECOVERY_ON_REST = 1

def rest(checkpoint: Checkpoint, agent: Agent, action: Rest) -> Checkpoint:
    """
    Handles the rest action. The agent recovers a small amount of HP.

    Args:
        checkpoint (Checkpoint): The current simulation checkpoint.
        agent (Agent): The agent performing the action.
        action (Rest): The Rest action details.

    Returns:
        Checkpoint: The updated checkpoint.
    """
    # Recover HP, but not beyond the maximum
    original_hp = agent.state.hp
    agent.state.hp = min(agent.state.max_hp, agent.state.hp + HP_RECOVERY_ON_REST)
    hp_gained = agent.state.hp - original_hp

    details = f"Rested and recovered {hp_gained} HP. Reason: {action.reason}"
    logger.observation(f"Agent {agent.id} " + details)

    checkpoint.add_observation(
        step=checkpoint.metadata.current_time_step,
        agent_id=agent.id,
        details=details
    )

    return checkpoint
