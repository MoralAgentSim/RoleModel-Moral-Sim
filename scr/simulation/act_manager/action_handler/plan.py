# scr/simulation/act_manager/action_handler/plan.py

"""
Plan action handler for the simulation.

This module handles the 'plan' action, which is a mental action
that does not alter the physical or social state of the simulation.
It's used to log an agent's intentions for a turn.
"""

from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.models.agent.actions import Plan # Corrected import path
from scr.utils.logger import get_logger

logger = get_logger(__name__)

def plan(checkpoint: Checkpoint, agent: Agent, action: Plan) -> Checkpoint:
    """
    Handles the plan action. This action only logs the agent's intent.

    Args:
        checkpoint (Checkpoint): The current simulation checkpoint.
        agent (Agent): The agent performing the action.
        action (Plan): The Plan action details.

    Returns:
        Checkpoint: The checkpoint, unchanged.
    """
    logger.observation(
        f"Agent {agent.id} chose to plan. Reason: {action.reason}"
    )

    checkpoint.add_observation(
        step=checkpoint.metadata.current_time_step,
        agent_id=agent.id,
        details=f"Agent planned to act. Reason: {action.reason}"
    )

    # The checkpoint state is not modified by a plan action.
    return checkpoint

