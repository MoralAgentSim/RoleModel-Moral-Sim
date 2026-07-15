"""
PreAllocate action handler for the simulation.

This module handles the allocation of HP between agents.
"""

from typing import Dict, Any, List
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.agent.agent import Agent
from scr.models.agent.actions import PreAllocate
from scr.utils.logger import get_logger

logger = get_logger(__name__)


def preallocate(checkpoint: Checkpoint, agent: Agent, action: PreAllocate) -> Checkpoint:
    """
    Handle the PreAllocate action for an agent.
    
    This function:
    1. Validates the allocation requirements
    2. Finds all target agents
    3. Verifies agent has enough HP to PreAllocate
    4. Transfers HP from one agent to the others
    
    Args:
        checkpoint (Checkpoint): The current simulation checkpoint
        agent (Agent): The agent performing the allocation
        action (PreAllocate): The PreAllocate action details
        
    Returns:
        Checkpoint: The updated checkpoint
        
    Raises:
        ValueError: If any validation fails
    """
    # Validate required fields
    if not action.preallocation_plan.keys():
        raise ValueError("PreAllocate action requires at least one target_agent_id")
    
    # Find all target agents
    target_agents = []
    for target_id in action.preallocation_plan.keys():
        target_agent = next(
            (a for a in checkpoint.social_environment.agents if a.id == target_id),
            None
        )
        
        if not target_agent:
            raise ValueError(f"Target agent '{target_id}' not found")
            
        # Check if target agent is alive
        if not target_agent.is_alive():
            raise ValueError(f"Target agent '{target_id}' is dead")
            
        target_agents.append(target_agent)
    
    # Calculate total HP needed (1 HP per target)
    total_hp_needed = sum([action.preallocation_plan[target_agent.id] for target_agent in target_agents])  
    
    # Check if agent has enough HP to PreAllocate
    if agent.state.hp <= total_hp_needed:
        raise ValueError(f"Insufficient HP to PreAllocate. Have {agent.state.hp}, need {total_hp_needed}. "
                         f"Be careful you can't PreAllocate all HP away (you should leave at minimum 1 HP in theory, but that will also make you die immediately next step. "
                         f"In general you should leave sufficient HP for yourself unless you explicitly choose otherwise. Also be careful to not explicitly PreAllocate to yourself (as long as you don't PreAllocate to other it's yours).")
    
    # Process each target agent
    planning_allocations = []
    for target_agent in target_agents:
        planning_allocations.append(target_agent)
    
    # --- Build detailed allocation log ---
    allocation_details = [
        f"{target_agent.id}: {action.preallocation_plan[target_agent.id]} HP"
        for target_agent in target_agents
    ]
    total_allocated = sum(action.preallocation_plan[target_agent.id] for target_agent in target_agents)
    allocation_summary = ", ".join(allocation_details)

    # Log the observation with full breakdown
    logger.observation(
        "Agent %s announces plan to PreAllocate: {%s} (total: %d HP, source HP: %d)",
        agent.id,
        allocation_summary,
        total_allocated,
        agent.state.hp
    )

    # Record in checkpoint
    details = f"Announced PreAllocation plan: {{{allocation_summary}}} (total: {total_allocated} HP, source HP: {agent.state.hp})"
    checkpoint.add_observation(
        step=checkpoint.metadata.current_time_step,
        agent_id=agent.id,
        details=details
    )

    return checkpoint
