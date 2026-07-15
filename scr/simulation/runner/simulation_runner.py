"""
Simulation Runner Module.

This module contains functions for running simulations from start to finish.
"""

from typing import Optional, Dict, List, Tuple
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.core.config import Config
from scr.simulation.runner.custom_initialize_checkpoint import custom_initialize_checkpoint
from scr.simulation.runner.simulation_step import step
from scr.simulation.runner.stopping_criteria import check_stopping_criteria
from scr.utils.logger import get_logger
from scr.models.prompt_manager import Messages
from scr.utils.generate_rules_from_template import generate_rules_for_config_dir

logger = get_logger(__name__)

def run_simulation(
    config_dir: str, 
    checkpoint_dir: str, 
    run_id: Optional[str] = None,
    max_life_steps: Optional[int] = None,
    communication_and_sharing_steps: Optional[int] = None,
    llm_provider: Optional[str] = None
) -> Tuple[Checkpoint, Dict[int, Dict[str, Messages]]]:
    """
    Run a simulation from start to finish.
    
    Args:
        config_dir (str): Name of the config directory to use (e.g., 'config_00')
        checkpoint_dir (str): Directory to save checkpoints
        run_id (Optional[str]): ID for this simulation run
        max_life_steps (Optional[int]): Maximum number of steps to run
        
    Returns:
        Tuple[Checkpoint, Dict[int, Dict[str, Messages]]]: A tuple containing:
            - The final state of the simulation after all steps
            - A dictionary mapping time steps to agent messages for each step
    """
    
    # Generate rules from settings.json
    logger.info(f"Generating rules for config directory: {config_dir}")
    success = generate_rules_for_config_dir(config_dir)
    if success:
        logger.info(f"Rules successfully generated for {config_dir}")
    else:
        logger.error(f"Failed to generate rules for {config_dir}")
    
    # Generate the initial checkpoint
    checkpoint = Checkpoint.initialize_from_config(config_dir)
    # checkpoint = custom_initialize_checkpoint(checkpoint)
    if llm_provider is not None:
        checkpoint.configuration.llm.provider = llm_provider
    # Extract the number of steps from configuration or use the provided max_life_steps
    if max_life_steps is not None:
        checkpoint.configuration.world.max_life_steps = max_life_steps
        logger.info(f"Override max_life_steps from args:  {checkpoint.configuration.world.max_life_steps}")
    if communication_and_sharing_steps is not None:
        checkpoint.configuration.world.communication_and_sharing_steps = communication_and_sharing_steps
        logger.info(f"Override communication_and_sharing_steps from args:  {checkpoint.configuration.world.communication_and_sharing_steps}")

    num_steps = checkpoint.configuration.world.max_life_steps * (checkpoint.configuration.world.communication_and_sharing_steps + 1)

    
    # Dictionary to store agent messages for each time step
    all_messages = {}
    
    logger.info(f"Starting simulation with run_id: {checkpoint.metadata.run_id}")
    logger.info(f"Configured to run for {num_steps} steps")
    
    # Run the simulation for the specified number of steps or until stopping criteria
    steps_run = 0
    while steps_run < num_steps:
        # Check stopping criteria
        if check_stopping_criteria(checkpoint):
            logger.info("Stopping criteria met. Ending simulation.")
            break
        
        # Get the current time step before running the step
        current_step = checkpoint.metadata.current_time_step
        
        # Run a single step and get agent messages
        step_messages = step(checkpoint, checkpoint_dir)
        
        # Store messages with the correct time step
        all_messages[current_step] = step_messages
        
        steps_run += 1
        logger.info(f"Completed step {current_step}, "
                   f"{steps_run}/{num_steps} steps run")
    
    logger.info(f"Simulation completed after {steps_run} steps")
    return checkpoint, all_messages 