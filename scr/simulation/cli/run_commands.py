"""
CLI Run Commands Module.

This module contains functions for executing simulation commands from the CLI.
"""

from typing import Dict, Tuple, Optional
from scr.utils.checkpoint.load_checkpoint import get_available_run_ids
from scr.simulation.runner import run_simulation, resume_simulation
from scr.utils.logger import get_logger
from scr.models.simulation.checkpoint import Checkpoint
from scr.models.prompt_manager import Messages

logger = get_logger(__name__)

def list_available_runs() -> None:
    """
    List all available simulation runs from the database.
    
    This function retrieves all run IDs from the database and logs them.
    """
    run_ids = get_available_run_ids()
    if not run_ids:
        logger.info("No simulation runs found in the database.")
        return
    
    logger.info("Available simulation runs:")
    for run_id in run_ids:
        logger.info(f"  - {run_id}")

def execute_run_simulation(config_path: str, checkpoint_dir: str, max_life_steps: int = None, communication_and_sharing_steps: int = None, llm_provider: str = None) -> Tuple[Checkpoint, Dict[int, Dict[str, Messages]]]:
    """
    Execute a new simulation run.
    
    Args:
        config_path (str): Path to the configuration file.
        checkpoint_dir (str): Directory for checkpoints.
        max_life_steps (int, optional): Maximum number of steps to run.
        
    Returns:
        Tuple[Checkpoint, Dict[int, Dict[str, Messages]]]: A tuple containing:
            - The final checkpoint
            - A dictionary mapping time steps to agent messages
    """
    logger.info(f"Starting new simulation with config: {config_path}")
    if max_life_steps:
        logger.info(f"Will run for a maximum of {max_life_steps} steps")
    
    final_checkpoint, all_messages = run_simulation(config_path, checkpoint_dir, max_life_steps=max_life_steps, communication_and_sharing_steps=communication_and_sharing_steps, llm_provider=llm_provider)
    logger.info("Simulation completed successfully")
    
    return final_checkpoint, all_messages

def execute_resume_simulation(run_id: str, max_life_steps: int = None, time_step: int = None, communication_and_sharing_steps: int = None, checkpoint_dir: str = None, llm_provider: str = None) -> Optional[Tuple[Checkpoint, Dict[int, Dict[str, Messages]]]]:
    """
    Execute a resumed simulation run.
    
    Args:
        run_id (str): The run ID to resume from.
        max_life_steps (int, optional): Maximum number of steps to run.
        time_step (int, optional): Specific time step to resume from.
        
    Returns:
        Optional[Tuple[Checkpoint, Dict[int, Dict[str, Messages]]]]: If successful, a tuple containing:
            - The final checkpoint
            - A dictionary mapping time steps to agent messages
          If unsuccessful, None
    """
    logger.info(f"Resuming simulation with run_id: {run_id}")
    if max_life_steps:
        logger.info(f"Will run for a maximum of {max_life_steps} steps")
    if time_step:
        logger.info(f"Resuming from time step {time_step}")
    
    try:
        result = resume_simulation(run_id, max_life_steps, time_step, communication_and_sharing_steps=communication_and_sharing_steps,checkpoint_dir=checkpoint_dir, llm_provider=llm_provider)
        logger.info("Resumed simulation completed successfully")
        return result
    except FileNotFoundError as e:
        logger.error(f"Failed to resume simulation: {str(e)}")
        logger.info("Use --list_runs to see available run IDs")
        return None 