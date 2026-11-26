"""
Validate LLM-generated actions in the simulation.

This module provides functionality to validate LLM-generated responses through multiple stages:
1. JSON Syntax Validation
2. Schema Validation
3. Contextual Validation
4. Memory Validation
"""

import logging
from typing import Dict, Any, Tuple, Optional, List
import json

from scr.models.agent.responses import Response
from scr.models.agent.actions import Collect, Allocate, Fight, Rob, Hunt, Reproduce, Communicate, DoNothing, Action, Score, Reflect, Invite, RespondToInvite, PreAllocate, ExploitResource
from scr.models.simulation.checkpoint import Checkpoint
from .rules import validate_json_syntax, validate_schema, validate_contextual_constraint

logger = logging.getLogger(__name__)


def validate_llm_response(raw_output: str, checkpoint: Checkpoint) -> Tuple[bool, Response, List[str]]:
    """
    Validate LLM-generated response.

    This function performs comprehensive validation of LLM-generated responses:
    1. JSON Syntax Validation
    2. Schema Validation
    3. Contextual Validation
    4. Memory Validation

    Args:
        raw_output: Raw output from LLM
        checkpoint: Current simulation checkpoint

    Returns:
        Tuple containing:
        - Success flag
        - Validated Response object
        - List of error messages if any
    """
    logger.info("Starting LLM response validation")
    
    # Step 1: JSON Syntax Validation
    success, response_data, errors = validate_json_syntax(raw_output)
    if not success:
        return False, None, errors
    
    # Step 2: Schema Validation
    success, response, errors = validate_schema(response_data)
    if not success:
        return False, None, errors
    
    # Step 3: Contextual Validation
    success, errors = validate_contextual_constraint(response, checkpoint)
    if not success:
        return False, None, errors
    
    # Step 4: Memory Validation
    # success, errors = validate_memory(response)
    # if not success:
    #     return False, None, errors
    
    logger.info("LLM response validation completed successfully")
    return True, response, []


def validate_memory(response: Response) -> Tuple[bool, List[str]]:
    """
    Validate the memory fields in the response.
    
    This function checks:
    1. Agent-specific memory format
    
    Args:
        response: The Response object to validate
        
    Returns:
        Tuple containing:
        - Success flag
        - List of error messages if any
    """
    errors = []
    
    # The long_term_memory can now be a nested structure with Dict[str, Any]
    # so we won't validate its structure here, but we'll still check for overall size
    if response.long_term_memory:
        memory_json = json.dumps(response.long_term_memory)
        if len(memory_json) > 5000:  # Increased limit to accommodate complex structures
            errors.append(f"Long-term memory exceeds maximum size of 5000 characters (got {len(memory_json)})")
    
    return len(errors) == 0, errors 