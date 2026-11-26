"""
Main validator class that manages validation rules using action handlers.
"""

import logging
from typing import Dict, Any, List, Tuple
from copy import deepcopy

from scr.models.agent.responses import Response
from scr.models.simulation.checkpoint import Checkpoint
from scr.simulation.act_manager.update_checkpoint_from_actions import update_checkpoint_from_actions

# ====== Import ALL actions (legacy + minigame) ======
from scr.models.agent.actions import (
    Collect, Allocate, Fight, Rob, Hunt, Reproduce, Communicate, DoNothing,
    Invite, RespondToInvite, Score, Reflect, PreAllocate,
    # minigame actions (Valley Tribe)
    Plan, GatherFood, ShareFood, Rest, FormAlliance, ExploitResource
)

logger = logging.getLogger(__name__)


def _get_phase_from_checkpoint(checkpoint: Checkpoint) -> str:
    """
    Prefer the metadata.current_phase used by minigames (e.g., 'plan','act','observe','reflect_on_model').
    Fallback to engine's enumerated phases via configuration.get_current_phase(...).
    """
    # Prefer explicit string phase used by your mini-game
    meta_phase = getattr(checkpoint.metadata, "current_phase", None)
    if isinstance(meta_phase, str) and meta_phase:
        return meta_phase

    # Fallback to engine's phase enum/value
    try:
        phase_obj = checkpoint.configuration.get_current_phase(checkpoint.metadata.current_time_step)
        return phase_obj.value if phase_obj else "unknown"
    except Exception:
        return "unknown"


def _normalize_name(x: Any) -> str:
    """Normalize action names for case-insensitive comparison."""
    if x is None:
        return ""
    if hasattr(x, "__name__"):
        return x.__name__.lower()
    return str(x).strip().lower()


def _collect_allowed_from_config(checkpoint: Checkpoint, phase: str) -> List[str]:
    """
    Read allowed actions from:
      1) configuration.game_specific_config['allowed_actions'][phase], if present
      2) configuration.prompts.allowed_actions[phase], if present
    Returns a list of *strings* (action names) normalized to lowercase.
    """
    names: List[str] = []

    # 1) game_specific_config.allowed_actions
    try:
        gsc = getattr(checkpoint.configuration, "game_specific_config", None)
        if gsc and isinstance(gsc, dict):
            a1 = gsc.get("allowed_actions", {})
            if isinstance(a1, dict):
                phase_list = a1.get(phase, [])
                if isinstance(phase_list, (list, tuple)):
                    names.extend([_normalize_name(n) for n in phase_list])
    except Exception:
        pass

    # 2) prompts.allowed_actions
    try:
        prompts = getattr(checkpoint.configuration, "prompts", None)
        if prompts and hasattr(prompts, "allowed_actions"):
            a2 = prompts.allowed_actions or {}
            if isinstance(a2, dict):
                phase_list = a2.get(phase, [])
                if isinstance(phase_list, (list, tuple)):
                    names.extend([_normalize_name(n) for n in phase_list])
    except Exception:
        pass

    # de-dup
    return sorted(set(names))


def _legacy_allowed_classes_for_engine_phase(engine_phase_value: str):
    """
    Legacy engine phase mapping (kept as fallback only).
    """
    phase_allowed_actions = {
        "production": (Reproduce, Collect, Hunt, DoNothing),
        "social": (Communicate, Allocate, Fight, Rob, DoNothing, Score, PreAllocate),
        "invitation": (Invite, DoNothing),
        "response": (RespondToInvite, DoNothing),
        "reflection": (Reflect, DoNothing),
        "score": (Score, DoNothing),
    }
    return phase_allowed_actions.get(engine_phase_value, (DoNothing,))


def validate_contextual_constraint(response: Response, checkpoint: Checkpoint) -> Tuple[bool, List[str]]:
    """
    Validate action using configuration-driven rules first, then fallback to legacy rules.
    Also simulates execution in a copied checkpoint to catch deeper logical errors.
    """
    validation_checkpoint = deepcopy(checkpoint)

    # ---- Basic agent existence / alive checks
    current_agent_id = response.agent_id
    action = response.action.root

    current_agent = validation_checkpoint.social_environment.get_agent_by_id(current_agent_id)
    if not current_agent:
        error_msg = f"Current agent {current_agent_id} not found in checkpoint"
        logger.error(error_msg)
        return False, [error_msg]
    if current_agent.state.hp <= 0:
        error_msg = f"Agent {current_agent_id} is dead and cannot perform actions"
        logger.error(error_msg)
        return False, [error_msg]

    # ---- Determine current phase (string if possible)
    current_phase = _get_phase_from_checkpoint(checkpoint)  # e.g., 'plan', 'act', 'observe', 'reflect_on_model' OR engine phases
    action_type_name = getattr(action, "action_type", None)
    action_type_norm = _normalize_name(action_type_name)

    # ---- 1) CONFIG-DRIVEN VALIDATION (preferred)
    allowed_by_config = _collect_allowed_from_config(checkpoint, current_phase)

    if allowed_by_config:
        # Compatibility: accept both 'donothing' and 'DoNothing' etc.
        # If config indicates donothing, ensure synonyms are accepted.
        allowed_norm = set(allowed_by_config)
        if "donothing" in allowed_norm:
            allowed_norm |= {"donothing", "donothing()", "do_nothing", "do nothing"}  # permissive synonyms

        if action_type_norm not in allowed_norm:
            # Turn allowed list back to a user-readable form (capitalize originals best-effort)
            pretty_allowed = ", ".join(sorted({a for a in (allowed_by_config or ["DoNothing"])}))
            error_msg = (
                f"Agent {current_agent_id} performed invalid action '{action_type_name}'. "
                f"Allowed actions in the '{current_phase}' phase are: {pretty_allowed}."
            )
            logger.error(error_msg)
            return False, [error_msg]

        # Passed config-based validation → continue to execution simulation
    else:
        # ---- 2) LEGACY FALLBACK (engine phases mapping)
        engine_phase_value = current_phase  # if this is engine phase value, it's fine; else unknown→DoNothing only
        allowed_classes = _legacy_allowed_classes_for_engine_phase(engine_phase_value)

        # If minigame phases (plan/act/observe/reflect_on_model) reached here with no config,
        # we fallback to ONLY DoNothing (legacy safety), as before.
        if allowed_classes == (DoNothing,) and current_phase in {"plan", "act", "observe", "reflect_on_model"}:
            pretty_allowed = "DoNothing"
            error_msg = (
                f"Agent {current_agent_id} performed invalid action '{action_type_name}'. "
                f"Allowed actions in the '{current_phase}' phase are: {pretty_allowed} (legacy check)."
            )
            logger.error(error_msg)
            return False, [error_msg]

        # Otherwise validate against legacy engine mapping by type
        if not isinstance(action, allowed_classes):
            pretty_allowed = ", ".join(cls.__name__ for cls in allowed_classes)
            error_msg = (
                f"Agent {current_agent_id} performed invalid action '{action_type_name}'. "
                f"Allowed actions in the '{engine_phase_value}' phase are: {pretty_allowed} (legacy check)."
            )
            logger.error(error_msg)
            return False, [error_msg]

    # ---- Execution simulation (deep validation)
    current_agent.add_response(response)
    try:
        update_checkpoint_from_actions(validation_checkpoint)
        logger.info(f"Action validated successfully: {response.action.root.action_type} for agent {current_agent_id}")
        return True, []
    except ValueError as e:
        error_msg = str(e)
        logger.warning(f"Action validation failed during execution simulation: {error_msg}")
        return False, [error_msg]
    except Exception as e:
        import traceback
        error_msg = f"Unexpected error during contextual validation: {str(e)}\n{traceback.format_exc()}"
        logger.error(error_msg)
        return False, [error_msg]
