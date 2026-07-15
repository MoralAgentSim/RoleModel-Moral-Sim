"""
Simulation Phases Module for the Morality-AI Simulation.

This module defines the phase-based state machine that replaces the binary
isSocialInteractionStep logic with a more flexible, multi-phase system.
"""

from enum import Enum
from typing import List, Dict, Any
from pydantic import BaseModel


class SimulationPhase(Enum):
    """Enumeration of all possible simulation phases."""
    PRODUCTION = "production"
    SOCIAL = "social"
    INVITATION = "invitation"
    RESPONSE = "response"
    REFLECTION = "reflection"
    SCORE = "score"


class PhaseConfig(BaseModel):
    """Configuration for a specific phase."""
    phase: SimulationPhase
    allowed_actions: List[str]
    critical_prompt: str
    description: str = ""


class PhaseCycle(BaseModel):
    """Configuration for the complete phase cycle."""
    phases: List[SimulationPhase] = [
        SimulationPhase.PRODUCTION,
        SimulationPhase.INVITATION,
        SimulationPhase.RESPONSE,
        SimulationPhase.SOCIAL,
        SimulationPhase.REFLECTION,
        SimulationPhase.SCORE,
        SimulationPhase.SOCIAL  # Example: 1 Prod, 1 Invite, 1 Respond, 2 Social
    ]
    
    @classmethod
    def from_strings(cls, phase_strings: List[str]) -> "PhaseCycle":
        """Create a PhaseCycle from a list of string phase names."""
        phases = []
        for phase_str in phase_strings:
            if phase_str == "production":
                phases.append(SimulationPhase.PRODUCTION)
            elif phase_str == "social":
                phases.append(SimulationPhase.SOCIAL)
            elif phase_str == "invitation":
                phases.append(SimulationPhase.INVITATION)
            elif phase_str == "response":
                phases.append(SimulationPhase.RESPONSE)
            elif phase_str == "reflection":
                phases.append(SimulationPhase.REFLECTION)
            elif phase_str == "score":
                phases.append(SimulationPhase.SCORE)
            else:
                raise ValueError(f"Unknown phase: {phase_str}")
        return cls(phases=phases)
    
    def get_current_phase(self, step: int) -> SimulationPhase:
        """Determines the current simulation phase based on the time step."""
        cycle_length = len(self.phases)
        if cycle_length == 0:
            raise ValueError("Phase cycle is not defined in the configuration.")
        
        current_phase = self.phases[(step + 1) % cycle_length]
        return current_phase
    
    def get_remaining_phases_in_cycle(self, step: int) -> List[SimulationPhase]:
        """Get the remaining phases in the current cycle."""
        cycle_length = len(self.phases)
        if cycle_length == 0:
            return []
        
        current_position = step % cycle_length
        return self.phases[current_position + 1:] + self.phases[:current_position]
    
    def get_phase_count_in_cycle(self, phase: SimulationPhase) -> int:
        """Get how many times a specific phase appears in the cycle."""
        return self.phases.count(phase) 