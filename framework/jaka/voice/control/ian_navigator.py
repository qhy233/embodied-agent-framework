"""
IAN Navigator: Intelligent Approach & Navigation
Based on Algorithm 1 from the paper.

This module implements the "Think-Do-Think" navigation strategy:
1. Generate candidate viewpoints around the target.
2. Score candidates based on:
   - Semantic Visibility (S_vis): Derived from VLM suggestions (e.g., "move right").
   - Kinematic Feasibility (S_kin): Derived from IK reachability.
3. Select the best candidate for execution.
"""

import math
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from tools.logging.task_logger import log_info, log_warning

@dataclass
class CandidatePose:
    x: float
    y: float
    theta: float
    score: float = 0.0
    scores_detail: Dict[str, float] = None
    metadata: Dict[str, Any] = None

class IANNavigator:
    def __init__(self, executor):
        """
        Args:
            executor: The SkillExecutor instance (provides access to robot state, IK, etc.)
        """
        self.executor = executor
        # Weights for scoring (w1, w2 from paper)
        self.w_vis = 0.6  # Visibility weight
        self.w_kin = 0.4  # Kinematic weight

    def generate_candidates(
        self, 
        target_pos: Tuple[float, float], 
        robot_pos: Tuple[float, float],
        n_radial: int = 2,
        n_angular: int = 5,
        radius_range: Tuple[float, float] = (0.4, 0.6),
        angle_range_deg: float = 90.0
    ) -> List[CandidatePose]:
        """
        Generate candidate poses in a fan shape around the target.
        
        Args:
            target_pos: (x, y) of the target object in world frame (meters).
            robot_pos: (x, y) of the robot current position (meters).
            n_radial: Number of radial layers.
            n_angular: Number of angular slices.
            radius_range: (min, max) distance from target.
            angle_range_deg: Total angle of the fan (centered on robot-target line).
        """
        tx, ty = target_pos
        rx, ry = robot_pos
        
        # 1. Determine the base angle (robot to target)
        # We want candidates generally on the same side as the robot, not behind the table.
        # Vector from Target -> Robot (where we want to stand)
        base_angle = math.atan2(ry - ty, rx - tx)
        
        radii = np.linspace(radius_range[0], radius_range[1], n_radial)
        
        half_angle = math.radians(angle_range_deg) / 2.0
        angles = np.linspace(base_angle - half_angle, base_angle + half_angle, n_angular)
        
        candidates = []
        
        for r in radii:
            for phi in angles:
                # Calculate candidate position (Circle around target)
                cx = tx + r * math.cos(phi)
                cy = ty + r * math.sin(phi)
                
                # Calculate orientation: Robot must face the target
                # Vector from Candidate -> Target
                look_at_theta = math.atan2(ty - cy, tx - cx)
                
                cand = CandidatePose(
                    x=cx, 
                    y=cy, 
                    theta=look_at_theta,
                    metadata={
                        "radius": float(r),
                        "angle_relative": float(phi - base_angle) # 0 means straight on
                    }
                )
                candidates.append(cand)
                
        log_info(f"🌐 [IAN] Generated {len(candidates)} candidates around target ({tx:.2f}, {ty:.2f})")
        return candidates

    def score_candidates(
        self, 
        candidates: List[CandidatePose], 
        vlm_suggestion: str = None
    ) -> List[CandidatePose]:
        """
        Score each candidate based on VLM suggestion and Kinematics.
        
        Args:
            candidates: List of generated candidates.
            vlm_suggestion: Directional hint from VLM (e.g., "RIGHT", "LEFT", "CLOSER").
        """
        for cand in candidates:
            # --- 1. Visibility Score (S_vis) ---
            s_vis = self._calculate_vis_score(cand, vlm_suggestion)
            
            # --- 2. Kinematic Score (S_kin) ---
            s_kin = self._calculate_kin_score(cand)
            
            # --- 3. Total Score ---
            # Normalize if needed, here we assume scores are [0, 1]
            total_score = self.w_vis * s_vis + self.w_kin * s_kin
            
            cand.score = total_score
            cand.scores_detail = {"vis": s_vis, "kin": s_kin}
            
        # Sort by score descending
        candidates.sort(key=lambda x: x.score, reverse=True)
        return candidates

    def _calculate_vis_score(self, cand: CandidatePose, suggestion: str) -> float:
        """
        Calculate S_vis based on how well the candidate matches the VLM suggestion.
        """
        if not suggestion:
            return 0.5  # Neutral score if no suggestion
            
        suggestion = suggestion.upper()
        rel_angle = cand.metadata["angle_relative"] # Positive = Left (in standard math), check coord sys
        
        # Assuming standard math: Counter-Clockwise is positive.
        # If robot is at 0, Target at origin.
        # Robot moves to +angle -> It moves to its LEFT (relative to facing target).
        # Robot moves to -angle -> It moves to its RIGHT.
        
        score = 0.5
        
        if "RIGHT" in suggestion:
            # Prefer negative relative angles
            if rel_angle < -0.1: score = 1.0
            elif rel_angle > 0.1: score = 0.0
            
        elif "LEFT" in suggestion:
            # Prefer positive relative angles
            if rel_angle > 0.1: score = 1.0
            elif rel_angle < -0.1: score = 0.0
            
        elif "CENTER" in suggestion or "FRONT" in suggestion:
            if abs(rel_angle) < 0.2: score = 1.0
            else: score = 0.2
            
        return score

    def _calculate_kin_score(self, cand: CandidatePose) -> float:
        """
        Calculate S_kin based on distance and reachability.
        Ideally calls IK solver. Here we use a heuristic based on optimal reach.
        """
        # JAKA optimal reach is roughly 0.45m - 0.55m for manipulation
        optimal_dist = 0.5
        dist = cand.metadata["radius"]
        
        # Gaussian-like decay from optimal distance
        sigma = 0.1
        score = math.exp(-((dist - optimal_dist)**2) / (2 * sigma**2))
        
        # TODO: Add real IK check here if performance allows
        # if not self.executor.check_ik(cand): return 0.0
        
        return score

    def select_best_candidate(self, candidates: List[CandidatePose]) -> Optional[CandidatePose]:
        if not candidates:
            return None
        
        best = candidates[0]
        log_info(f"🏆 [IAN] Selected Best Candidate: Score={best.score:.2f} (Vis={best.scores_detail['vis']:.2f}, Kin={best.scores_detail['kin']:.2f})")
        log_info(f"      Pos=({best.x:.2f}, {best.y:.2f}), Theta={math.degrees(best.theta):.1f}°")
        return best
