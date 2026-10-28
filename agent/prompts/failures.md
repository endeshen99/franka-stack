# Results of the previous skill

Success: {prev_successes}/{prev_trials}. Failure modes (count): {failure_counts}

Failure reason strings: `cup_tilted_<deg>` (not upright), `cup_off_target_<m>` (base center too far from the scale top center in xy), `cup_not_on_scale_dz<m>` (base height vs scale top; positive = hovering above, negative = below), `still_grasped` (fingers still on the cup), `gripper_not_released`, `fell_off_table`, `timeout` (60 s sim), `exception: ...` (the skill raised; unreachable targets raise).

Example failed trials (API call trace, then the state 1 s after the skill returned):

{examples}

Fix the most common failure mode first. If a trial raised, the exception text tells you what to change.
