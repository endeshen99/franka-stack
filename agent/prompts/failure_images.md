# Camera frames from failed trials

For each failed trial the harness saved both cameras' RGB and depth frames at the moment of the first `move_ee` and at the first `grasp()` (PNGs under this iteration's `images/` folder; depth images are grey = depth, black = NaN). Summary of what they contain (computed by the harness, not by your skill):

{image_descriptions}

{attached_note}
