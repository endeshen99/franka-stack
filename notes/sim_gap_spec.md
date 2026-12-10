# Spec: sim-vs-real action discrepancy of the fine-tuned pi05 (planned 2026-12-09)

Question: given the same robot state, how different are the policy's actions when it sees rendered images instead of
the real ones, and which sim changes shrink the difference? Policy under test: `pi05_franka_cube_v3` step 3000
(the one with 2/12 on the arm). Everything below runs on existing data; no robot time.

## Phases, and where each runs

| phase | what | where | time | GPU |
|---|---|---|---|---|
| A | frame selection + twin renders + variants | nt-box, CPU + MuJoCo | 1 day | no |
| B | policy inference on real / sim / variant images, dump chunks | Lambda A10 | 1-2 h incl. bring-up (~$2) | yes |
| C | analysis + report | nt-box | half a day | no |
| D | payoff test: closed-loop sim ranking of three checkpoints | Lambda A10 + sim on the box | ~2 h (~$3) | yes |
| E | tune the sim, repeat B and C on the tuning set, then once on the report set | both | 1-2 days | B again |

Plan one GPU session for B (after A is done and checked by eye), one for D + the second B. Launch, key append,
scp of the API key and the 10-min venv rebuild are the same as today; kill switch at the end of each.

## Final sequencing (settled 2026-12-09, evening)

Build everything first, on nt-box, with no GPU: the frame-pair script and its variants (checked by eye against the
real frames), the manifest mode of `eval_offline.py` (exercised with a stub policy that returns zeros, since nt-box
has no openpi install), the report script (exercised on stub chunks). Then two GPU sessions on an A10:

1. **Session 1, ~2 h (~$3): measure.** Bring-up, smoke the manifest mode on 10 frames, then the full phase B:
   noise floor, baseline sim vs real, camera swap, pixel-shift control, the six variants, and per frame the policy's
   image embeddings (SigLIP tokens, pooled) next to the chunks. Kill switch. Analysis (phase C) on nt-box afterwards.
2. **Session 2, ~3 h (~$4): refine and test.** The refinement loop runs on the box, because every candidate
   parameter set needs new renders: sim venv + repo copy on the box (10 min), then a black-box search (CMA-ES or
   Nelder-Mead) over ~15 parameters (camera pose 6, cube/table/gripper colour 9, light position + intensity) with the
   embedding distance on the tuning set as the loss, a few hundred evaluations at ~0.2 s inference + render each.
   Then phase B once on the report set with the tuned parameters, and the payoff test D. Kill switch.

If session 1 shows the gap is within the noise floor for some phases and dominated by one variant (say `cam`), the
search in session 2 shrinks to that parameter group. If the gap is dominated by `bg` (the policy reads the
surroundings), tuning the twin's appearance is the wrong fix and the answer is the real-background paste for sim data,
noted as such.

Metric ladder (what each level is for): pixel/SSIM only as a sanity check; the overlay's phase-correlation shift for
geometry; the policy's embedding distance as the optimisation target (deterministic, cheap, in the policy's own
perceptual space); the action gap as the check that the target moved the right thing (stochastic: fixed noise + a
noise floor); closed-loop ranking (D) as the result. The pixel-shift control is the sensitivity view: cm of predicted
grasp shift per px, which says which parameters are worth aligning before any search.

## A. Frame pairs (nt-box)

New script `scripts/sim_twin_frames.py`:

1. **Frames.** Two sets. *Tuning set*: 300 frames from 10 training demos of `cube_v3` (Dec 8 marker demos, which
   match the camera the policy saw most). *Report set*: 150 frames from the 4 held-out demos of `cube_v3_eval`.
   Sample per phase from the gripper events and the trajectory: approach (home to above the cube), pre-grasp (last
   1 s before the close), carry (closed, moving), pre-release (last 1 s before the open). Skip frames after the release
   (the cube's pose is unknown there) and the first 0.5 s (arm at rest).
2. **Twin state per frame.** `SimRobot.reset(q, gripper_width)` with the recorded joints and width; cube at the tape
   mark (`CUBE_MARK`, `tasks.py`) before the close, attached to the fingers after it (place it at the fingertip
   midpoint from FK of the recorded `q`; `body_pos` on the cube body). Note the placement error of the hand-set cube
   (mm) as a known limit.
3. **Render** both cameras at the served size (640x360) from the calibrated poses (`real2sim/calibration.json`,
   `SimRobot.render(camera=...)`), through the same path the sim backend uses for the policy, so the twin image is
   what the sim eval feeds. Save PNGs + a manifest (`frames.jsonl`: episode, index, phase, q, width, cube pose,
   real image paths from the dataset decode, sim image paths per variant).
4. **Variants**, each a separate manifest column, one change at a time, cheapest first:
   - `pipe`: match the image pipeline (JPEG at the client's quality, exposure/white-balance from the real frame's
     mean colour per channel).
   - `cam`: camera pose refined by the overlay residual of that day (`cam_stream.py --overlay` numbers; today's
     shift was 2.5/4 px between Dec 3 and Dec 8).
   - `colour`: cube, table and gripper colours sampled from the real frames.
   - `bg`: real background behind the rendered arm + cube (MuJoCo segmentation render gives the mask); also the
     reverse (real arm + cube pasted on the sim background) to find which region the policy reads.
   - `light`: scene light position/intensity + shadows on.
   - `wrist`: gripper geometry/colour in the wrist view (the camera that matters at the grasp).
5. **Pixel-shift control on the real side**: the real shoulder frame shifted by (dx, dy) in {0, ±2, ±4} px, wrist
   unchanged. Answers whether the 2-3 cm leftward grasp bias follows camera drift.

## B. Inference (GPU)

Extend `training/openpi/eval_offline.py`:
- `--frames frames.jsonl --images <column>` runs the policy on the manifest instead of dataset episodes, with the
  recorded state and the task prompt; `--dump chunks_<column>.npz` writes the full 15-row action chunk per frame.
- `--embed`: also dump the pooled vision-encoder embedding per frame (the optimisation target for E).
- `--noise-seed N`: fix the diffusion noise so sim and real see the same sample (openpi `Policy.infer(obs, noise=)`;
  check the signature in the checkout on the box). Run the noise floor first: real images, seeds 0 and 1.
- Camera swap: `--images real_shoulder,sim_wrist` and the reverse.
Cost: ~5 k inferences at 0.18 s = 15 min on the A10 for the baseline, controls and six variants.

## C. Metrics (nt-box, `scripts/sim_gap_report.py`)

Convert the first 8 rows of each chunk to joint targets (the action space is DROID-normalised joint velocity,
0.2 rad per unit per step; `eval_offline.py` already does this) and to end-effector displacement by FK through the
MuJoCo model. Report per phase and per variant, on the tuning set and separately on the report set:
- mean |ΔEE| between sim and real chunks (cm), against the noise floor;
- signed bias of the sim chunk relative to the real one (x, y, z, cm): does sim pull a consistent direction;
- gripper open/close disagreement rate (snapped column);
- for the pixel-shift control: predicted grasp-point shift (cm) per px of image shift.
One table + one figure (bias arrows per phase). Anything within the noise floor is reported as "no gap".

## D. Payoff test (GPU + sim on the box)

Three checkpoints with a known real ordering: run 1 (`pi05_franka_cube_own` / 1999, 13 demos, never closed), run 3
(`own_g` / 1999, closed never, 0/5), v3/3000 (2/12). 10 sim trials each with the tuned sim, same settings as
`sim_eval_2026-12-09`. The sim is usable for evaluation when it stops scoring all three at zero and ranks them in that
order; usable for sim-based corrections only if v3 fails there the way it fails on the arm (close 2-3 cm left, open
high). Until then the sim stays a data/plumbing tool (`baselines_plan.md`, 2026-12-09).

## Cautions
- Per-frame agreement can hide closed-loop divergence: D is the test that counts.
- Tune on the tuning set, report on the report set; never tune on the held-out demos.
- Weight pre-grasp and carry frames most; the cube pose is least certain elsewhere.
- A sim tuned to one policy may not suit the next; re-run B for each new checkpoint before trusting D.

## Deliverables
`scripts/sim_twin_frames.py`, `eval_offline.py` extension, `scripts/sim_gap_report.py`, `notes/sim_gap_results.md`
with the tables, the tuned sim parameters checked into `sim/scenes/` (not hand-edited values in code).
