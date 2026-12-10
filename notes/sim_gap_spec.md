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

## Built 2026-12-09 (nt-box, no GPU)

- `scripts/sim_twin_frames.py`: phase A as specified, plus three fits made from the frames themselves, logged into
  `meta.json`: the in-hand cube height below the EE point (from the cube's apparent size in the wrist view; the
  shoulder-camera refinement cannot tell it from pitch), the camera rotations (from the in-hand frames only: the
  on-table frames carry each episode's hand placement of the cube, 0.6-2 cm in the smoke run), and the cube/table
  colours (the cube as a flat colour on the geom: the scan texture is too dark to tint).  Per-episode cube placement
  offsets are reported as a known limit of the pre-grasp comparison.  One renderer for everything (a second one on
  the same EGL context corrupts the first).  ~1 s a frame for the nine columns; PNGs under `logs/sim_gap/<set>/`
  (git-ignored; ~1.5 GB for both sets, scp to the box).
- `training/openpi/eval_offline.py --frames <set> --images <spec> --dump <npz> [--noise-seed N] [--embed]`: phase B.
  `<spec>` is one column for both cameras, `shoulder+wrist` for the camera swap, `real@shift=dx,dy` for the
  pixel-shift control (applied at load, not stored).  The noise goes through `infer(noise=)` when the openpi checkout
  has it, else the policy's rng is reseeded per frame; the run's `.json` says which.  `--embed` dumps the pooled
  SigLIP tokens per camera (mean + a 4x4 grid) through the policy's own input transform.  `--stub` exercises the
  path without openpi (image-seeded random chunks).
- `scripts/sim_gap_report.py`: phase C.  FK through the MuJoCo model; per phase and column: gap, bias, gripper
  disagreement, embedding distance; the pixel-shift slope; the noise floor.  Markdown + JSON.
- `tests/test_sim_gap.py`: phase sampling, column specs, shifts, FK.

Sets built 2026-12-09 evening (`logs/sim_gap/`, 36 s + 16 s on nt-box): tune = 320 frames from 10 Dec 8 teleop
demos of `cube_v3` (episodes 12..61, 8 per phase), report = 150 frames from the 4 held-out `cube_v3_eval` demos
(10 per phase; episode 0 is the Dec 3 one).  Fits from the tune set, reused for the report set: in-hand cube 1.5 cm
below the EE point; shoulder camera pitch +1.45 deg, yaw -0.24 deg (in-hand cube offset 6.8 px -> 0.1 px); wrist
pitch -0.96, yaw -0.74 deg (offset 5 px -> 4 px: the cube's position in the hand varies per episode, spread 7 px);
cube colour (144, 71, 23), table (156, 157, 141).  Cube placement per episode at the shoulder (real - twin, px;
~10 px per cm): 7 of 10 tune demos within 1 cm, episode 28 at 12 px, 56 at -17 px, 61 at +20 px (the cube was set
2 cm off the mark in those); report demos 0 (Dec 3 camera) 12/16 px, 2 at 18 px, 1 and 3 within 6 px.  The
pre-grasp comparison therefore carries a 1-2 cm cube-position error on about a third of the frames; the carry and
pre-release frames do not.

Session 1 commands (on the box, in the openpi venv, after `scp -r logs/sim_gap ubuntu@<ip>:~/sim_gap`):

```bash
E="uv run python $FS/franka-stack-training/openpi/eval_offline.py --config pi05_franka_cube_v3 --ckpt $FS/openpi/checkpoints/pi05_franka_cube_v3/v3/3000 --embed"
cd $FS/openpi
$E --frames ~/sim_gap/tune --images real --dump ~/sim_gap/chunks/tune/real_s0.npz --noise-seed 0 --limit 10   # smoke
for set in tune report; do
  $E --frames ~/sim_gap/$set --images real --dump ~/sim_gap/chunks/$set/real_s0.npz --noise-seed 0
  $E --frames ~/sim_gap/$set --images real --dump ~/sim_gap/chunks/$set/real_s1.npz --noise-seed 1               # noise floor
  for col in sim_base sim_pipe sim_cam sim_colour sim_bg sim_bg_rev sim_light sim_wrist; do
    $E --frames ~/sim_gap/$set --images $col --dump ~/sim_gap/chunks/$set/$col.npz --noise-seed 0; done
  for sw in real+sim_base sim_base+real; do
    $E --frames ~/sim_gap/$set --images $sw --dump ~/sim_gap/chunks/$set/swap_${sw//+/_}.npz --noise-seed 0; done  # camera swap
  for dx in -4 -2 2 4; do
    $E --frames ~/sim_gap/$set --images real@shift=$dx,0 --dump ~/sim_gap/chunks/$set/shift_${dx}_0.npz --noise-seed 0; done
done
```
~7 k inferences; at 0.2 s each ~25 min on the A10 plus model loads (~1 min per run x 32 runs: batch them in one
process if that dominates).  Then `scp -r` the chunks back and run the report on nt-box.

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
