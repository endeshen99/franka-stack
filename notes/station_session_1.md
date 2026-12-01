# Station session one (item 4, then item 5 if time allows)

Goal: the numbers the code is waiting for (table, marks, camera poses), then the first real trials on the cube.
Everything below runs on nt-box at the station, by Ende, E-stop in hand; nothing here is run remotely.
Budget: ~2.5 h at the station (4: 1.5 h; 5: 1 h), plus my follow-up afterwards.

Before touching anything, each time a process opens the robot or a camera:
```bash
pgrep -af 'arc run|franka|zed|robot_server|cam_stream'; ss -tnp | grep 172.16.0.2     # must be empty / only yours
export FRANKA_AT_STATION=1                                                              # this terminal only
```

## A. Measurements (30 min) -> `real2sim/station_points.json`

Desk: brakes released, FCI active, nothing else running. Close the fingers (the script offers to), then put the
arm in hand guiding (hold the pilot's guiding buttons, move the arm, release to hold) and run:
```bash
FRANKA_AT_STATION=1 .venv/bin/python scripts/touch_points.py --robot-run --close-fingers
```
It prints how to measure, then asks for one point at a time with a description of each; put the closed fingertips
on it, let go of the buttons, press Enter (`s` skips, `q` finishes and writes). The point recorded is the robot's
end-effector frame between the fingertips, so every height used later is relative to these readings. Order:
1. `table` x3: bare table top, three spots spread across the work area -> table z and tilt.
2. `edge_front` (far edge, +x), `edge_back` (near edge or closest reachable), `edge_left` (+y, your left when
   standing behind the base facing the work area), `edge_right` (-y): fingertips on the top surface at the edge.
3. `cube_mark`, `target_mark`: centres of the tape marks for the cube task. Suggested: both ~0.55 m out, the cube
   at y +0.10, the square at y -0.10; anywhere 0.45-0.65 m out and within +-0.3 m of the centre line is fine. Tape
   the target mark black (it is a tape mark, not a square: "placed" = the cube covers it).
4. Optional now, otherwise next session: `mug`, `dripper_home`, `kettle_switch`, `scoop`, `filter_stack`, `tray`.

Paste the printed JSON to me (also saved as `real2sim/station_points.json`, commit it). DONE 2026-11-30: the
server fits a plane to it (`--table-plane`, default that file) and uses it for the floor (touch + 12 mm) and for
placing sim objects; the sim table is tilted to it. `robot.py`'s `TABLE_X/Y/Z` and the 26 legacy layout tests
are still pending (not needed for the benchmark).

## B. Camera placement (20 min)

Shoulder (ZED 2i): aim for the sim's nominal placement, on the far side of the work area looking back at the
arm: about 1.1 m from the base along +x, 0.6 m above the table, pitched ~45 deg down, roughly on the centre line.
It must see the whole table rectangle plus the arm at home; the policy sees it at 640x360.
Wrist (D405): as mounted. Check both views:
```bash
.venv/bin/python scripts/cam_stream.py            # http://nt-box:8080 (or via the Desk tunnel host)
```
Once the ZED is fixed, do not move it again without redoing C.

## C. Hand-eye calibration (40 min) -> `real2sim/calibration.json`, applied to the sim

Board: print `board.pdf` (100 %), measure the ruler, tape the board flat in the middle of the work area.
```bash
.venv/bin/python real2sim/calibrate.py --print-board board.pdf                         # if not printed yet
.venv/bin/python real2sim/calibrate.py --touch --robot-run                              # 3 fingertip touches (hand guiding)
.venv/bin/python real2sim/calibrate.py --shoulder-from-board --robot-run --ruler-mm <measured>   # ZED pose, 5 frames
.venv/bin/python real2sim/calibrate.py --wrist --robot-run --ruler-mm <measured>        # MOVES THE ARM: 20 poses over the board
.venv/bin/python real2sim/calibrate.py --apply-to-sim-only
```
`--wrist` is slow (`--dyn 0.1`) and asks for Enter before the first move; stand at the E-stop. Accept when the
consistency error prints under 5 mm / 1 deg (it refuses to write otherwise). Paste the summary lines to me.

## D. Item 5: Claude bare on the cube, 5 trials (60 min, only after A)

Rehearse once without hardware first (any terminal, even remote): terminal 1 `.venv/bin/python
scripts/robot_server.py --backend fake`, terminal 2 the run command below with `-E backend=fake -T trials=1`.
You get the gates (Enter before homing, Enter after placing the cube) and the verdict prompt (y / partial / n,
then the stage number as the note).

At the station (the 3.8 cm orange cube on its mark, the target tape mark blackened; check nothing else holds the
arm or cameras first):
```bash
# terminal 1 (holds the arm + cameras; home MOVES THE ARM slowly, dyn 0.1 x 2). The floor is the measured table
# plane + 12 mm automatically (real2sim/station_points.json); it prints the plane it loaded.
FRANKA_AT_STATION=1 .venv/bin/python scripts/robot_server.py --backend real --robot-run
# terminal 2 (-T target= is how the instruction names the target; default "black tape mark", cube "orange cube")
set -a; . ./.env; set +a
.venv312/bin/inspect-robots run --task cube_pick -T scorer=operator -T trials=5 -T seconds=600 \
  --policy agent --embodiment franka_eef -E backend=real \
  -P model=anthropic/claude-fable-5-2 -P images=on_demand -P effort=low --store-frames --log-dir logs/bench
```
The cap: 10 min for LLM policies, 5 min for VLAs (see below and notes/baselines_plan.md 2026-12-01).
Per trial: Enter -> arm homes; place the cube on its mark, Enter; the agent runs; Esc ends a trial early (unsafe,
or hopeless: that is the intervention we count); verdict prompt: `y` (released covering the mark), `partial`
(stage 1-3), `n`; note = stage number. To stop the run between trials type `q` at the "the arm will HOME next" prompt: the log with the finished
trials is written. Ctrl-C there writes NO log (trial 1 on 2026-12-01 survived only in the wire capture).
Wall-clock cap, decided 2026-12-01: **10 minutes** per trial for the LLM
policies (start your timer at the second Enter; Esc at 10:00, verdict by the ladder), 5 minutes for the VLAs.
`-T seconds=600` only widens the framework's step budget so it never cuts in before your Esc. The E-stop is the only
other control; the server clamps every target to the box (x 0.20-0.75, y +-0.45, z floor-0.70) and 5 cm per
command, and the impedance tracker is compliant (K 600 N/m, 3 cm error clip).

Afterwards: `git add real2sim/station_points.json real2sim/calibration.json logs/bench` is NOT the plan (logs are
ignored); paste the run summary and I pull the EvalLog from `logs/bench` for the writeup.

## E. Pointing tool check (20 min, any time after A-C; before the item 6 trials)

The agent's `locate(camera, x, y)` tool (item 6) turns a pixel into a base-frame point. In sim it is exact to
~2 mm; on the station it rests on the calibrations, so check it once against a fingertip touch:
1. Terminal 1 as in D (`--backend real --robot-run`); it must print `camera calibration from
   real2sim/calibration.json: T_base_cam, T_ee_cam`, `ZED S/N 38898172 through the SDK: rectified left 1280x720 +
   depth` and `RealSense colour stream started` (depth alongside). If the ZED line says "UVC" instead, the SDK
   could not open it (another process holding it?): locate then uses the raw-image model, which is a 1-2 cm
   worse answer; if it prints "RealSense depth stream could not start", say so.
2. Cube on its mark. Terminal 2: `.venv312/bin/python scripts/locate_check.py` (prints both camera images with
   a cursor, you click or type the pixel of the cube's top centre in each; it prints the point each camera
   gives). Compare with the cube mark's touch (0.4717, -0.084, touch z 0.0204 -> top 0.012 + 0.038 = 0.050):
   wrist (depth) should be within ~1 cm in x/y and ~5 mm in z; shoulder (table-plane) within ~1 cm in x/y for a
   point on the TABLE (point at the black tape mark instead: expect 0.4188, 0.1914, z about 0.013).
3. If the wrist is off by more than 2 cm, the depth-to-colour alignment or `T_ee_cam` is wrong: tell me the
   numbers; nothing else needs redoing.

DONE 2026-12-01 (arm at home, nothing moved). First pass with the ZED over UVC: wrist (depth) 7 / 1 / 4 mm off
the cube top; shoulder (table plane) 2.5 cm off the tape mark, because the UVC image is the raw left image while
the calibration used the SDK's rectified one (principal points 7 x 12 px apart). Fixed by opening the ZED through
the SDK (rectified + depth): shoulder on the tape mark 3 mm x / ~10 mm y / 3 mm z with depth, the cube's bottom
edge within 2 mm; wrist within 8 mm in x/y, z drifting ~1 cm over seconds because the D405 is 53 cm from the cube
at home (beyond its best range); fine close up. Depth lookups now take the median of a 5x5 patch.
