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
   the 10 cm blue square's outline so its centre is the mark.
4. Optional now, otherwise next session: `mug`, `dripper_home`, `kettle_switch`, `scoop`, `filter_stack`, `tray`.

Paste the printed JSON to me (also saved as `real2sim/station_points.json`, commit it). I then set the table
extents and `table_z` in `sim/scenes/table_bench.xml`, `robot.py` (`TABLE_X/Y/Z`) and the server's `--z-floor`
(table z + 12 mm), which also fixes the 26 layout tests.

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

At the station, after A (needs the measured z floor; cube on its mark, square taped):
```bash
# terminal 1 (holds the arm + cameras; home MOVES THE ARM slowly, dyn 0.1 x 2)
FRANKA_AT_STATION=1 .venv/bin/python scripts/robot_server.py --backend real --robot-run --z-floor <table_z + 0.012>
# terminal 2
set -a; . ./.env; set +a
.venv312/bin/inspect-robots run --task cube_pick -T scorer=operator -T trials=5 --policy agent \
  --embodiment franka_eef -E backend=real -P model=anthropic/claude-fable-5-2 -P images=on_demand -P effort=low \
  --store-frames --log-dir logs/bench
```
Per trial: Enter -> arm homes; place the cube on its mark, Enter; the agent runs; Esc ends a trial early (unsafe,
or hopeless: that is the intervention we count); verdict prompt: `y` (released on the square), `partial`
(stage 1-3), `n`; note = stage number. Five minutes wall-clock per trial is your Esc. The E-stop is the only
other control; the server clamps every target to the box (x 0.20-0.75, y +-0.45, z floor-0.70) and 5 cm per
command, and the impedance tracker is compliant (K 600 N/m, 3 cm error clip).

Afterwards: `git add real2sim/station_points.json real2sim/calibration.json logs/bench` is NOT the plan (logs are
ignored); paste the run summary and I pull the EvalLog from `logs/bench` for the writeup.
