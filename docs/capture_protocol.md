# Photo capture protocol (my_screws)

Goal: the ONLY thing that differs between a good and a defective photo is the defect. Anything else that differs
(brightness, position, time of day, file order) is a cue the model can learn instead of the defect.
MVTec `screw` already shows this: its good test images are ~15 grey levels darker than everything else.

## Rig
1. Phone on a fixed mount/clamp looking straight down, about 30 cm above the paper. Do not touch it after setup.
   Use a timer (3 s) or a wired/BT remote so tapping the phone does not shift it.
2. White paper taped flat to the table. Tape the paper down too.
3. Two small tape marks on the paper show where the screw's head end and tip end go. Place every screw on the same marks.
   Decide now: all screws in the SAME orientation (recommended; MVTec's random pose is harder than a fixture).
4. One desk lamp, low, from ONE side, with a diffuser (baking paper/tissue) in front. Same position every time.
   Mark the lamp base and the lamp neck angle with tape. Turn off other lights; close curtains.
5. Fixed camera settings: lock exposure (AE/AF lock, or a pro-camera app), lock focus, lock white balance,
   fixed ISO, flash OFF, HDR OFF, no beauty/auto-enhance, same resolution (max, JPG or HEIC->convert to JPG).

## Session discipline (important)
- Shoot good AND defective images in the SAME session, mixed, under the same lighting.
- Randomise the order: do not shoot all good first then all defects (file order and lamp warm-up drift become cues).
  Draw the next item from a shuffled list.
- Take 3 photos of a lamp-warm-up check at the start and end of the session of the empty paper: brightness should match.
- If anything moves (phone, lamp, paper), start a NEW session id and note it in the CSV; do not mix sessions silently.
- Use DIFFERENT physical screws for train/good vs test/good (prevents the model memorising individual screws).
  Within test, each defective screw is a separate physical screw where possible.

## Counts (targets)
| folder | count |
|---|---|
| train/good | 100+ (lift/re-place the screw between shots: small position changes are natural variation) |
| test/good | 20-30 (different physical screws than train) |
| test/bent, scratched, rusted, damaged_head, missing | ~10 each |
| missing = the empty marks with no screw (logic anomaly: expect PatchCore to struggle) |

## How to make defects (and keep them honest)
- bent: bend gently in a vice/pliers by a small, varying amount (some barely visible).
- scratched/filed: file or sandpaper a few strokes on the head, neck or thread; vary location and depth.
- rusted: leave in salt water (or vinegar+salt) for several hours/days; vary severity.
- damaged_head: grind or hammer the slot/head slightly.
- missing: empty marks, same lighting.
Do not make all defects obvious: include a mix of subtle and clear ones, and record severity in the CSV.

## Naming
`<split>_<type>_<session>_<nnn>.jpg`, e.g. `train_good_s1_007.jpg`, `test_bent_s1_003.jpg`.
Sequential number per (split,type,session). Do not encode severity in the filename (cue); put it in the CSV.

## Log (data/my_screws/log.csv)
Columns: filename, split, defect_type, session, screw_id, severity (none/subtle/clear), notes.
One row per photo. screw_id identifies the physical screw so we can check train/test do not share screws.

## After shooting
Put files in data/my_screws/train/good, test/good, test/<type>. Do not rename afterwards. Then tell me;
I will run the sanity-check script (blur, exposure, framing, brightness per class, filename overlap) BEFORE any model.
