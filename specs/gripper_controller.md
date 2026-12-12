# Gripper Controller

The hand has one motor: the right finger (ID 0). It uses the OpenRB-150
ASCII bridge and supports calibrated button-hold or continuous joystick control.

---

## 1. Behaviour

One motor: the right finger (ID 0).  Two stages.

### Stage 1 — adaptive OPEN calibration (runs first)

The finger jogs live under the joystick **axis** (default VRY) so the open
width can be dialled in by eye.  It starts fully open (`cal_lo`) and is
tightened toward the fixed close position (`cal_hi = close − 100`).  A single
**button click** locks the current position in as the OPEN target; the handoff
then waits for the button to be **released** before stage 2 begins.  Skip with
`--no-calibrate` (uses `--open` directly).

### Stage 2 — button-hold control

| Input | Right finger (ID 0) |
|-------|---------------------|
| Button **released** (default rest state) | moves to **OPEN** (stage-1 value) |
| Button **pressed** (held down)           | moves to **CLOSE** (2100) |

- KY-023 `SW` polarity as observed on this unit: `btn = 1` when pressed,
  `btn = 0` when released (`BTN_PRESSED = 1`).  `--invert-button` flips it.
- Closing force is bounded by `pwm_limit` (`--grip-pwm`).

### 1.1 Speed — `--velocity`

Single `--velocity` flag (rpm) → the motor's `profile_velocity`.  Default
medium = 30 (slow ~10, fast ~60).

### 1.2 Continuous mode — `--cont`

With `--cont`, the gripper is **not** discrete open/close.  Instead the
joystick **axis** position is mapped continuously onto the finger's
`[open, close]` range (analog input):

1. On entry, the user **sweeps** the joystick through its full range for ~3 s;
   the observed min/max define the axis endpoints (falls back to the full ADC
   range 0–1023 if barely moved).
2. Thereafter, `axis_norm ∈ [0,1]` maps linearly to
   `open + axis_norm × (close − open)`.  `--joy-invert` flips which end is
   open.  Exponential smoothing (`--cont-smooth`, default 0.3) suppresses ADC
   jitter; goal writes below `CONT_WRITE_DEADBAND` (3 ticks) are skipped.

Continuous mode **skips stage 1** (the open/close endpoints already define the
range) and ignores the button.  `[q]` still quits.

---

## 3. Constants (top of `openjaws/dynamixel/gripper.py`)

```python
RIGHT_OPEN  = 1000   # right finger — button released (default)
RIGHT_CLOSE = 2100   # right finger — button pressed
BTN_PRESSED = 1      # observed: joy_btn == 1 when pressed
```

Overridable from the CLI (`--open`, `--close`, `--invert-button`).

---

## 4. CLI

```bash
# default: stage 1 calibrate, then button-hold, medium speed
uv run --extra serial python3 scripts/gripper_controller.py --device /dev/cu.usbmodem1101

# skip calibration, slower
uv run --extra serial python3 scripts/gripper_controller.py \
    --device /dev/cu.usbmodem1101 --no-calibrate --velocity 15
```

| Arg | Default | Meaning |
|-----|---------|---------|
| `--device` | `/dev/ttyACM0` | OpenRB-150 serial device (use `/dev/cu.usbmodem1101` on macOS) |
| `--baud` | `115200` | USB-serial baud rate |
| `--id` | `0` | Dynamixel ID of the (single) right-finger motor |
| `--velocity` | `30` | right-finger speed in rpm (medium) |
| `--open` | `1000` | right-finger position when button released |
| `--close` | `2100` | right-finger position when button pressed |
| `--grip-pwm` | `480` | `pwm_limit` (0–885) bounding clamp force |
| `--invert-button` | — | flip the pressed/released polarity |
| `--cont` | — | continuous mode: map joystick axis onto open↔close (no discrete button) |
| `--cont-smooth` | `0.3` | continuous smoothing 0–1 (lower = smoother/laggier) |
| `--no-calibrate` | — | skip stage 1; use `--open` directly |
| `--joy-axis` | `y` | joystick axis for jog/continuous control (VRY) |
| `--joy-invert` | — | invert the stage-1 jog axis |
| `--joy-deadband` | `60` | ±ADC counts treated as neutral in stage 1 |
| `--open-min` | `--open` | most-open tick allowed in stage 1 |
| `--open-max` | `--close − 100` | least-open tick allowed in stage 1 |

Keyboard: `[q]` quits (disables torque).

---

## 5. File locations

| File | Purpose |
|------|---------|
| `openjaws/dynamixel/openrb.py` | `OpenRBBus` serial protocol |
| `openjaws/dynamixel/gripper.py` | `GripperController` control logic |
| `scripts/gripper_controller.py` | CLI app |
| `specs/gripper_controller.md` | this document |
