# Your rig configuration

Generate stereo calibration and optional mask prompts for your assembled rig.
No reusable rig-specific calibration values are bundled.

- **Stereo calibration:** follow the [calibration guide](../docs/intrinsic_calibration_handheld.md)
  and pass the resulting JSON with `--calibration /path/to/stereo.json`.
- **Gripper-mask prompts:** annotate a rectified recording with
  `scripts/gripper_mask_annotate_viser.py --recording /path/to/take_rect`.
  Set `PROMPTS_RECT=/path/to/take_rect` for evaluation, or `GRIPPER_MASK=0` to skip
  gripper masking. The prompt recording must retain its calibration and source
  calibration file. Regenerate prompts if the mounting changes.

User files here are ignored by Git. Calibration can live outside this repository.
See the [processing runbook](../docs/slam_eval_handheld.md).
