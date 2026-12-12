# Gripper controller firmware

The sketch in `gripper_controller/` provides the
OpenRB-150 Dynamixel command bridge and KY-023 joystick telemetry. It uses
115200 USB baud, 57600 motor-bus baud, and motor ID 0 for the hand.

## Setup

```bash
arduino-cli config init
arduino-cli config add board_manager.additional_urls \
    https://raw.githubusercontent.com/ROBOTIS-GIT/OpenRB-150/master/package_openrb_index.json
arduino-cli core update-index
arduino-cli core install OpenRB-150:samd
arduino-cli lib install Dynamixel2Arduino
arduino-cli board list
```

No IMU shield or MKRIMU library is needed. The telemetry line is
`DATA,<joystick_x>,<joystick_y>,<button>`, where button 0 means pressed.

## Compile and upload

```bash
arduino-cli compile --fqbn OpenRB-150:samd:OpenRB-150 arduino/gripper_controller
arduino-cli upload --fqbn OpenRB-150:samd:OpenRB-150 \
    -p /dev/ttyACM0 arduino/gripper_controller
```

`arduino/flash.sh arduino/gripper_controller /dev/ttyACM0` also compiles and
uploads. On macOS select `/dev/cu.usbmodem*`; the board can re-enumerate after
upload, so inspect `arduino-cli board list` before starting capture.

## Control and capture

```bash
.venv/bin/python scripts/gripper_controller.py --device /dev/ttyACM0
```

The controller calibrates OPEN using the joystick and button, then provides
continuous or button-hold control. See the [controller](../specs/gripper_controller.md)
and [PNG collector](../data-collection/README.md).
