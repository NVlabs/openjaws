/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/* Gripper controller: OpenRB-150, Dynamixel motor ID 0 and KY-023 joystick.
 * USB serial 115200 baud; motor bus 57600 baud.
 * Joystick telemetry: DATA,<x>,<y>,<button> (button 0 means pressed), at 50 Hz.
 * Required library: Dynamixel2Arduino.
 */

#include <Dynamixel2Arduino.h>

// ── Dynamixel ─────────────────────────────────────────────────────────────
#define DXL_SERIAL   Serial1
const uint8_t DXL_DIR_PIN = 21;
Dynamixel2Arduino dxl(DXL_SERIAL, DXL_DIR_PIN);
const uint32_t DXL_BAUD = 57600;

// ── Joystick (KY-023) ─────────────────────────────────────────────────────
const uint8_t JOY_X_PIN  = A0;
const uint8_t JOY_Y_PIN  = A1;
const uint8_t JOY_SW_PIN = 0;   // active-LOW, INPUT_PULLUP

// ── Reporting cadence ─────────────────────────────────────────────────────
const unsigned long REPORT_MS = 20;     // 50 Hz joystick DATA line
unsigned long lastReport = 0;
String cmdBuf = "";

void setup() {
  Serial.begin(115200);
  while (!Serial) {}

  dxl.begin(DXL_BAUD);
  dxl.setPortProtocolVersion(2.0);

  pinMode(JOY_SW_PIN, INPUT_PULLUP);

}

// ──────────────────────────────────────────────────────────────────────────
void loop() {
  // Non-blocking command reader
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      cmdBuf.trim();
      if (cmdBuf.length() > 0) {
        handleCommand(cmdBuf);
        cmdBuf = "";
      }
    } else {
      cmdBuf += c;
    }
  }

  // Periodic joystick report (50 Hz)
  unsigned long now = millis();
  if (now - lastReport >= REPORT_MS) {
    lastReport = now;
    sendSensorReport();
  }
}

// ──────────────────────────────────────────────────────────────────────────
void sendSensorReport() {
  int xVal = analogRead(JOY_X_PIN);
  int yVal = analogRead(JOY_Y_PIN);
  int btn  = digitalRead(JOY_SW_PIN);   // 0=pressed, 1=released

  Serial.print("DATA,");
  Serial.print(xVal);   Serial.print(',');
  Serial.print(yVal);   Serial.print(',');
  Serial.print(btn);
  Serial.println();
}

// ──────────────────────────────────────────────────────────────────────────
// Parse helpers

void handleCommand(const String& line) {
  int s1 = line.indexOf(' ');
  String cmd = (s1 < 0) ? line : line.substring(0, s1);
  cmd.toUpperCase();

  // ── MOVE id pos  (no response — fire and forget) ──
  if (cmd == "MOVE") {
    int s2 = line.indexOf(' ', s1 + 1);
    if (s2 < 0) return;
    uint8_t id  = (uint8_t)line.substring(s1 + 1, s2).toInt();
    int32_t pos = line.substring(s2 + 1).toInt();
    dxl.setGoalPosition(id, (float)pos, UNIT_RAW);
    return;  // intentionally no response
  }

  // ── TORQ id 0/1 ──
  if (cmd == "TORQ") {
    int s2 = line.indexOf(' ', s1 + 1);
    if (s2 < 0) { Serial.println("ERR"); return; }
    uint8_t id  = (uint8_t)line.substring(s1 + 1, s2).toInt();
    int     val = line.substring(s2 + 1).toInt();
    bool ok = val ? dxl.torqueOn(id) : dxl.torqueOff(id);
    Serial.println(ok ? "OK" : "ERR");
    return;
  }

  // ── MODE id mode  (auto torque-off required for EEPROM) ──
  if (cmd == "MODE") {
    int s2 = line.indexOf(' ', s1 + 1);
    if (s2 < 0) { Serial.println("ERR"); return; }
    uint8_t id   = (uint8_t)line.substring(s1 + 1, s2).toInt();
    uint8_t mode = (uint8_t)line.substring(s2 + 1).toInt();
    dxl.torqueOff(id);
    bool ok = dxl.setOperatingMode(id, mode);
    Serial.println(ok ? "OK" : "ERR");
    return;
  }

  // ── VELO id val ──
  if (cmd == "VELO") {
    int s2 = line.indexOf(' ', s1 + 1);
    if (s2 < 0) { Serial.println("ERR"); return; }
    uint8_t id  = (uint8_t)line.substring(s1 + 1, s2).toInt();
    int32_t val = line.substring(s2 + 1).toInt();
    bool ok = dxl.writeControlTableItem(ControlTableItem::PROFILE_VELOCITY, id, val);
    Serial.println(ok ? "OK" : "ERR");
    return;
  }

  // ── PWML id val  (EEPROM: torque must be off before calling) ──
  if (cmd == "PWML") {
    int s2 = line.indexOf(' ', s1 + 1);
    if (s2 < 0) { Serial.println("ERR"); return; }
    uint8_t id  = (uint8_t)line.substring(s1 + 1, s2).toInt();
    int32_t val = line.substring(s2 + 1).toInt();
    bool ok = dxl.writeControlTableItem(ControlTableItem::PWM_LIMIT, id, val);
    Serial.println(ok ? "OK" : "ERR");
    return;
  }

  // ── RPOS id ──
  if (cmd == "RPOS") {
    uint8_t id = (uint8_t)line.substring(s1 + 1).toInt();
    int32_t pos = (int32_t)dxl.getPresentPosition(id, UNIT_RAW);
    Serial.println(pos);
    return;
  }

  // ── RLOAD id ──
  if (cmd == "RLOAD") {
    uint8_t id   = (uint8_t)line.substring(s1 + 1).toInt();
    int16_t load = (int16_t)dxl.readControlTableItem(ControlTableItem::PRESENT_LOAD, id);
    Serial.println(load);
    return;
  }

  // ── RALL id0 id1  (batch read: pos0 load0 pos1 load1) ──
  if (cmd == "RALL") {
    int s2 = line.indexOf(' ', s1 + 1);
    if (s2 < 0) { Serial.println("ERR"); return; }
    uint8_t id0 = (uint8_t)line.substring(s1 + 1, s2).toInt();
    uint8_t id1 = (uint8_t)line.substring(s2 + 1).toInt();
    int32_t pos0  = (int32_t)dxl.getPresentPosition(id0, UNIT_RAW);
    int16_t load0 = (int16_t)dxl.readControlTableItem(ControlTableItem::PRESENT_LOAD, id0);
    int32_t pos1  = (int32_t)dxl.getPresentPosition(id1, UNIT_RAW);
    int16_t load1 = (int16_t)dxl.readControlTableItem(ControlTableItem::PRESENT_LOAD, id1);
    Serial.print(pos0);  Serial.print(' ');
    Serial.print(load0); Serial.print(' ');
    Serial.print(pos1);  Serial.print(' ');
    Serial.println(load1);
    return;
  }

  // ── PING id ──
  if (cmd == "PING") {
    uint8_t id = (uint8_t)line.substring(s1 + 1).toInt();
    Serial.println(dxl.ping(id) ? "OK" : "ERR");
    return;
  }

  // ── REBOOT id  (clears latched hardware error flags) ──
  if (cmd == "REBOOT") {
    uint8_t id = (uint8_t)line.substring(s1 + 1).toInt();
    Serial.println(dxl.reboot(id) ? "OK" : "ERR");
    return;
  }

  // ── HERR id  read Hardware Error Status (bitmask) -> <int> ──
  if (cmd == "HERR") {
    uint8_t id = (uint8_t)line.substring(s1 + 1).toInt();
    int32_t herr = dxl.readControlTableItem(ControlTableItem::HARDWARE_ERROR_STATUS, id);
    Serial.println(herr);
    return;
  }

  // ── VOLT id  read Present Input Voltage (0.1 V units) -> <int> ──
  if (cmd == "VOLT") {
    uint8_t id = (uint8_t)line.substring(s1 + 1).toInt();
    int32_t v = dxl.readControlTableItem(ControlTableItem::PRESENT_INPUT_VOLTAGE, id);
    Serial.println(v);
    return;
  }
}
