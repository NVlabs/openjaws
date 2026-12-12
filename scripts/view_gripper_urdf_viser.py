# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""View a gripper URDF in viser with a joint-angle slider.

Defaults to the current single-motor handheld gripper URDF.
Pass a different URDF path as the first CLI argument to view that instead
(defaults to the current single-motor handheld gripper).

Every link gets a labeled RGB frame marker that tracks the joint sliders
(toggle visibility with the "show frames" / "show labels" checkboxes).

Usage:
    python3 scripts/view_gripper_urdf_viser.py [path/to/robot.urdf]
"""

import sys
import time
from pathlib import Path

import numpy as np
import viser
import viser.transforms as vtf
import yourdfpy
from viser.extras import ViserUrdf

URDF_PATH = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent.parent
    / "assets"
    / "yam_umi"
    / "UMI_gripper.urdf"
)


def main() -> None:
    urdf = yourdfpy.URDF.load(URDF_PATH, mesh_dir=URDF_PATH.parent)
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=0.4, height=0.4, cell_size=0.01)
    server.scene.add_frame("/base", axes_length=0.04, axes_radius=0.0015)
    viser_urdf = ViserUrdf(server, urdf, root_node_name="/base")

    sliders = []
    for joint_name in urdf.actuated_joint_names:
        joint = urdf.joint_map[joint_name]
        lo = np.degrees(joint.limit.lower) if joint.limit else -180
        hi = np.degrees(joint.limit.upper) if joint.limit else 180
        sliders.append(
            server.gui.add_slider(
                f"{joint_name} (deg)", min=lo, max=hi, step=1, initial_value=0
            )
        )

    marker_links = list(urdf.link_map)
    markers, labels = {}, {}
    for link in marker_links:
        big = "optical" in link
        markers[link] = server.scene.add_frame(
            f"/base/marker_{link}",
            axes_length=0.03 if big else 0.02,
            axes_radius=0.0012 if big else 0.0008,
        )
        labels[link] = server.scene.add_label(
            f"/base/marker_{link}/label", text=link, position=(0.0, 0.0, 0.008)
        )

    frames_cb = server.gui.add_checkbox("show frames", True)
    labels_cb = server.gui.add_checkbox("show labels", True)

    @frames_cb.on_update
    def _(_) -> None:
        for link in marker_links:
            markers[link].visible = frames_cb.value
            labels[link].visible = frames_cb.value and labels_cb.value

    @labels_cb.on_update
    def _(_) -> None:
        for lbl in labels.values():
            lbl.visible = frames_cb.value and labels_cb.value

    def update(_=None) -> None:
        cfg = np.radians([s.value for s in sliders])
        viser_urdf.update_cfg(cfg)
        urdf.update_cfg(cfg)
        for link, marker in markers.items():
            T = urdf.get_transform(link, urdf.base_link)
            marker.position = T[:3, 3]
            marker.wxyz = vtf.SO3.from_matrix(T[:3, :3]).wxyz

    for s in sliders:
        s.on_update(update)
    update()
    print("Viewer running; Ctrl+C to exit.")
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
