#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import habitat_sim
import numpy as np
from habitat_sim.agent import ActionSpec, ActuationSpec, AgentConfiguration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()

    simulator = habitat_sim.SimulatorConfiguration()
    simulator.scene_id = str(args.scene.resolve())
    simulator.gpu_device_id = args.gpu_index

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    rgb.resolution = [256, 256]
    rgb.position = [0.0, 1.5, 0.0]

    agent = AgentConfiguration()
    agent.sensor_specifications = [rgb]
    agent.action_space = {
        "move_forward": ActionSpec(
            "move_forward",
            ActuationSpec(amount=0.25),
        ),
        "turn_left": ActionSpec("turn_left", ActuationSpec(amount=30.0)),
    }

    sim = habitat_sim.Simulator(habitat_sim.Configuration(simulator, [agent]))
    try:
        sim.initialize_agent(0)
        first = np.asarray(sim.get_sensor_observations()["rgb"])
        second_observation = sim.step("turn_left")
        second = np.asarray(second_observation["rgb"])
        payload = {
            "schema": "nav3r-habitat-render-smoke/v1",
            "status": "complete",
            "formal_r2r_result": False,
            "scene": str(args.scene.resolve()),
            "habitat_sim": getattr(habitat_sim, "__version__", "0.3.3"),
            "gpu_device_id": args.gpu_index,
            "sensor_shape": list(first.shape),
            "first_frame_mean": float(first.mean()),
            "second_frame_mean": float(second.mean()),
            "frames_differ": bool(np.any(first != second)),
            "action": "turn_left_30_degrees",
            "note": (
                "This verifies EGL rendering and action stepping only. It is "
                "not an R2R-CE metric and does not substitute for MP3D."
            ),
        }
    finally:
        sim.close()

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_json.with_suffix(args.output_json.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, args.output_json)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
