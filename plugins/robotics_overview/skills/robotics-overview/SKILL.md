---
name: robotics-overview
description: >-
  Overview and routing guide for the Antigravity Robotics plugin suite and
  CAD and Simulation plugin. Use when the user asks what robotics plugins exist,
  which robotics plugin to install for a task, or runs /robotics-overview.
  Don't use for executing a simulation, robot control, hardware design, or HRI
  task directly (use the matching domain plugin's skills).
metadata:
  publisher: google
---

# Antigravity Robotics: Overview

Answer only what was asked, and keep it short.

## Robotics plugins

Give a short overview of the Robotics plugins on the Antigravity Marketplace
(plus the companion `cad` plugin when mechanical parts or printable hardware are
involved):

Plugin | Display Name | For
--- | --- | ---
`robotics-overview` | **Robotics Overview** | Suite overview, plugin routing, and sharing robotics demos on GitHub Discussions
`robotics-simulation` | **Robotics Simulation (MuJoCo)** | MuJoCo physics and 3D Studio viewer, 3D asset creation and auditing, task creation and validation, RL training, robot system identification, and sim-to-real transfer
`robotics-planning-and-control` | **Robotics Planning & Control** | Real-robot bring-up and safety rules, camera and workspace calibration, 3D object perception, inverse kinematics, motion planning, visual servoing, manipulation, and interactive robot control
`robotics-hardware-design` | **Robotics Hardware Design** | CAD-to-simulation conversion with printability checks, custom end-effector and fixture design, and iterative hardware-skill co-design
`human-robot-interaction` | **Human-Robot Interaction** | Expressive robot gestures and human-robot interaction workflows
`cad` | **CAD and Simulation** | Parametric 3D mechanical/electrical CAD, FEA/CFD, and printable robot parts, fixtures, and mounts

## Routing guidance

1.  Match the user's goal to the smallest set of plugins above and recommend
    adding them from the Antigravity Marketplace using their display names.
2.  For sim-to-real workflows on a physical arm, pair `robotics-simulation`
    with `robotics-planning-and-control`.
3.  For custom 3D-printed end-effectors, fixtures, or hardware-skill
    co-design, pair `cad` with `robotics-hardware-design` (and
    `robotics-simulation` for full MuJoCo simulation).
4.  When the user wants to share a finished real-robot or simulation demo,
    point them to `share-example` in this plugin.
