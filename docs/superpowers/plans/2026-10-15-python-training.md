# Python Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox syntax for tracking.

**Goal:** Run PPO against the C++ 3D kernel on an authored planar rectangular course, with drift/nitrogen/small-boost controls.

**Architecture:** Persistent pybind11 Simulation, Gymnasium, CPU SB3 PPO, curriculum and replay export. Private source profiles arrive through an ignored JSON export; public tests use synthetic data.

**Tech Stack:** C++17/pybind11, Python 3.12, NumPy, Gymnasium, PyTorch/SB3, unittest.

**Spec:** [Python training](../specs/2026-10-15-python-training.md)

## Global Constraints
- Preserve native 3D physics and input-edge semantics; no reward boost-use farming.
- No original assets/presets in public repo. No master merge/publishing.
- Actual solid track walls; reject an invalid escape instead of clamping position.
- 60 Hz physics / 20 Hz decisions; termination checked each physical step.
- Reproducible training/evaluation seeds, saved config and observation schema.

## Review Focus
- Native snapshots and multiple envs cannot share mutable state.
- Gate wrap/reverse/teleport must not create fraudulent progress/laps.
- Gym time-limit truncation must preserve terminal observations/bootstrap.
- Nitro holding and manual small-boost edges must be testable through Python.
- Short training success must not be represented as full-lap mastery.

### Task 1: Persistent native Python binding
**Files:** bindings/python/module.cpp, scripts/build-python.py, python/drift_kernel/native.py, python/tests/test_native.py.
**Interfaces:** Simulation(config, triangles=[], layers=[], assist_ranges=[], smart_assist=False), step(input, substeps=1), snapshot(), restore(state), start_boost().
- [x] Write failing tests for native step/snapshot/isolation and real boost edges.
- [x] Implement safe owned configuration/world/state, scoped GIL release and binding build.
- [x] Verify Python/native/TS parity through exported private config.

### Task 2: Authored planar course
**Files:** python/drift_kernel/course.py, python/tests/test_course.py.
**Interfaces:** Course.canal_rectangle(), triangles/layers, start_pose, project(point), sample(s), contains(point), gate_crossings(old,new,next_gate).
- [x] Test two sharp/two round corners, continuous walls, containment and ordered crossings.
- [x] Generate matched floor/wall 3D triangles with winding and a complete closed route.
- [x] Validate collision/containment during driving.

### Task 3: Gymnasium / PPO / replay
**Files:** python/drift_kernel/{env,curriculum,train,replay}.py, python/tests/test_env.py, pyproject.toml.
**Interfaces:** DriftEnv(config, course, stage), reset/step, native-state info; train/evaluate CLI saves models and schema.
- [x] Test action mapping, reward anti-farming, termination/truncation and deterministic reset.
- [x] Implement observations, progress ledger, curriculum, PPO train/resume/eval and replay.
- [x] Run check_env, native/Python suites, short PPO run and evaluated replay.

### Task 4: Verification / documentation
**Files:** README.md, SUMMARY.md, docs/python-training.md; private TS exporter and binding parity checks.
- [x] Verify TS parity and native suites after binding additions.
- [x] Fresh review, fix material issues, run full applicable checks and save exact results.
- [x] Commit scoped files in both repositories, preserve unrelated work.
