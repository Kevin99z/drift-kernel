# DriftKernel Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox syntax for tracking.

**Goal:** Create a standalone 3D C++ kernel and verify its behavior against the TS reference on a new feature branch.

**Architecture:** Dependency-free C++17 core with injected data and a thin Node-API adapter. The TS game supplies source presets at test runtime.

**Tech Stack:** C++17, CMake/Clang, Node-API, TypeScript/Vitest.

**Spec:** [design.md](design.md)

## Global Constraints
- Preserve 3D state, original contact geometry and layer/winding semantics.
- No new car tuning fields, force multipliers or parameter guessing.
- Keep original TS physics unchanged; comparison changes stay on a feature branch.
- No extracted assets committed to DriftKernel; no public publishing or master merge.
- Double precision, fixed timestep, isolated state; unsupported track scripts explicit.

## Review Focus
- Reject nonfinite/invalid inputs, timesteps, configuration, layers and curves.
- Held boost and button edges retain lifecycle semantics.
- Deep-copy contacts across snapshots and environments.
- Downslopes allow separation; high-speed movement cannot tunnel through road.
- Contact iteration/winding/ties match the reference, including ignored wall hits.

### Task 1: Native vehicle dynamics and 3D contacts
**Files:** include/driftkernel/kernel.hpp, src/{kernel,dynamics,boost,contact}.cpp, tests/core.cpp.
**Interfaces:** State, Input, Parameters, Triangle, World; step(State, Input, Parameters, dt, World*), telemetry(...).
- [x] Write differential tests first and observe failure before implementation.
- [x] Define types; port curves, drift, forces, boosts, flight and static contact.
- [x] Run native and trajectory differential tests; fix first divergent steps.

### Task 2: Node binding and TS validation
**Files:** bindings/node/addon.cpp, scripts/build-node.mjs; TS scripts/drift-kernel-compare.ts, tests/drift-kernel.test.ts.
**Interfaces:** simulate({parameters,profile,contact,wall,collider,state,inputs,dt,triangles?}) -> {states,telemetry}.
- [x] Validate and bind owned snapshots; compile with installed Node headers.
- [x] Compare every step, discrete events, restored states, curves and 3D contact.
- [x] Add seeded scenarios and a repeatable report script.

### Task 3: Verification and handoff
**Files:** README.md, SUMMARY.md, docs/validation.md; TS docs/drift-kernel.md, SUMMARY.md.
- [x] Run native tests, differential suite, complete TS suite and TS build.
- [x] Fresh review and address material findings, then rerun verification.
- [x] Commit scoped files in each repository; leave master unchanged.
