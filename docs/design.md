# DriftKernel design

DriftKernel is an independent C++17 three-dimensional arcade vehicle simulation kernel. The first reinforcement-learning curriculum uses flat tracks; that does not constrain the kernel to two dimensions.

The initial deliverable ports the existing TypeScript vehicle dynamics, drift and boost state machines, air dynamics, four-ray ground contact and eight-ray wall response, with static 3D triangle collision. State includes height, vertical velocity, pitch, roll and persistent contact history. The caller supplies parameters, Hermite curves, collider dimensions, contact configuration and triangle layer/winding metadata. No proprietary assets or car presets are committed here.

Node-API exposes native simulation for TypeScript differential validation. Each run has its own state, immutable configuration and world; snapshots preserve every implemented state field. C++ uses double precision and fixed timesteps without fast-math. Inputs retain digital steering and button-edge semantics. Native outputs are compared to the TS reference at every step, including discrete events. Python/WASM bindings and PPO are subsequent deliverables sharing the same core.

Validation covers straight acceleration, steering, drift/retrigger/countersteer, boost chaining, manual/automatic small boosts, brake interruption/reverse, start boost, takeoff/flight/landing, original layer/winding queries and wall response. Individual kernels and complete trajectories need coverage. Test configurations are supplied by the private TS project and are not copied into this repository.

This ports the reference implementation's behavior; it is not complete parity with the original game's PhysX engine. Track-specific animation, gravity-warp and forced-path scripts are outside the first static-world port and must fail explicitly if requested through the comparison adapter. Add them before evaluating courses that require them. Plane curricula use genuine 3D geometry and the same vehicle solver.

The standalone repository is local only for now. No public remote is created and no license is assumed on the user's behalf.

Python persistent binding, Gymnasium and planar PPO smoke are implemented as of 2026-10-15; see [training](python-training.md). The original core/static-world scope above remains unchanged.
