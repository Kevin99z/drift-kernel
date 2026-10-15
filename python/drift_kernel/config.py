"""Configuration injection and an independently authored public test vehicle."""
import json
from pathlib import Path


def load_config(path):
    """Load a local JSON export (parameters/profile/contact/wall/collider/state)."""
    with Path(path).open(encoding="utf-8") as source:
        config = json.load(source)
    if not isinstance(config, dict):
        raise ValueError("Vehicle configuration must be a JSON object")
    required = {"parameters", "profile", "contact", "wall", "collider"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Missing configuration sections: {', '.join(sorted(missing))}")
    return config


def synthetic_config():
    """Fresh, authored test data; these values are not game vehicle presets."""
    parameters = {
        "kartId": 0, "physicsKartId": 0, "autoGatherFactor": 0,
        "startBoostDuration": 0.7, "mass": 160, "driveForce": 2600,
        "driftDriveForce": 2300, "releasedDriveForce": 2100,
        "boostMultiplier": 1.65, "boostDuration": 0.4, "autoSmallBoost": 0,
        "smallBoostMultiplier": 1.3, "smallBoostDuration": 0.25,
        "smallBoostMinDriftTime": 0.25, "smallBoostMinRatio": 0.6,
        "smallBoostWindow": 0.9, "smallBoostDoubleCheckTime": 0.35,
        "smallBoostDoubleDelay": 0.12, "smallBoostDoubleDuration": 0.3,
        "smallBoostDoubleMultiplier": 1.4, "terrainMode": 0,
        "airDriveForce": 500, "airDrag": 4, "airGravityFactor": 1,
        "airYawDamping": 100, "airPitchSpeed": 2, "driftGaugeFactor": 0.15,
        "driftMaxGauge": 120, "driftGaugeMinus": 2, "fullGaugeTime": 0.1,
        "nitroSlots": 2, "autoChangeGather": 1, "reverseGatherNitro": 3,
        "reverseGatherMinTime": 0.15, "driftReturnProtect": 1,
        "linearDrag": 7, "quadraticDrag": 1.1, "heldDragMultiplier": 1.1,
        "driftAngleDrag": 1, "counterSteerDrag": 1, "driftQuadraticDrag": 1.2,
        "frontGrip": 1.2, "rearGrip": 1.3, "maxSteer": 0.45,
        "steerFalloff": 24, "torqueResistFactor": 1,
        "normalDriftTorqueResistFactor": 0.8, "forceDriftTorqueResistFactor": 0.7,
        "triggerDuration": 0.18, "slipBack": 0.3, "minDriftSpeed": 5,
        "exitDriftSpeed": 2, "exitAngle": 0.12, "minDriftDuration": 0.25,
        "maxSpeed": 35, "boostMaxSpeed": 45, "driftMaxSpeed": 32,
    }
    def key(time, value, slope=0):
        return {"time": time, "value": value, "inSlope": slope, "outSlope": slope}
    return {
        "dt": 1 / 60,
        "parameters": parameters,
        "profile": {"scalars": {"startBoostForceFactor": 1.5, "startBoostTime": 700},
                    "curves": {"forwardForceCurve": [key(0, 0), key(180, -0.3)],
                               "normalStateGroundResistFactorCurve": [key(0, 1)],
                               "forceDriftSlipFactorCurve": [key(0, 0.3)]}},
        "contact": {"scalars": {"maxTravel": 0.3, "contactExDis": 0.8,
                                "goundChangeLevelAngle": 0.5,
                                "goundChangeLevelVelCoef": 1,
                                "goundChangeDownVelCoef": 0,
                                "goundChangeUpVelCoef": 0,
                                "trigFallToJumpVel": 100, "wallNormalCutoff": 0.6,
                                "brakeNoGravitySpeed": 2}, "curves": {}},
        "wall": {"scalars": {}, "curves": {}},
        "collider": {"size": [1.6, 1.0, 2.4], "rootHeight": 0.5,
                     "contactOffsets": [[-0.6, -0.5, 0.9], [0.6, -0.5, 0.9],
                                        [-0.6, -0.5, -0.9], [0.6, -0.5, -0.9]]},
    }
