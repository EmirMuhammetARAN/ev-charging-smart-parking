"""Generate synthetic EV charging station images in NVIDIA Isaac Sim 5.1.

Open the station scene, paste this file into Window > Script Editor and press Run. Every frame parks random
cars, connects or drops the charging plugs and saves a viewport capture. Labels are added later in Roboflow.

To stop early, run this in the Script Editor:
    import carb; carb.settings.get_settings().set_bool("/tubitak/stop_script", True)
"""

import asyncio
import random
from pathlib import Path

import carb
import omni.kit.app
import omni.usd
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
from pxr import Gf, Sdf, UsdGeom

PREVIEW_ONLY = False  # Set up one scene with every car charging and capture nothing
ANOMALIES = True  # Crooked parking and plugs left on the ground
NUM_FRAMES = 40
RENDER_SECONDS = 18.0  # Path tracing time per image: 15-20 s at 1024x1024, 30-35 s at 1080p
OUTPUT_DIR = Path.home() / "Documents" / "omniverse_captures_anomali"  # Must be ASCII, the capture API needs it

STOP_FLAG = "/tubitak/stop_script"
PLUG_MODEL = "/World/Electric_Vehicle_Cable"

# Car -> height, plug position on the car, plug rotation, cable end relative to the plug
CARS = {
    "/World/_020_Mazda_3_Hatchback": (0.0, (0.2896, 0.4667, 0.30471), (180, -90, 90), (0.07, -0.01, -0.08)),
    "/World/_026_Ferrari_849_Testarossa": (0.0, (0.1287, 0.3946, 0.3397), (90, 0, -180), (0.079, -0.01, 0.07)),
    "/World/Generic_Sedan_Car": (0.0, (0.2894, 0.4285, 0.2799), (180, -90, 90), (0.07, -0.01, -0.08)),
    "/World/Nissan_4x4": (0.266, (0.3528, 0.3471, 0.2671), (0, -90, -90), (0.07, -0.01, -0.08)),
    "/World/Suv_Car": (0.0, (0.2783, 0.4039, 0.3091), (180, -90, 90), (0.07, -0.01, -0.08)),
    "/World/Suv_Car_01": (0.0, (0.2751, 0.4089, 0.3091), (180, -90, 90), (0.07, -0.01, -0.08)),
}

# Station -> parking spot, plug position on the holder, cable outlet
STATIONS = [
    ((1.8758, 5.6641), (1.5775, 4.2043, 0.5630), (1.6279, 4.2016, 0.3803)),
    ((1.0180, 5.6779), (0.8686, 4.2043, 0.5630), (0.9189, 4.2016, 0.3803)),
    ((0.1525, 5.6565), (0.1462, 4.2043, 0.5630), (0.1965, 4.2016, 0.3803)),
    ((-0.7173, 5.6394), (-1.0602, 4.2043, 0.5630), (-1.0098, 4.2016, 0.3803)),
    ((-1.5677, 5.7125), (-1.7684, 4.2043, 0.5630), (-1.7180, 4.2016, 0.3803)),
    ((-2.4362, 5.7075), (-2.4803, 4.2043, 0.5630), (-2.4299, 4.2016, 0.3803)),
]


def get_stage():
    return omni.usd.get_context().get_stage()


def plug_path(station):
    return f"/World/Plug_{station + 1}"


def clone_plugs():
    """Create one copy of the plug model per station."""
    stage = get_stage()
    layer = stage.GetRootLayer()
    for station in range(len(STATIONS)):
        if not stage.GetPrimAtPath(plug_path(station)).IsValid():
            Sdf.CopySpec(layer, PLUG_MODEL, layer, plug_path(station))


def set_car_visible(car, visible):
    imageable = UsdGeom.Imageable(get_stage().GetPrimAtPath(car))
    if visible:
        imageable.MakeVisible()
    else:
        imageable.MakeInvisible()


def move_car(car, x, y, rotation):
    for op in UsdGeom.Xformable(get_stage().GetPrimAtPath(car)).GetOrderedXformOps():
        if op.GetOpName() == "xformOp:translate":
            op.Set(Gf.Vec3d(x, y, CARS[car][0]))
        elif op.GetOpName() == "xformOp:orient":
            op.Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), rotation).GetQuat()))


def move_plug(station, position, rotation):
    prim = get_stage().GetPrimAtPath(plug_path(station))
    xform = UsdGeom.Xformable(prim)
    # A cloned plug has transform ops of other types, so rebuild them
    xform.ClearXformOpOrder()
    for name in prim.GetPropertyNames():
        if name.startswith("xformOp:"):
            prim.RemoveProperty(name)

    double = UsdGeom.XformOp.PrecisionDouble
    xform.AddTranslateOp(double).Set(Gf.Vec3d(*position))
    xform.AddRotateXYZOp(double).Set(Gf.Vec3d(*rotation))
    xform.AddScaleOp(double).Set(Gf.Vec3d(0.8, 0.8, 0.8))
    # The model is Y-up in centimeters, the scene is Z-up in meters
    xform.AddRotateXYZOp(double, "unitsResolve").Set(Gf.Vec3d(90, 0, 0))
    xform.AddScaleOp(double, "unitsResolve").Set(Gf.Vec3d(0.01, 0.01, 0.01))


def draw_cable(station, end, sag, bow):
    """Draw a cable from the station to the plug as a quadratic Bezier curve that sags and bows towards the station."""
    start = STATIONS[station][2]
    lowest = min(start[2], end[2])
    control = (
        (start[0] + end[0]) / 2,
        (start[1] + end[1]) / 2 - bow,
        lowest - min(sag, max(0.0, lowest - 0.05)),
    )
    points = []
    for i in range(20):
        t = i / 19
        points.append(Gf.Vec3f(*(
            (1 - t) ** 2 * a + 2 * (1 - t) * t * c + t ** 2 * b for a, c, b in zip(start, control, end)
        )))

    curve = UsdGeom.BasisCurves.Define(get_stage(), f"/World/Cable_{station + 1}")
    curve.GetPointsAttr().Set(points)
    curve.GetCurveVertexCountsAttr().Set([len(points)])
    curve.GetTypeAttr().Set(UsdGeom.Tokens.linear)
    curve.GetWidthsAttr().Set([0.02])
    curve.GetDisplayColorAttr().Set([Gf.Vec3f(0.05, 0.05, 0.05)])


def plug_in(station, car, x, y):
    """Connect the station's plug to a car parked at (x, y)."""
    _, offset, (rx, ry, rz), cable = CARS[car]
    # Cars park in reverse (180 degrees), which flips the x and y offsets
    plug = (x - offset[0], y - offset[1], offset[2])
    move_plug(station, plug, (rx, ry, rz + 180))
    draw_cable(station, (plug[0] - cable[0], plug[1] - cable[1], plug[2] + cable[2]), sag=0.4, bow=0.15)


def leave_plug(station):
    """Hang an unused plug on its holder, or drop it on the ground if anomalies are enabled."""
    x, y, z = STATIONS[station][1]
    if ANOMALIES:
        position = cable_end = (x + random.uniform(-0.4, 0.4), y + random.uniform(0.3, 1.2), 0.044)
        rotation = (0, -90, random.uniform(0, 360))
    else:
        position, cable_end = (x, y, z), (x - 0.07, y, z - 0.08)
        rotation = (100, -90, 0)
    move_plug(station, position, rotation)
    draw_cable(station, cable_end, sag=0.15, bow=0.0)


def randomize_scene():
    """Park 1-6 random cars at random stations and charge about 60% of them. Returns the number of cars."""
    count = random.randint(1, len(CARS))
    cars = random.sample(list(CARS), count)
    stations = random.sample(range(len(STATIONS)), count)

    for car in CARS:
        set_car_visible(car, car in cars)

    shift_x, shift_y, tilt = (0.8, 0.6, 15) if ANOMALIES else (0.04, 0.03, 0)
    for car, station in zip(cars, stations):
        x = STATIONS[station][0][0] + random.uniform(-shift_x, shift_x)
        y = STATIONS[station][0][1] + random.uniform(-shift_y, shift_y)
        move_car(car, x, y, 180 + random.uniform(-tilt, tilt))
        if PREVIEW_ONLY or random.random() < 0.6:
            plug_in(station, car, x, y)
        else:
            leave_plug(station)

    for station in range(len(STATIONS)):
        if station not in stations:
            leave_plug(station)
    return count


def randomize_sun():
    """Pick a random sun height and direction. Does nothing in environments without a sun."""
    prim = get_stage().GetPrimAtPath("/Environment/DistantLight")
    if not prim.IsValid():
        return
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
            op.Set(Gf.Vec3d(-random.uniform(25, 75), random.uniform(-40, 40), 0))


async def generate_dataset():
    app = omni.kit.app.get_app()
    settings = carb.settings.get_settings()
    settings.set_bool(STOP_FLAG, False)
    clone_plugs()

    if PREVIEW_ONLY:
        randomize_scene()
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for frame in range(NUM_FRAMES):
        if settings.get(STOP_FLAG):
            carb.log_warn("Stopped by user")
            break
        count = randomize_scene()
        if frame % 15 == 0:
            randomize_sun()

        for _ in range(15):
            await app.next_update_async()
        await asyncio.sleep(RENDER_SECONDS)
        capture_viewport_to_file(get_active_viewport(), str(OUTPUT_DIR / f"frame_{frame:04d}.png"))
        carb.log_warn(f"[{frame + 1}/{NUM_FRAMES}] {count} cars")

    for car in CARS:
        set_car_visible(car, True)
    carb.log_warn(f"Finished, images are in {OUTPUT_DIR}")


asyncio.ensure_future(generate_dataset())
