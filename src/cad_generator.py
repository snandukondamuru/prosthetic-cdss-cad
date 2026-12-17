"""Generate illustrative, parametric prosthetic socket concept geometry."""

import math
import struct
import hashlib
import json
from pathlib import Path

import numpy as np


K_LEVEL_LOAD_FACTORS = {"K0": 1.5, "K1": 2.0, "K2": 2.5, "K3": 3.0, "K4": 3.5}
ASSUMED_MATERIAL_STRENGTH_MPA = 20.0


def _design_suffix(values: dict) -> str:
    encoded = json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:10]


def _socket_wire(cq, z: float, radius_x: float, radius_y: float):
    return cq.Workplane("XY").workplane(offset=z).ellipse(radius_x, radius_y).val()


def _build_socket_shape(
    cq,
    width: float,
    depth: float,
    height: float,
    wall_thickness: float,
    suspension_mode: str,
    add_relief: bool,
):
    radius_x = width / 2
    radius_y = depth / 2
    outer_profiles = [
        (0.0, radius_x * 0.96, radius_y * 0.96),
        (height * 0.18, radius_x * 0.98, radius_y * 0.98),
        (height * 0.72, radius_x, radius_y),
        (height, radius_x * 1.06, radius_y * 1.06),
    ]
    outer = cq.Solid.makeLoft(
        [_socket_wire(cq, z, rx, ry) for z, rx, ry in outer_profiles],
        ruled=False,
    )

    inner_profiles = [
        (wall_thickness, radius_x * 0.96 - wall_thickness, radius_y * 0.96 - wall_thickness),
        (height * 0.18, radius_x * 0.98 - wall_thickness, radius_y * 0.98 - wall_thickness),
        (height * 0.72, radius_x - wall_thickness, radius_y - wall_thickness),
        (height + 1, radius_x * 1.06 - wall_thickness, radius_y * 1.06 - wall_thickness),
    ]
    cavity = cq.Solid.makeLoft(
        [_socket_wire(cq, z, rx, ry) for z, rx, ry in inner_profiles],
        ruled=False,
    )
    shape = outer.cut(cavity)

    if suspension_mode == "Pin-Lock":
        boss = cq.Solid.makeCylinder(
            18.0, 18.0, cq.Vector(0, 0, -18.0), cq.Vector(0, 0, 1)
        )
        shape = shape.fuse(boss)
    else:
        valve_radius = 4.0
        valve_z = height * 0.14
        valve = cq.Solid.makeCylinder(
            valve_radius,
            depth * 1.2,
            cq.Vector(0, -radius_y * 0.6 - depth * 0.3, valve_z),
            cq.Vector(0, 1, 0),
        )
        shape = shape.cut(valve)

    if add_relief:
        fibular_bulge = cq.Solid.makeSphere(
            19.0, cq.Vector(radius_x - wall_thickness * 0.7, 0, height * 0.72)
        )
        tibial_bulge = cq.Solid.makeSphere(
            17.0, cq.Vector(0, -radius_y + wall_thickness * 0.7, height * 0.62)
        )
        shape = shape.fuse(fibular_bulge).fuse(tibial_bulge)

    return shape


def _read_stl_triangles(path: Path) -> np.ndarray:
    """Return STL facets as an (n, 3, 3) float array for Plotly."""
    data = path.read_bytes()
    if len(data) >= 84:
        facet_count = struct.unpack_from("<I", data, 80)[0]
        if 84 + facet_count * 50 == len(data):
            facets = np.empty((facet_count, 3, 3), dtype=np.float32)
            for facet_index in range(facet_count):
                offset = 84 + facet_index * 50 + 12
                values = struct.unpack_from("<9f", data, offset)
                facets[facet_index] = np.asarray(values, dtype=np.float32).reshape(3, 3)
            return facets

    vertices = []
    for line in data.decode("ascii").splitlines():
        fields = line.strip().split()
        if fields and fields[0].lower() == "vertex" and len(fields) == 4:
            vertices.append([float(value) for value in fields[1:]])
    if not vertices or len(vertices) % 3:
        raise ValueError(f"STL file has invalid or incomplete facet data: {path}")
    return np.asarray(vertices, dtype=np.float32).reshape(-1, 3, 3)


def mesh_for_plotly(stl_path: Path) -> dict:
    """Read an STL mesh into arrays accepted by ``plotly.graph_objects.Mesh3d``."""
    facets = _read_stl_triangles(stl_path)
    vertices = facets.reshape(-1, 3)
    return {
        "x": vertices[:, 0],
        "y": vertices[:, 1],
        "z": vertices[:, 2],
        "i": np.arange(0, len(vertices), 3),
        "j": np.arange(1, len(vertices), 3),
        "k": np.arange(2, len(vertices), 3),
    }


def _safety_estimate(body_weight_kg: float, k_level: str, wall_thickness_mm: float, width_mm: float, depth_mm: float) -> dict:
    load_factor = K_LEVEL_LOAD_FACTORS[k_level]
    estimated_load_n = body_weight_kg * 9.81 * load_factor
    mean_radius_x = width_mm / 2 - wall_thickness_mm / 2
    mean_radius_y = depth_mm / 2 - wall_thickness_mm / 2
    perimeter_mm = math.pi * (
        3 * (mean_radius_x + mean_radius_y)
        - math.sqrt((3 * mean_radius_x + mean_radius_y) * (mean_radius_x + 3 * mean_radius_y))
    )
    effective_area_mm2 = perimeter_mm * wall_thickness_mm
    estimated_stress_mpa = estimated_load_n / effective_area_mm2
    safety_factor = ASSUMED_MATERIAL_STRENGTH_MPA / estimated_stress_mpa
    return {
        "load_factor": load_factor,
        "estimated_load_n": estimated_load_n,
        "estimated_stress_mpa": estimated_stress_mpa,
        "assumed_material_strength_mpa": ASSUMED_MATERIAL_STRENGTH_MPA,
        "safety_factor": safety_factor,
        "effective_area_mm2": effective_area_mm2,
        "method": "Illustrative axial-only estimate; omits bending, fatigue, socket fit, defects, and material/process variability.",
    }


def generate_model(
    export_dir: Path,
    k_level: str,
    residual_length_cm: float,
    amputation_level: str,
    body_weight_kg: float,
    suspension_type: str,
    add_relief: bool = False,
) -> dict:
    """Create a hollow socket concept and return geometry and sizing metadata."""
    if k_level not in K_LEVEL_LOAD_FACTORS:
        raise ValueError(f"Unsupported K-Level: {k_level}")
    if body_weight_kg <= 0 or residual_length_cm < 0:
        raise ValueError("Body weight must be positive and residual length cannot be negative.")
    normalized_suspension = suspension_type.lower()
    if "pin" in normalized_suspension or "lock" in normalized_suspension:
        suspension_mode = "Pin-Lock"
    elif "vacuum" in normalized_suspension or "suction" in normalized_suspension:
        suspension_mode = "Suction/Vacuum"
    else:
        raise ValueError(f"Unsupported suspension type for socket geometry: {suspension_type}")

    export_dir.mkdir(parents=True, exist_ok=True)
    index = int(k_level[-1])
    width = 90 + residual_length_cm * 1.5
    depth = 70 + index * 4
    height = 160 + residual_length_cm * 8
    if amputation_level == "Transtibial":
        height *= 0.65
    load_factor = K_LEVEL_LOAD_FACTORS[k_level]
    load_proxy_kg = body_weight_kg * load_factor
    wall_thickness = max(4.0, min(7.0, 4.0 + 0.012 * (load_proxy_kg - 140.0)))

    base_name = (
        f"socket_{k_level.lower()}_{suspension_mode.lower().replace('/', '_')}_"
        f"{_design_suffix({'residual_length_cm': residual_length_cm, 'amputation_level': amputation_level, 'body_weight_kg': body_weight_kg, 'relief': add_relief})}"
    )
    stl_path = export_dir / f"{base_name}.stl"
    step_path = export_dir / f"{base_name}.step"
    import cadquery as cq

    shape = _build_socket_shape(
        cq,
        width,
        depth,
        height,
        wall_thickness,
        suspension_mode,
        add_relief,
    )
    cq.exporters.export(shape, str(stl_path))
    cq.exporters.export(shape, str(step_path))

    structural_estimate = _safety_estimate(
        body_weight_kg, k_level, wall_thickness, width, depth
    )
    return {
        "stl_path": stl_path,
        "step_path": step_path,
        "dimensions": {
            "width_mm": round(width, 1),
            "depth_mm": round(depth, 1),
            "height_mm": round(height, 1),
        },
        "wall_thickness_mm": round(wall_thickness, 2),
        "load_proxy_kg": round(load_proxy_kg, 1),
        "suspension_mode": suspension_mode,
        "relief_enabled": add_relief,
        "structural_estimate": structural_estimate,
        "generator": "CadQuery",
        "disclaimer": (
            "Illustrative concept geometry only; not patient-specific, structurally validated, "
            "or suitable for clinical use or manufacturing."
        ),
    }


def _device_socket(cq, length_mm: float, inner_radius_mm: float, wall_mm: float):
    outer = cq.Solid.makeCylinder(
        inner_radius_mm + wall_mm, length_mm, cq.Vector(0, 0, 0)
    )
    cavity = cq.Solid.makeCylinder(
        inner_radius_mm, max(1.0, length_mm - 12), cq.Vector(0, 0, 0)
    )
    shell = outer.cut(cavity)
    wrist_mount = cq.Solid.makeCylinder(
        inner_radius_mm + wall_mm + 5, 10, cq.Vector(0, 0, length_mm - 10)
    )
    mount_opening = cq.Solid.makeCylinder(
        inner_radius_mm, 10, cq.Vector(0, 0, length_mm - 10)
    )
    return shell.fuse(wrist_mount.cut(mount_opening))


def _finger_sleeve(cq, length_mm: float, diameter_mm: float, wall_mm: float):
    outer = cq.Solid.makeCylinder(diameter_mm / 2, length_mm)
    inner = cq.Solid.makeCylinder(
        max(2, diameter_mm / 2 - wall_mm), length_mm + 1, cq.Vector(0, 0, -0.5)
    )
    return outer.cut(inner)


def _wrist_splint(cq, width_mm: float, length_mm: float, wall_mm: float, rigidity: str):
    outer_radius = width_mm / 2
    thickness = wall_mm * (1.3 if rigidity == "Rigid" else 1.0)
    outer = cq.Solid.makeCylinder(outer_radius + thickness, length_mm)
    inner = cq.Solid.makeCylinder(outer_radius, length_mm + 1, cq.Vector(0, 0, -0.5))
    shell = outer.cut(inner)
    # Open the palmar side to create a contoured C-shaped splint.
    opening = cq.Solid.makeBox(
        outer_radius + thickness + 2,
        2 * (outer_radius + thickness) + 4,
        length_mm + 2,
        cq.Vector(0, -(outer_radius + thickness) - 2, -1),
    )
    shell = shell.cut(opening)
    for z in (length_mm * 0.28, length_mm * 0.72):
        strap_slot = cq.Solid.makeBox(
            thickness + 2, 8, 4, cq.Vector(outer_radius - 1, -4, z - 2)
        )
        shell = shell.cut(strap_slot)
    return shell


def _afo_shell(cq, foot_length_mm: float, ankle_height_mm: float, width_mm: float, wall_mm: float, rigidity: str):
    wall = wall_mm * (1.25 if rigidity == "Rigid" else 1.0)
    footplate = cq.Solid.makeBox(
        width_mm, foot_length_mm, wall, cq.Vector(-width_mm / 2, 0, 0)
    )
    upright_outer = cq.Solid.makeBox(
        width_mm, wall, ankle_height_mm, cq.Vector(-width_mm / 2, 0, 0)
    )
    upright_inner = cq.Solid.makeBox(
        width_mm - 2 * wall,
        wall + 2,
        ankle_height_mm - wall,
        cq.Vector(-width_mm / 2 + wall, -1, wall),
    )
    upright_shell = upright_outer.cut(upright_inner)
    return footplate.fuse(upright_shell)


def _femoral_stem(cq, canal_diameter_mm: float, stem_length_mm: float):
    radius = canal_diameter_mm / 2
    sections = [
        (0, radius * 0.45),
        (stem_length_mm * 0.2, radius * 0.72),
        (stem_length_mm * 0.72, radius),
        (stem_length_mm, radius * 0.86),
    ]
    wires = [
        cq.Workplane("XY").workplane(offset=z).ellipse(r, r * 0.72).val()
        for z, r in sections
    ]
    stem = cq.Solid.makeLoft(wires, ruled=False)
    neck = cq.Solid.makeCylinder(radius * 0.4, 24, cq.Vector(0, 0, stem_length_mm))
    head = cq.Solid.makeSphere(radius * 0.62, cq.Vector(0, 0, stem_length_mm + 24))
    return stem.fuse(neck).fuse(head)


def _cranial_plate(cq, defect_width_mm: float, defect_length_mm: float, thickness_mm: float, screw_count: int):
    radius_x = defect_width_mm / 2
    radius_y = defect_length_mm / 2
    profiles = [
        (-thickness_mm / 2, radius_x * 0.94, radius_y * 0.94),
        (0, radius_x, radius_y),
        (thickness_mm / 2, radius_x * 0.94, radius_y * 0.94),
    ]
    wires = [
        cq.Workplane("XY").workplane(offset=z).ellipse(rx, ry).val()
        for z, rx, ry in profiles
    ]
    plate = cq.Solid.makeLoft(wires, ruled=False)
    hole_radius = min(2.0, thickness_mm * 0.3)
    for index in range(screw_count):
        angle = 2 * math.pi * index / screw_count
        x = radius_x * 0.78 * math.cos(angle)
        y = radius_y * 0.78 * math.sin(angle)
        hole = cq.Solid.makeCylinder(
            hole_radius, thickness_mm + 4, cq.Vector(x, y, -thickness_mm - 2)
        )
        plate = plate.cut(hole)
    return plate


def _device_safety_estimate(
    domain: str,
    device_type: str,
    activity_demand: str,
    rigidity: str,
    material: str,
    parameters: dict,
) -> dict:
    demand_factor = {"Low": 1.0, "Moderate": 1.5, "High": 2.2}.get(activity_demand, 1.0)
    if "Orthopedic Implant" in domain:
        demand_factor = {"Low": 1.0, "Moderate": 1.4, "High": 2.0}.get(activity_demand, 1.0)
    if "rigid" in rigidity.lower():
        demand_factor *= 1.15
    assumed_strength_mpa = {
        "Ti-6Al-4V": 800.0,
        "PEEK": 90.0,
        "Polypropylene": 25.0,
        "Thermoplastic": 25.0,
        "Carbon fiber composite": 250.0,
    }.get(material, 30.0)
    if domain == "Upper-Limb Prosthetics":
        nominal_load_n = 120.0 if device_type == "Transradial / Below-Elbow" else 80.0
        if device_type == "Transradial / Below-Elbow":
            assumed_area_mm2 = (
                math.pi * float(parameters["forearm_diameter_mm"])
                * float(parameters["wall_thickness_mm"])
            )
        else:
            assumed_area_mm2 = (
                math.pi * float(parameters["finger_diameter_mm"])
                * float(parameters["wall_thickness_mm"])
            )
    elif domain == "Orthotics / Braces":
        if device_type == "Wrist-Hand Orthosis":
            nominal_load_n = 150.0
            assumed_area_mm2 = (
                float(parameters["wrist_circumference_mm"])
                * float(parameters["wall_thickness_mm"])
            )
        else:
            nominal_load_n = 1000.0
            assumed_area_mm2 = (
                2 * float(parameters["limb_width_mm"])
                * float(parameters["wall_thickness_mm"])
            )
    elif device_type == "Total Hip Femoral Stem":
        nominal_load_n = 2400.0
        canal_radius = float(parameters["canal_diameter_mm"]) / 2
        assumed_area_mm2 = math.pi * canal_radius**2
    else:
        nominal_load_n = 150.0
        perimeter = math.pi * (
            float(parameters["defect_width_mm"]) + float(parameters["defect_length_mm"])
        )
        assumed_area_mm2 = perimeter * float(parameters["plate_thickness_mm"])
    estimated_load_n = nominal_load_n * demand_factor
    estimated_stress_mpa = estimated_load_n / assumed_area_mm2
    return {
        "estimated_load_n": estimated_load_n,
        "estimated_stress_mpa": estimated_stress_mpa,
        "assumed_material_strength_mpa": assumed_strength_mpa,
        "safety_factor": assumed_strength_mpa / estimated_stress_mpa,
        "effective_area_mm2": assumed_area_mm2,
        "method": (
            f"Illustrative {nominal_load_n:.0f} N {device_type} nominal load × "
            f"{demand_factor:.2f} activity/rigidity factor divided by a simplified "
            f"{assumed_area_mm2:.1f} mm² section proxy. Not a design allowable or validated "
            "structural analysis; excludes bending, fatigue, fit, defects, and process variability."
        ),
    }


def generate_device_model(
    export_dir: Path,
    domain: str,
    device_type: str,
    parameters: dict,
) -> dict:
    """Route non-lower-limb device concepts to their domain-specific builders."""
    builders = {
        ("Upper-Limb Prosthetics", "Transradial / Below-Elbow"): _device_socket,
        ("Upper-Limb Prosthetics", "Partial Finger"): _finger_sleeve,
        ("Orthotics / Braces", "Wrist-Hand Orthosis"): _wrist_splint,
        ("Orthotics / Braces", "Ankle-Foot Orthosis"): _afo_shell,
        ("Internal Orthopedic Implants", "Total Hip Femoral Stem"): _femoral_stem,
        ("Internal Orthopedic Implants", "Cranial Plate"): _cranial_plate,
    }
    key = (domain, device_type)
    if key not in builders:
        raise ValueError(f"Unsupported device for anatomical domain: {domain} / {device_type}")
    export_dir.mkdir(parents=True, exist_ok=True)
    safe_name = device_type.lower().replace(" / ", "_").replace(" ", "_").replace("-", "_")
    safe_name = f"{safe_name}_{_design_suffix(parameters)}"
    stl_path = export_dir / f"{safe_name}.stl"
    step_path = export_dir / f"{safe_name}.step"
    import cadquery as cq

    if device_type == "Transradial / Below-Elbow":
        shape = _device_socket(
            cq,
            float(parameters["forearm_length_mm"]),
            float(parameters["forearm_diameter_mm"]) / 2,
            float(parameters["wall_thickness_mm"]),
        )
    elif device_type == "Partial Finger":
        shape = _finger_sleeve(
            cq,
            float(parameters["finger_length_mm"]),
            float(parameters["finger_diameter_mm"]),
            float(parameters["wall_thickness_mm"]),
        )
    elif device_type == "Wrist-Hand Orthosis":
        shape = _wrist_splint(
            cq,
            float(parameters["wrist_circumference_mm"]) / math.pi,
            float(parameters["limb_length_mm"]),
            float(parameters["wall_thickness_mm"]),
            parameters["rigidity"],
        )
    elif device_type == "Ankle-Foot Orthosis":
        shape = _afo_shell(
            cq,
            float(parameters["foot_length_mm"]),
            float(parameters["ankle_height_mm"]),
            float(parameters["limb_width_mm"]),
            float(parameters["wall_thickness_mm"]),
            parameters["rigidity"],
        )
    elif device_type == "Total Hip Femoral Stem":
        shape = _femoral_stem(
            cq,
            float(parameters["canal_diameter_mm"]),
            float(parameters["stem_length_mm"]),
        )
    else:
        shape = _cranial_plate(
            cq,
            float(parameters["defect_width_mm"]),
            float(parameters["defect_length_mm"]),
            float(parameters["plate_thickness_mm"]),
            int(parameters["screw_count"]),
        )

    cq.exporters.export(shape, str(stl_path))
    cq.exporters.export(shape, str(step_path))
    bb = shape.BoundingBox()
    dimensions = {
        "width_mm": round(bb.xlen, 1),
        "depth_mm": round(bb.ylen, 1),
        "height_mm": round(bb.zlen, 1),
    }
    estimate = _device_safety_estimate(
        domain,
        device_type,
        parameters.get("activity_demand", "Moderate"),
        parameters.get("rigidity", ""),
        parameters.get("material", "Thermoplastic"),
        parameters,
    )
    return {
        "stl_path": stl_path,
        "step_path": step_path,
        "dimensions": dimensions,
        "generator": "CadQuery",
        "structural_estimate": estimate,
        "disclaimer": (
            "Illustrative concept geometry only; not patient-specific, clinically validated, "
            "structurally qualified, or suitable for implantation, prescription, or manufacturing."
        ),
    }
