# SPDX-FileCopyrightText: 2024-2025 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Import a 3D Gaussian Splatting checkpoint (.ply) as a PointCloud object.
#
# The standard 3DGS checkpoint stores, per point:
#     x y z nx ny nz f_dc_0..2 f_rest_0..44 opacity scale_0..2 rot_0..3
# all as little-endian float32 in a binary body. The header is parsed
# generically (property order is recorded), then the body is read in one shot
# with a numpy structured dtype. Missing f_rest (SH degree 0 files) and extra
# unknown properties are both tolerated.
#
# Imported values are converted to the engine's attribute contract:
#     gs_rot     QUATERNION   normalize((rot_0, rot_1, rot_2, rot_3))  (w,x,y,z)
#     gs_scale   FLOAT_VECTOR exp(scale_raw)          (linear scale)
#     gs_opacity FLOAT        sigmoid(opacity_raw)    (0..1)
#     gs_sh0     FLOAT_VECTOR (f_dc_0, f_dc_1, f_dc_2)  raw DC SH
#     gs_sh1..15 FLOAT_VECTOR raw higher-order SH (only those present/kept)

import bpy
from bpy.types import Operator
from bpy.props import (
    StringProperty,
    EnumProperty,
)
from bpy_extras.io_utils import ImportHelper

# numpy is bundled with Blender.
import numpy as np


# PLY scalar type -> numpy little-endian dtype string.
_PLY_TYPE_TO_NP = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "<i2", "int16": "<i2",
    "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4",
    "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4",
    "double": "<f8", "float64": "<f8",
}

# Number of SH "rest" coefficients (per colour channel) kept per degree.
# deg0 keeps none; every added band contributes 2*l+1 coefficients.
_SH_REST_PER_DEGREE = {0: 0, 1: 3, 2: 8, 3: 15}


def _parse_ply_header(f):
    """Read an ASCII PLY header from binary stream *f* (positioned at start).

    Returns (vertex_count, property_names) and leaves *f* positioned at the
    first byte of the binary body. Raises ValueError on anything unexpected.
    """
    magic = f.readline().strip()
    if magic != b"ply":
        raise ValueError("Not a PLY file (missing 'ply' magic)")

    fmt = f.readline().strip()
    if fmt != b"format binary_little_endian 1.0":
        raise ValueError(
            "Unsupported PLY format {!r}; expected "
            "'binary_little_endian 1.0'".format(fmt.decode("ascii", "replace")))

    vertex_count = None
    prop_names = []
    prop_types = []
    in_vertex_element = False

    while True:
        line = f.readline()
        if not line:
            raise ValueError("Unexpected end of PLY header")
        line = line.strip()
        if line == b"end_header":
            break

        tokens = line.split()
        if not tokens:
            continue
        keyword = tokens[0]

        if keyword == b"comment":
            continue
        if keyword == b"element":
            name = tokens[1]
            in_vertex_element = (name == b"vertex")
            if in_vertex_element:
                vertex_count = int(tokens[2])
            continue
        if keyword == b"property" and in_vertex_element:
            # property <type> <name> ; list properties are not expected here.
            ptype = tokens[1].decode("ascii")
            if ptype == "list":
                raise ValueError("List properties are not supported for vertices")
            if ptype not in _PLY_TYPE_TO_NP:
                raise ValueError("Unknown PLY property type: {}".format(ptype))
            prop_types.append(_PLY_TYPE_TO_NP[ptype])
            prop_names.append(tokens[2].decode("ascii"))

    if vertex_count is None:
        raise ValueError("PLY header has no 'element vertex'")
    if not prop_names:
        raise ValueError("PLY vertex element has no properties")

    return vertex_count, prop_names, prop_types


def _load_gaussian_ply(filepath):
    """Parse a 3DGS .ply, returning a dict of numpy arrays keyed by field name."""
    with open(filepath, "rb") as f:
        vertex_count, names, types = _parse_ply_header(f)
        dtype = np.dtype(list(zip(names, types)))
        data = np.fromfile(f, dtype=dtype, count=vertex_count)

    if data.shape[0] != vertex_count:
        raise ValueError(
            "PLY body truncated: expected {} vertices, read {}".format(
                vertex_count, data.shape[0]))

    fields = set(names)
    for required in ("x", "y", "z",
                     "f_dc_0", "f_dc_1", "f_dc_2",
                     "opacity",
                     "scale_0", "scale_1", "scale_2",
                     "rot_0", "rot_1", "rot_2", "rot_3"):
        if required not in fields:
            raise ValueError("PLY is missing required property: {}".format(required))

    def stack(*keys):
        return np.stack([data[k].astype(np.float32) for k in keys], axis=-1)

    result = {
        "position": stack("x", "y", "z"),
        "f_dc": stack("f_dc_0", "f_dc_1", "f_dc_2"),
        "opacity": data["opacity"].astype(np.float32),
        "scale": stack("scale_0", "scale_1", "scale_2"),
        "rot": stack("rot_0", "rot_1", "rot_2", "rot_3"),
    }

    # Collect the contiguous run of f_rest_0..f_rest_{m-1} that is present.
    n_rest = 0
    while "f_rest_{}".format(n_rest) in fields:
        n_rest += 1
    if n_rest:
        result["f_rest"] = stack(*["f_rest_{}".format(i) for i in range(n_rest)])
    else:
        result["f_rest"] = np.zeros((vertex_count, 0), dtype=np.float32)

    return result


class IMPORT_SCENE_OT_gaussian_splat(Operator, ImportHelper):
    """Import a 3D Gaussian Splatting checkpoint (.ply) as a point cloud"""
    bl_idname = "import_scene.gaussian_splat"
    bl_label = "Import Gaussian Splat"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".ply"

    filter_glob: StringProperty(
        default="*.ply",
        options={'HIDDEN'},
    )

    sh_degree: EnumProperty(
        name="SH Degree",
        description="Highest spherical-harmonic band to import (higher retains "
                    "more view-dependent colour but uses more memory)",
        items=(
            ('0', "0 (Diffuse)", "Import only the DC term (flat colour)"),
            ('1', "1", "Import up to SH band 1"),
            ('2', "2", "Import up to SH band 2"),
            ('3', "3 (Full)", "Import all spherical-harmonic bands"),
        ),
        default='3',
    )

    axis_convention: EnumProperty(
        name="Axis Convention",
        description="Coordinate system of the source file",
        items=(
            ('NONE', "None", "Import coordinates as-is (no object rotation)"),
            ('COLMAP', "COLMAP / 3DGS (Y-down)",
             "Rotate the object so a COLMAP/3DGS scene (X right, Y down, "
             "Z forward) stands upright in Blender"),
        ),
        default='COLMAP',
    )

    def execute(self, context):
        import math

        try:
            fields = _load_gaussian_ply(self.filepath)
        except (ValueError, OSError) as ex:
            self.report({'ERROR'}, "Failed to import Gaussian Splat: {}".format(ex))
            return {'CANCELLED'}

        count = fields["position"].shape[0]
        if count == 0:
            self.report({'ERROR'}, "Gaussian Splat file contains no points")
            return {'CANCELLED'}

        name = bpy.path.display_name_from_filepath(self.filepath)

        pc = bpy.data.pointclouds.new(name)
        pc.resize(count)

        # This bool is added by the DNA/RNA agent in parallel; it resolves at
        # runtime after integration.
        pc.use_gaussian_splats = True

        # --- position (built-in float3 attribute) ---
        pos = np.ascontiguousarray(fields["position"], dtype=np.float32)
        pc.attributes["position"].data.foreach_set("vector", pos.ravel())

        # --- gs_rot : QUATERNION (w,x,y,z), normalized ---
        rot = np.ascontiguousarray(fields["rot"], dtype=np.float32)
        norm = np.linalg.norm(rot, axis=1, keepdims=True)
        norm[norm == 0.0] = 1.0
        rot = rot / norm
        attr = pc.attributes.new("gs_rot", 'QUATERNION', 'POINT')
        attr.data.foreach_set("value", np.ascontiguousarray(rot).ravel())

        # --- gs_scale : FLOAT_VECTOR, linear scale (exp of stored log-scale) ---
        scale = np.exp(fields["scale"]).astype(np.float32)
        attr = pc.attributes.new("gs_scale", 'FLOAT_VECTOR', 'POINT')
        attr.data.foreach_set("vector", np.ascontiguousarray(scale).ravel())

        # --- gs_opacity : FLOAT in 0..1 (sigmoid of stored logit) ---
        opacity = (1.0 / (1.0 + np.exp(-fields["opacity"]))).astype(np.float32)
        attr = pc.attributes.new("gs_opacity", 'FLOAT', 'POINT')
        attr.data.foreach_set("value", np.ascontiguousarray(opacity).ravel())

        # --- gs_sh0 : FLOAT_VECTOR, raw DC SH coefficient ---
        sh0 = np.ascontiguousarray(fields["f_dc"], dtype=np.float32)
        attr = pc.attributes.new("gs_sh0", 'FLOAT_VECTOR', 'POINT')
        attr.data.foreach_set("vector", sh0.ravel())

        # --- gs_sh1..gs_sh15 : raw higher-order SH coefficients ---
        #
        # f_rest is channel-major planar: [15 R coeffs][15 G coeffs][15 B coeffs].
        # So gs_sh{k} (k = 1..15) for colour channel c is:
        #     f_rest[:, c * rest_per_channel + (k - 1)]
        # Getting this wrong transposes the colour channels.
        f_rest = fields["f_rest"]
        rest_total = f_rest.shape[1]
        rest_per_channel = rest_total // 3  # 15 for a full deg-3 file, 0 for deg-0

        kept_bands = _SH_REST_PER_DEGREE[int(self.sh_degree)]
        n_sh = min(kept_bands, rest_per_channel)

        for k in range(1, n_sh + 1):
            j = k - 1
            sh = np.empty((count, 3), dtype=np.float32)
            for c in range(3):
                sh[:, c] = f_rest[:, c * rest_per_channel + j]
            attr = pc.attributes.new("gs_sh{}".format(k), 'FLOAT_VECTOR', 'POINT')
            attr.data.foreach_set("vector", np.ascontiguousarray(sh).ravel())

        # --- create object, apply object-level axis transform ---
        obj = bpy.data.objects.new(name, pc)

        if self.axis_convention == 'COLMAP':
            # Map COLMAP/3DGS (X right, Y down, Z forward) onto Blender
            # (X right, Y forward, Z up) with an OBJECT-level rotation; the
            # engine bakes the object matrix at sync time, so nothing is baked
            # into the attribute data.
            #
            # Required basis mapping (columns of R):
            #     X_colmap (right)   -> ( 1,  0,  0)  X_blender  (right)
            #     Y_colmap (down)    -> ( 0,  0, -1) -Z_blender  (down)
            #     Z_colmap (forward) -> ( 0,  1,  0)  Y_blender  (forward)
            # giving
            #     R = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
            # which is exactly Rx(-90 deg): Rx(-90) sends Y -> -Z and Z -> Y.
            obj.rotation_euler = (math.radians(-90.0), 0.0, 0.0)

        collection = context.collection
        collection.objects.link(obj)

        # Select + make active.
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj

        self.report({'INFO'}, "Imported {} Gaussian splats".format(count))
        return {'FINISHED'}


classes = (
    IMPORT_SCENE_OT_gaussian_splat,
)


def register():
    # The File > Import menu entry lives in bl_ui/space_topbar.py
    # (TOPBAR_MT_file_import), like the other core importers: bl_operators
    # registers before bl_ui, so the menu type does not exist yet here.
    pass


def unregister():
    pass
