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
    BoolProperty,
    FloatProperty,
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

# Name of the shared Geometry Nodes cleanup group (see ensure_gs_cleanup_node_group).
_CLEANUP_GROUP_NAME = "GS Cleanup"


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


def _enabled_socket(sockets, name):
    """Return the first *enabled* socket named *name*.

    Nodes like Named Attribute / Compare carry several same-named sockets (one
    per data type); only the one matching the node's data_type is enabled.
    """
    for socket in sockets:
        if socket.name == name and socket.enabled:
            return socket
    return sockets[name]


def ensure_gs_cleanup_node_group():
    """Return (creating if needed) the shared "GS Cleanup" Geometry Nodes group.

    The group removes obvious splat garbage non-destructively: points whose
    largest scale component exceeds a threshold (blown-up "spike" splats) or,
    optionally, whose opacity is below a threshold (near-invisible noise). Both
    thresholds are exposed as modifier inputs so the user can tune them after
    import; Min Opacity defaults to 0.0 (that branch disabled).

    Delete Geometry preserves the remaining points' attributes, so the engine's
    gs_* reads are unaffected -- it consumes the modifier-evaluated pointcloud.
    """
    existing = bpy.data.node_groups.get(_CLEANUP_GROUP_NAME)
    if existing is not None and existing.bl_idname == 'GeometryNodeTree':
        return existing

    group = bpy.data.node_groups.new(_CLEANUP_GROUP_NAME, 'GeometryNodeTree')
    group.is_modifier = True

    iface = group.interface
    iface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    iface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')

    s_max_scale = iface.new_socket("Max Scale", in_out='INPUT', socket_type='NodeSocketFloat')
    s_max_scale.default_value = 0.3
    s_max_scale.min_value = 0.0

    s_min_op = iface.new_socket("Min Opacity", in_out='INPUT', socket_type='NodeSocketFloat')
    s_min_op.default_value = 0.0
    s_min_op.min_value = 0.0
    s_min_op.max_value = 1.0

    nodes = group.nodes
    links = group.links

    n_in = nodes.new('NodeGroupInput')
    n_in.location = (-600, 0)
    n_out = nodes.new('NodeGroupOutput')
    n_out.location = (600, 0)

    # Low opacity -> delete.  opacity < Min Opacity
    n_op = nodes.new('GeometryNodeInputNamedAttribute')
    n_op.data_type = 'FLOAT'
    n_op.inputs["Name"].default_value = "gs_opacity"
    n_op.location = (-400, 200)

    n_op_cmp = nodes.new('FunctionNodeCompare')
    n_op_cmp.data_type = 'FLOAT'
    n_op_cmp.operation = 'LESS_THAN'
    n_op_cmp.location = (-150, 200)
    links.new(_enabled_socket(n_op.outputs, "Attribute"), _enabled_socket(n_op_cmp.inputs, "A"))
    links.new(n_in.outputs["Min Opacity"], _enabled_socket(n_op_cmp.inputs, "B"))

    # Oversized splat -> delete.  max(scale.xyz) > Max Scale
    n_scale = nodes.new('GeometryNodeInputNamedAttribute')
    n_scale.data_type = 'FLOAT_VECTOR'
    n_scale.inputs["Name"].default_value = "gs_scale"
    n_scale.location = (-400, -150)

    n_sep = nodes.new('ShaderNodeSeparateXYZ')
    n_sep.location = (-250, -150)
    links.new(_enabled_socket(n_scale.outputs, "Attribute"), n_sep.inputs["Vector"])

    n_max_xy = nodes.new('ShaderNodeMath')
    n_max_xy.operation = 'MAXIMUM'
    n_max_xy.location = (-100, -150)
    links.new(n_sep.outputs["X"], n_max_xy.inputs[0])
    links.new(n_sep.outputs["Y"], n_max_xy.inputs[1])

    n_max_xyz = nodes.new('ShaderNodeMath')
    n_max_xyz.operation = 'MAXIMUM'
    n_max_xyz.location = (50, -150)
    links.new(n_max_xy.outputs["Value"], n_max_xyz.inputs[0])
    links.new(n_sep.outputs["Z"], n_max_xyz.inputs[1])

    n_scale_cmp = nodes.new('FunctionNodeCompare')
    n_scale_cmp.data_type = 'FLOAT'
    n_scale_cmp.operation = 'GREATER_THAN'
    n_scale_cmp.location = (200, -150)
    links.new(n_max_xyz.outputs["Value"], _enabled_socket(n_scale_cmp.inputs, "A"))
    links.new(n_in.outputs["Max Scale"], _enabled_socket(n_scale_cmp.inputs, "B"))

    # Selection = low_opacity OR oversized.
    n_or = nodes.new('FunctionNodeBooleanMath')
    n_or.operation = 'OR'
    n_or.location = (350, 50)
    links.new(n_op_cmp.outputs["Result"], n_or.inputs[0])
    links.new(n_scale_cmp.outputs["Result"], n_or.inputs[1])

    n_del = nodes.new('GeometryNodeDeleteGeometry')
    n_del.domain = 'POINT'
    n_del.location = (450, 0)
    links.new(n_in.outputs["Geometry"], n_del.inputs["Geometry"])
    links.new(n_or.outputs[0], n_del.inputs["Selection"])
    links.new(n_del.outputs["Geometry"], n_out.inputs["Geometry"])

    return group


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

    use_crop: BoolProperty(
        name="Crop to Core",
        description="Discard splats far outside the capture core (the sparse "
                    "floater shell real captures leave around the scene)",
        default=True,
    )

    crop_percentile: FloatProperty(
        name="Crop Percentile",
        description="Discard splats outside the [P, 100-P] position percentile "
                    "box per axis",
        default=1.0,
        min=0.0,
        max=10.0,
        subtype='PERCENTAGE',
    )

    add_cleanup_modifier: BoolProperty(
        name="Add Cleanup Modifier",
        description="Add a non-destructive Geometry Nodes modifier that removes "
                    "oversized and (optionally) low-opacity splats (thresholds "
                    "editable on the modifier)",
        default=False,
    )

    def execute(self, context):
        import math

        try:
            fields = _load_gaussian_ply(self.filepath)
        except (ValueError, OSError) as ex:
            self.report({'ERROR'}, "Failed to import Gaussian Splat: {}".format(ex))
            return {'CANCELLED'}

        loaded_count = fields["position"].shape[0]
        if loaded_count == 0:
            self.report({'ERROR'}, "Gaussian Splat file contains no points")
            return {'CANCELLED'}

        # Optional percentile crop: drop splats outside the per-axis
        # [P, 100 - P] position box. Real captures leave a sparse floater shell
        # far outside the capture core; this removes it without a manual bbox.
        # A margin of 5% of the core box size is added on each side so the crop
        # doesn't shave legit content sitting right at the percentile boundary.
        if self.use_crop and self.crop_percentile > 0.0:
            pos = fields["position"]
            lo = np.percentile(pos, self.crop_percentile, axis=0)
            hi = np.percentile(pos, 100.0 - self.crop_percentile, axis=0)
            margin = 0.05 * (hi - lo)
            lo = lo - margin
            hi = hi + margin
            mask = np.all((pos >= lo) & (pos <= hi), axis=1)
            if mask.any():
                fields = {key: value[mask] for key, value in fields.items()}
            else:
                self.report({'WARNING'}, "Crop removed all splats; keeping full set")

        count = fields["position"].shape[0]
        if count == 0:
            self.report({'ERROR'}, "No Gaussian splats remain after cropping")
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

        # Optional non-destructive cleanup filter modifier.
        if self.add_cleanup_modifier:
            group = ensure_gs_cleanup_node_group()
            modifier = obj.modifiers.new(name="GS Cleanup", type='NODES')
            modifier.node_group = group

        collection = context.collection
        collection.objects.link(obj)

        # Select + make active.
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj

        if count != loaded_count:
            self.report(
                {'INFO'},
                "Imported {} Gaussian splats ({} cropped)".format(
                    count, loaded_count - count),
            )
        else:
            self.report({'INFO'}, "Imported {} Gaussian splats".format(count))
        return {'FINISHED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        col = layout.column(align=True)
        col.prop(self, "sh_degree")
        col.prop(self, "axis_convention")

        layout.separator()

        col = layout.column(align=True)
        col.prop(self, "use_crop")
        sub = col.column(align=True)
        sub.active = self.use_crop
        sub.prop(self, "crop_percentile")

        layout.separator()
        layout.prop(self, "add_cleanup_modifier")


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
