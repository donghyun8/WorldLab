extends RefCounted

const Effect = preload("res://gt_effect.gd")
const GT = preload("res://gt.gdshader")
var views := {}
var cameras := {}
var effects := {}
var generation := 0
var probes := []
var depth_materials := []
var corner_view: SubViewport
var rgb_materials := []
var binary := false
var payload := PackedByteArray()
var lit := false
var audit := {}
var geometry := {}
var studio := false
var expanded := {}
var surface: ShaderMaterial
var reads := 0
var light: DirectionalLight3D
var base_light: Basis
var subject: Material
var base_color: Color
var condition := {}

# Build one unindexed surface for all three views. Keep smooth lighting normals.
func _triangles(mesh: Mesh) -> ArrayMesh:
    if expanded.has(mesh):
        return expanded[mesh]
    var original := mesh.surface_get_arrays(0)
    # Mesh.get_faces() constructs TriangleMesh, which snaps to a 0.1 mm grid.
    # Keep the original float32 render positions and index order.
    var src: PackedVector3Array = original[Mesh.ARRAY_VERTEX]
    var vertices := PackedVector3Array()
    var normals := PackedVector3Array()
    var planes := PackedFloat32Array()
    var indices = original[Mesh.ARRAY_INDEX]
    if indices == null:
        vertices = src
    else:
        vertices.resize(indices.size())
        for j in indices.size():
            vertices[j] = src[indices[j]]
    var smooth = original[Mesh.ARRAY_NORMAL]
    var colors := PackedColorArray()
    var uvs := PackedVector2Array()
    for i in range(0, vertices.size(), 3):
        var normal := (vertices[i+2] - vertices[i]).cross(vertices[i+1] - vertices[i]).normalized()
        for j in range(i, i+3):
            var k: int = j if indices == null else indices[j]
            normals.append(normal if smooth == null else smooth[k])
            if original[Mesh.ARRAY_TEX_UV] != null and original[Mesh.ARRAY_COLOR] != null:
                colors.append(original[Mesh.ARRAY_COLOR][k])
                uvs.append(original[Mesh.ARRAY_TEX_UV][k])
            planes.append(normal.x)
            planes.append(normal.y)
            planes.append(normal.z)
    var data := []
    data.resize(Mesh.ARRAY_MAX)
    data[Mesh.ARRAY_VERTEX] = vertices
    data[Mesh.ARRAY_NORMAL] = normals
    data[Mesh.ARRAY_CUSTOM0] = planes
    if colors.size():
        data[Mesh.ARRAY_COLOR] = colors
        data[Mesh.ARRAY_TEX_UV] = uvs
    var result := ArrayMesh.new()
    result.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, data, [], {},
        Mesh.ARRAY_CUSTOM_RGB_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT)
    expanded[mesh] = result
    return result


func setup(root: Node3D, nodes: Dictionary, config: Dictionary, shared = null) -> void:
    var ids: Dictionary = config.ids
    var mark_corners: bool = not config.probes.is_empty()
    binary = config.get("binary", false)
    lit = config.profile.shadows > 0
    studio = config.profile.version == "studio-v1"
    if shared != null:
        geometry = shared.geometry
        rgb_materials = shared.rgb_materials
        light = shared.light
    if studio and shared == null:
        surface = ShaderMaterial.new()
        surface.shader = preload("res://studio.gdshader")
        surface.set_shader_parameter("labels", ImageTexture.create_from_image(Image.load_from_file("res://models/labels.png")))
        root.preview.fov = 62
        root.preview.environment.background_color = Color("aedafc")
        root.preview.environment.ambient_light_energy = 0.73
        root.preview.environment.ambient_light_color = Color("fff6e7")
    if lit and shared == null:
        var sun: DirectionalLight3D = root.get_node("Sun")
        light = sun
        sun.shadow_enabled = config.profile.directional_shadows
        sun.directional_shadow_max_distance = 12.0
        sun.light_energy = 1.6
        sun.look_at(Vector3(0.5, -1, -0.7))
        if studio:
            sun.light_color = Color("ffe5bf")
            sun.light_energy = 2.5
            sun.directional_shadow_max_distance = 24.0
            sun.shadow_bias = 0.035
            sun.shadow_normal_bias = 0.65
            sun.look_at(Vector3(1,-0.405,-0.28))
    root.preview.cull_mask = 1
    var passes: Array = config.tag.modalities.duplicate()
    if mark_corners:
        passes.append("corners")
    for key in passes:
        var layer := 1 << views.size()
        var view := SubViewport.new()
        view.render_target_update_mode = SubViewport.UPDATE_DISABLED
        view.msaa_3d = Viewport.MSAA_DISABLED
        view.screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
        view.use_taa = false
        view.use_debanding = false
        view.use_hdr_2d = key in ["instance_id", "depth"]
        view.positional_shadow_atlas_size = int(config.profile.shadows)
        view.mesh_lod_threshold = 0.0
        view.use_occlusion_culling = false
        root.add_child(view)
        var camera := Camera3D.new()
        camera.keep_aspect = Camera3D.KEEP_HEIGHT
        camera.cull_mask = layer
        var env := Environment.new()
        env.background_mode = Environment.BG_COLOR
        env.background_color = Color.BLACK
        env.tonemap_mode = Environment.TONE_MAPPER_LINEAR
        env.tonemap_exposure = 1.0
        env.ssao_enabled = false
        env.ssil_enabled = false
        env.sdfgi_enabled = false
        if lit and key == "rgb":
            env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
            env.ambient_light_color = Color.WHITE
            env.ambient_light_energy = 0.42
        if studio and key == "rgb":
            env.background_color = root.preview.environment.background_color
            env.ambient_light_color = root.preview.environment.ambient_light_color
            env.ambient_light_energy = root.preview.environment.ambient_light_energy
        camera.environment = env
        if view.use_hdr_2d:
            var effect := Effect.new()
            effect.finder = config.has("play")
            effect.label = key == "instance_id"
            effects[key] = effect
            camera.compositor = Compositor.new()
            camera.compositor.compositor_effects = [effect]
        view.add_child(camera)
        camera.current = true
        views[key] = view
        cameras[key] = camera
        if key == "corners":
            corner_view = view
            _rasterize_vertices(nodes["cube"], layer)
            continue
        for id in nodes:
            var node: MeshInstance3D = nodes[id]
            if key == "rgb":
                node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
                node.mesh = _triangles(node.mesh)
                geometry[id] = [node]
                if lit and config.materials[id].size() == 2:
                    node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
                    node.material_override.roughness = config.materials[id][0]
                    node.material_override.metallic = config.materials[id][1]
                else:
                    node.material_override.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
                node.material_override.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST
                node.material_override.cull_mode = BaseMaterial3D.CULL_BACK
                if node.has_meta("asset"):
                    node.material_override = surface
                else:
                    rgb_materials.append(node.material_override)
                if config.has("condition") and config.condition.target == id:
                    subject = node.material_override.duplicate()
                    node.material_override = subject
                    if subject is StandardMaterial3D:
                        base_color = subject.albedo_color
                continue
            # Share the exact RGB surface and inherit pose from the same parent.
            var pass_node := MeshInstance3D.new()
            pass_node.mesh = node.mesh
            pass_node.layers = layer
            pass_node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
            var mat := ShaderMaterial.new()
            mat.shader = GT
            if key == "instance_id":
                mat.set_shader_parameter("label", int(ids[id]))
            else:
                depth_materials.append(mat)
            pass_node.material_override = mat
            node.add_child(pass_node)
            geometry[id].append(pass_node)


# Diagnostic point rasterization, using actual BoxMesh vertices, never expected UVs.
func _rasterize_vertices(cube: MeshInstance3D, layer: int) -> void:
    var surface := []
    surface.resize(Mesh.ARRAY_MAX)
    surface[Mesh.ARRAY_VERTEX] = cube.mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
    var points := ArrayMesh.new()
    points.add_surface_from_arrays(Mesh.PRIMITIVE_POINTS, surface)
    var node := MeshInstance3D.new()
    node.mesh = points
    node.layers = layer
    node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
    var mat := StandardMaterial3D.new()
    mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    mat.use_point_size = true
    mat.point_size = 1.0
    node.material_override = mat
    cube.add_child(node)


func request(config: Dictionary, pose: Transform3D) -> void:
    if config.has("condition"):
        if condition.is_empty():
            base_light = light.basis
        elif condition.has("sun_yaw_rad"):
            light.basis = base_light
        var env: Dictionary = config.condition
        light.light_energy = env.sun
        var tint := float(env.tint)
        if subject is ShaderMaterial:
            subject.set_shader_parameter("warmth",tint)
            tint = subject.get_shader_parameter("warmth")
        else:
            subject.albedo_color = base_color * Color(1,tint,tint)
            tint = subject.albedo_color.g/base_color.g
        condition = {"sun":light.light_energy,"tint":tint,"target":env.target}
        if env.has("sun_yaw_rad"):
            light.basis = base_light.rotated(Vector3.UP, env.sun_yaw_rad)
            condition.sun_yaw_rad = base_light.z.slide(Vector3.UP).signed_angle_to(light.basis.z.slide(Vector3.UP),Vector3.UP)
    generation += 1
    probes = config.probes
    audit = {}
    if config.get("audit", false):
        for id in geometry:
            var nodes: Array = geometry[id]
            var src: MeshInstance3D = nodes[0]
            for child in nodes:
                if child.mesh != src.mesh or child.global_transform != src.global_transform:
                    push_error("view geometry mismatch")
                    return
            var vertices: PackedVector3Array = src.mesh.surface_get_arrays(0)[Mesh.ARRAY_VERTEX]
            audit[id] = Marshalls.raw_to_base64(vertices.to_byte_array())
    var c: Array = config.rays
    for mat in depth_materials:
        mat.set_shader_parameter("rays", Basis(Vector3(c[0][0],c[0][1],c[0][2]),
            Vector3(c[1][0],c[1][1],c[1][2]), Vector3(c[2][0],c[2][1],c[2][2])))
    for key in views:
        var view: SubViewport = views[key]
        var camera: Camera3D = cameras[key]
        view.size = Vector2i(config.width, config.height)
        camera.global_transform = pose
        camera.set_perspective(rad_to_deg(config.fov_y_rad), config.near_m, config.far_m)
        view.render_target_update_mode = SubViewport.UPDATE_ONCE


func readback(tag: Dictionary) -> Dictionary:
    for mat in rgb_materials:
        if mat.cull_mode != BaseMaterial3D.CULL_BACK or mat.texture_filter != BaseMaterial3D.TEXTURE_FILTER_NEAREST or (not lit and mat.shading_mode != BaseMaterial3D.SHADING_MODE_UNSHADED):
            push_error("RGB material profile changed")
            return {}
    for effect in effects.values():
        if effect.completed != generation:
            return {}
    var rd := RenderingServer.get_rendering_device()
    var casters := 0
    for group in geometry.values():
        if group[0].cast_shadow == GeometryInstance3D.SHADOW_CASTING_SETTING_ON:
            casters += 1
    var result := {"casters": casters, "method": RenderingServer.get_current_rendering_method(),
        "driver": RenderingServer.get_current_rendering_driver_name(),
        "pid": OS.get_process_id(), "passes": {}, "projections": []}
    if not condition.is_empty():
        result.condition = condition
    result.read_us = 0
    for key in views:
        var view: SubViewport = views[key]
        var cam: Camera3D = cameras[key]
        if key == "corners":
            result.corner_png = Marshalls.raw_to_base64(corner_view.get_texture().get_image().save_png_to_buffer())
            continue
        if cam.global_transform != cameras.rgb.global_transform or cam.cull_mask != (1 << views.keys().find(key)):
            push_error("inconsistent view")
            return {}
        var env := cam.environment
        var bytes: PackedByteArray
        var formats: Dictionary
        reads += 1
        var read_start := Time.get_ticks_usec()
        if key == "rgb":
            var tex := view.get_texture()
            var rid := RenderingServer.texture_get_rd_texture(tex.get_rid(), false)
            var img := tex.get_image()
            formats = {"target": rd.texture_get_format(rid).format, "image": img.get_format()}
            bytes = img.get_data()
            for p in probes:
                var uv := cam.unproject_position(Vector3(p[0], p[1], p[2]))
                result.projections.append([uv.x, uv.y])
        else:
            var effect = effects[key]
            bytes = rd.texture_get_data(effect.output, 0)
            formats = effect.formats
        result.read_us += Time.get_ticks_usec()-read_start
        result.passes[key] = {"tag": tag, "formats": formats, "bytes": bytes.size(),
            "size": [view.size.x, view.size.y], "near": cam.near, "far": cam.far, "fov": cam.fov,
            "keep_height": cam.keep_aspect == Camera3D.KEEP_HEIGHT,
            "aa": bool(view.msaa_3d or view.use_taa or view.screen_space_aa),
            "deband": view.use_debanding, "lod": view.mesh_lod_threshold,
            "occlusion": view.use_occlusion_culling, "shadows": view.positional_shadow_atlas_size,
            "linear": env.tonemap_mode == Environment.TONE_MAPPER_LINEAR, "exposure": env.tonemap_exposure,
            "gi": env.ssao_enabled or env.ssil_enabled or env.sdfgi_enabled}
        if binary:
            payload.append_array(bytes)
        else:
            result.passes[key].data = Marshalls.raw_to_base64(bytes)
    # On Mobile the first lit draw can precede directional lighting readiness.
    # Only prime once. Keep the request pending and redraw ALL passes from
    # the unchanged Snapshot. No world step, response or Commit for this draw.
    if generation == 1 and lit and result.method == "mobile":
        payload.clear()
        generation += 1
        for view in views.values():
            view.render_target_update_mode = SubViewport.UPDATE_ONCE
        return {}
    if not audit.is_empty():
        result.geometry = audit
    result.vram_bytes = RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_VIDEO_MEM_USED)
    return result


func release() -> void:
    for effect in effects.values():
        RenderingServer.call_on_render_thread(effect.release)
