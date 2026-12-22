extends Node3D

# All incoming vectors and basis columns are already in Godot coordinates.
var peer := StreamPeerTCP.new()
var incoming := PackedByteArray()
var outgoing := PackedByteArray()
var nodes := {}
var moving := {}
var preview := Camera3D.new()
var pending := {}
var second_sensor
var second_pose: Transform3D
var revision := ""
var last_tick := -1
var sensor = null
var worker := false
var episode := ""
var request_start := 0
var send_after := 0
var last_request := 0
var models := {}
var physical_scene := false
var finder = null
var priming := {}
var inset_settings := {}
var robot := {}
var cached := PackedByteArray()
var telemetry: Label
var studio = null


func _ready() -> void:
    add_child(preview)
    preview.current = true
    var sun := DirectionalLight3D.new()
    sun.name = "Sun"
    add_child(sun)
    sun.look_at(Vector3(0.4, -1, -0.5))
    var env := Environment.new()
    env.background_mode = Environment.BG_COLOR
    env.background_color = Color("172336")
    env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    env.ambient_light_color = Color.WHITE
    env.ambient_light_energy = 0.55
    preview.environment = env
    RenderingServer.frame_post_draw.connect(_after_draw)
    var args := OS.get_cmdline_user_args()
    worker = args.size() == 2 and args[1] == "worker"
    if args.size() == 2 and args[1] in ["gameplay", "studio"]:
        var win := get_window()
        win.title = "WorldLab   |   Studio 01"
        win.content_scale_size = Vector2i(1920,1080)
        win.content_scale_mode = Window.CONTENT_SCALE_MODE_VIEWPORT
        win.content_scale_aspect = Window.CONTENT_SCALE_ASPECT_KEEP
    if worker:
        if OS.get_environment("WORLDLAB_INTERACTIVE") == "1":
            DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_NO_FOCUS, true)
        preview.current = false
        get_viewport().disable_3d = true
    if studio != null:
        return # A new world inherits the established studio connection.
    if args.size() == 2 and args[1] == "studio":
        studio = load("res://studio.gd").new()
        get_tree().root.add_child.call_deferred(studio)
    if args.is_empty() or peer.connect_to_host("127.0.0.1", int(args[0])) != OK:
        get_tree().quit(1)


func _process(_delta: float) -> void:
    if peer.poll() != OK or peer.get_status() in [StreamPeerTCP.STATUS_NONE, StreamPeerTCP.STATUS_ERROR]:
        get_tree().quit()
        return
    if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED or not pending.is_empty():
        return
    if not outgoing.is_empty():
        if Time.get_ticks_usec() < send_after:
            return
        var sent := peer.put_partial_data(outgoing)
        if sent[0] != OK:
            get_tree().quit(1)
            return
        outgoing = outgoing.slice(sent[1])
        return
    var count := peer.get_available_bytes()
    if count <= 0:
        return
    var part := peer.get_partial_data(count)
    if part[0] != OK:
        get_tree().quit(1)
        return
    incoming.append_array(part[1])
    if incoming.size() > 1048576:
        get_tree().quit(1)
        return
    var end := incoming.find(10)
    if end < 0:
        return
    var msg = JSON.parse_string(incoming.slice(0, end).get_string_from_utf8())
    incoming = incoming.slice(end + 1)
    if msg is Dictionary and msg.has("studio_enter"):
        if studio == null or finder == null or finder.shown.get("tag") != msg.last or int(msg.serial) <= last_request:
            get_tree().quit(1)
            return
        # No sensor, input handler or partial readback survives a world switch.
        var next = load("res://main.tscn").instantiate()
        next.studio = studio
        next.peer = peer
        next.last_request = int(msg.serial)
        next.outgoing = (JSON.stringify(msg,"",false,true)+"\n").to_utf8_buffer()
        studio.enter(msg.studio_enter, msg.notice)
        get_tree().root.add_child(next)
        get_tree().current_scene = next
        set_process(false)
        queue_free()
        return
    if msg is Dictionary and msg.has("physics_ui"):
        if finder == null or not finder.has_method("poll_physics") or finder.shown.get("tag") != msg.last:
            get_tree().quit(1)
            return
        var ack := {"last":msg.last,"poll":msg.poll,"controls":finder.poll_physics(msg.physics_ui)}
        if studio != null:
            studio.annotate(ack.controls, finder)
        outgoing = (JSON.stringify(ack,"",false,true)+"\n").to_utf8_buffer()
        return
    if not msg is Dictionary or not _apply(msg):
        get_tree().quit(1)


func vec(a: Array) -> Vector3:
    return Vector3(a[0], a[1], a[2])


func xyz(v: Vector3) -> Array:
    return [v.x, v.y, v.z]


func pose(p: Dictionary) -> Transform3D:
    var c: Array = p.columns
    return Transform3D(Basis(vec(c[0]), vec(c[1]), vec(c[2])), vec(p.origin))


func _mesh(obj: Dictionary) -> Mesh:
    if obj.has("asset"):
        if not models.has(obj.asset):
            var doc := GLTFDocument.new()
            var state := GLTFState.new()
            var path: String = "res://models/" + obj.asset + ".glb"
            if doc.append_from_file(path, state, GLTFDocument.IMPORT_FLAG_FORCE_DISABLE_MESH_COMPRESSION) != OK:
                push_error(path)
                return null
            var model := doc.generate_scene(state)
            var children := model.find_children("*","MeshInstance3D",true,false)
            var instance: MeshInstance3D = model if model is MeshInstance3D else children[0]
            models[obj.asset] = instance.mesh
            model.free()
        return models[obj.asset]
    if obj.shape == "mesh":
        var data := []
        data.resize(Mesh.ARRAY_MAX)
        var points := PackedVector3Array()
        for v in obj.vertices:
            points.append(vec(v))
        data[Mesh.ARRAY_VERTEX] = points
        data[Mesh.ARRAY_INDEX] = PackedInt32Array(obj.indices)
        var mesh := ArrayMesh.new()
        mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, data)
        return mesh
    var size: Array = obj.size
    match obj.shape:
        "sphere":
            var sphere := SphereMesh.new()
            # 32 latitude intervals place vertices on the equator.
            sphere.rings = 31
            sphere.radius = size[0]
            sphere.height = 2 * size[0]
            return sphere
        "plane":
            var plane := PlaneMesh.new()
            plane.size = Vector2(size[0], size[1])
            return plane
        "cylinder":
            var cylinder := CylinderMesh.new()
            cylinder.top_radius = size[0]
            cylinder.bottom_radius = size[0]
            cylinder.height = size[1]
            return cylinder
        "box":
            var box := BoxMesh.new()
            box.size = vec(size)
            if not obj.has("faces"):
                return box
            var arrays := box.surface_get_arrays(0)
            var colors := PackedColorArray()
            for normal in arrays[Mesh.ARRAY_NORMAL]:
                for face in obj.faces:
                    if normal.dot(vec(face.normal)) > 0.99:
                        colors.append(Color(face.color))
                        break
            arrays[Mesh.ARRAY_COLOR] = colors
            var marker := ArrayMesh.new()
            marker.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
            return marker
    return null


func _spawn(obj: Dictionary) -> void:
    var node := MeshInstance3D.new()
    node.name = obj.id
    if obj.has("asset"):
        node.set_meta("asset",obj.asset)
    node.mesh = _mesh(obj)
    var material := StandardMaterial3D.new()
    if obj.has("faces"):
        material.vertex_color_use_as_albedo = true
        material.vertex_color_is_srgb = true
    else:
        material.albedo_color = Color(obj.color)
    node.material_override = material
    add_child(node)
    nodes[obj.id] = node
    if obj.role == "Interactive":
        moving[obj.id] = node
    else:
        node.global_transform = pose(obj.pose)


func _apply(msg: Dictionary) -> bool:
    request_start = Time.get_ticks_usec()
    if int(msg.tag.request_id) <= last_request:
        return false
    last_request = int(msg.tag.request_id)
    if revision.is_empty():
        physical_scene = msg.get("sensor",{}).get("physical",false)
        revision = msg.tag.scene_revision
        episode = msg.tag.get("episode_id", "")
        for obj in msg.objects:
            _spawn(obj)
    if int(msg.tag.scene_revision) == int(revision)+1 and msg.tag.simulation_tick == "0":
        if msg.tag.get("episode_id", "") == episode:
            return false
        revision = msg.tag.scene_revision
        episode = msg.tag.episode_id
        last_tick = -1
        if finder != null:
            finder.clicked = false
            finder.shown = {}
    if msg.tag.get("episode_id", "") != episode:
        return false
    if msg.tag.scene_revision != revision or int(msg.tag.simulation_tick) <= last_tick:
        return false
    if finder != null:
        # Input events precede _process. The last presented request still owns
        # all three textures. Latch it before applying ANY incoming pose.
        if msg.sensor.play.get("trigger",false):
            finder.play_click()
        if msg.sensor.play.get("model_read",false):
            if not finder.shown.get("mounted",false):
                return false
            finder.clicked=true
        if finder.clicked:
            finder.clicked = false
            var prev: Dictionary = finder.shown
            var old: Dictionary = sensor.readback(prev.tag)
            if old.is_empty():
                return false
            old.worker = false
            old.main_disabled = false
            old.vsync = DisplayServer.window_get_vsync_mode()
            finder.shot = _state(prev.tag)
            finder.shot.draw = prev.draw
            finder.shot.sensor = old
            finder.shot.presented = prev
            if msg.sensor.play.get("model_read",false):
                finder.collection_ui.remember(prev.tag,old.passes.rgb.size,sensor.payload.slice(0,old.passes.rgb.bytes))
    if msg.poses.size() != moving.size():
        return false
    for id in moving:
        if not msg.poses.has(id):
            return false
        moving[id].global_transform = pose(msg.poses[id])
    preview.global_transform = pose(msg.preview)
    if msg.has("sensor"):
        var pair: bool = msg.tag.has("cameras")
        if pair:
            if not worker or not physical_scene or msg.tag.cameras != ["wrist", "preview"] or msg.tag.camera_id != "wrist":
                return false
            if not msg.sensor.binary or msg.sensor.has("play") or msg.sensor.has("condition") or not msg.sensor.has("second_pose"):
                return false
            second_pose = pose(msg.sensor.second_pose)
        if sensor != null and pair != (second_sensor != null):
            return false
        if sensor == null:
            sensor = load("res://sensor.gd").new()
            sensor.setup(self, nodes, msg.sensor)
            if pair:
                # Separate viewport textures and effects, one scene, one set of GT layers.
                second_sensor = load("res://sensor.gd").new()
                second_sensor.setup(self, {}, msg.sensor, sensor)
            if msg.sensor.has("play"):
                if msg.sensor.play.has("bench"):
                    finder = load("res://build_finder.gd").new()
                elif msg.sensor.play.has("omx"):
                    finder = load("res://omx_finder.gd").new()
                elif msg.sensor.play.has("physical"):
                    finder = load("res://physical_finder.gd").new()
                elif msg.sensor.play.has("dofbot"):
                    finder = load("res://dofbot_finder.gd").new()
                else:
                    finder = preload("res://finder.gd").new()
                add_child(finder)
                finder.setup(msg.sensor.play)
                if studio != null:
                    studio.attach(finder)
                priming = msg.sensor
                if msg.sensor.play.quality == "high":
                    get_viewport().msaa_3d = Viewport.MSAA_4X
                    if RenderingServer.get_current_rendering_method() == "forward_plus":
                        preview.environment.ssao_enabled = true
                        preview.environment.ssao_radius = 0.76
                        preview.environment.ssao_intensity = 3.6
        if finder != null:
            if studio != null and msg.sensor.play.has("omx"):
                inset_settings = msg.sensor
            finder.start(msg.sensor.play)
        if finder == null or finder.mounted or not priming.is_empty():
            sensor.request(msg.sensor, preview.global_transform)
            if pair:
                second_sensor.request(msg.sensor, second_pose)
        robot = msg.sensor.get("robot", {})
        if not robot.is_empty() and not worker:
            preview.global_transform = pose(robot.overview)
            if telemetry == null:
                _arm_display()
            telemetry.text = robot.info
        send_after = request_start + int(msg.sensor.get("delay_ms", 0))*1000
    pending = msg.tag
    last_tick = int(pending.simulation_tick)
    return true


func _read_pose(node: Node3D) -> Dictionary:
    var t := node.global_transform
    return {"origin": xyz(t.origin), "columns": [xyz(t.basis.x), xyz(t.basis.y), xyz(t.basis.z)]}


func _state(tag: Dictionary) -> Dictionary:
    var result := {}
    for id in nodes:
        var node: MeshInstance3D = nodes[id]
        var state := _read_pose(node)
        state["size"] = xyz(node.mesh.get_aabb().size)
        state["mesh"] = node.mesh.get_class()
        if node.material_override is StandardMaterial3D and node.material_override.vertex_color_use_as_albedo:
            var arrays := node.mesh.surface_get_arrays(0)
            var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
            var colors: PackedColorArray = arrays[Mesh.ARRAY_COLOR]
            var corners := []
            for i in vertices.size():
                corners.append([xyz(vertices[i]), xyz(node.to_global(vertices[i])), colors[i].to_html(false)])
            state["corners"] = corners
        result[id] = state
    return {"tag": tag, "nodes": result, "preview": _read_pose(preview),
        "gpu": RenderingServer.get_video_adapter_name(), "draw": Engine.get_frames_drawn()}
 
func _after_draw() -> void:
    if pending.is_empty() or Engine.get_frames_drawn() == 0:
        return
    if finder != null:
        for effect in sensor.effects.values():
            if effect.completed != sensor.generation:
                return
        if not priming.is_empty():
            finder.bind_views(sensor)
            sensor.request(priming,preview.global_transform)
            priming = {}
            return
        _present()
        return
    var reply := _state(pending)
    if sensor != null:
        if second_sensor != null:
            for view_set in [sensor, second_sensor]:
                for effect in view_set.effects.values():
                    if effect.completed != view_set.generation:
                        return
        var data: Dictionary = sensor.readback(pending)
        if data.is_empty():
            return
        if physical_scene or data.has("condition"):
            data["capture_pose"] = _read_pose(sensor.cameras.rgb)
        data["worker"] = worker
        data["main_disabled"] = get_viewport().disable_3d
        data["vsync"] = DisplayServer.window_get_vsync_mode()
        data["engine_us"] = Time.get_ticks_usec() - request_start
        if not robot.is_empty():
            var cam: Camera3D = sensor.cameras.rgb
            var target: MeshInstance3D = nodes.target
            var tip := target.to_global(Vector3.UP * target.mesh.get_aabb().end.y)
            var uv := cam.unproject_position(tip)
            var vp := get_viewport()
            data.merge({"camera":_read_pose(cam),"tip_uv":[uv.x,uv.y],"reads":sensor.reads,
                "generation":sensor.generation,"stamp_us":Time.get_ticks_usec(),
                "size":[vp.get_texture().get_width(),vp.get_texture().get_height()],
                "calls":vp.get_render_info(Viewport.RENDER_INFO_TYPE_VISIBLE,Viewport.RENDER_INFO_DRAW_CALLS_IN_FRAME)})
            if robot.has("record") and not worker:
                if vp.get_texture().get_image().save_jpg(robot.record,.96) != OK:
                    get_tree().quit(1)
                    return
            if robot.get("fault","") == "disconnect":
                peer.disconnect_from_host()
                get_tree().quit()
                return
            if robot.get("fault","") == "wrong_id":
                reply.tag.request_id = "-1"
        reply["sensor"] = data
        if second_sensor != null:
            var second_tag := pending.duplicate(true)
            second_tag.camera_id = pending.cameras[1]
            var other: Dictionary = second_sensor.readback(second_tag)
            if other.is_empty():
                sensor.payload.clear()
                return
            other["capture_pose"] = _read_pose(second_sensor.cameras.rgb)
            other["worker"] = worker
            other["main_disabled"] = get_viewport().disable_3d
            other["vsync"] = data.vsync
            other["engine_us"] = Time.get_ticks_usec() - request_start
            reply["additional"] = {"preview":other}
            sensor.payload.append_array(second_sensor.payload)
            second_sensor.payload.clear()
    outgoing = (JSON.stringify(reply, "", false, true) + "\n").to_utf8_buffer()
    if sensor != null and sensor.binary:
        outgoing.append_array(sensor.payload)
        sensor.payload.clear()
    match robot.get("fault",""):
        "cache": cached = outgoing.duplicate()
        "replay": outgoing = cached
        "truncate": outgoing = outgoing.slice(0, outgoing.size()-100)
    pending = {}


func _present() -> void:
    var vp := get_viewport()
    var draw := Engine.get_frames_drawn()
    var stamp := Time.get_ticks_usec()
    finder.shown = {"tag":pending,"draw":draw,"mounted":finder.edges.visible,
        "mode":finder.textures.find(finder.screen.texture),"generation":sensor.generation,
        "pose":_read_pose(preview),"us":stamp-request_start,"time":stamp}
    var info: Dictionary = finder.controls()
    if studio != null:
        studio.annotate(info, finder)
        studio.uncover()
    var current := {}
    for key in moving:
        current[key] = _read_pose(moving[key])
    finder.shown.bodies = current
    info.merge({"shown":finder.shown,"reads":sensor.reads,"pid":OS.get_process_id(),
        "primitives":vp.get_render_info(Viewport.RENDER_INFO_TYPE_VISIBLE,Viewport.RENDER_INFO_PRIMITIVES_IN_FRAME),
        "size":[vp.get_texture().get_width(),vp.get_texture().get_height()],
        "msaa":vp.msaa_3d,"ssao":preview.environment.ssao_enabled,
        "draw_calls":vp.get_render_info(Viewport.RENDER_INFO_TYPE_VISIBLE,Viewport.RENDER_INFO_DRAW_CALLS_IN_FRAME),
        "engine_bytes":RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_VIDEO_MEM_USED)})
    finder.record()
    info.recording_reads = finder.recording_reads
    var reply := {"tag":pending,"draw":draw,"play":info}
    if not finder.shot.is_empty():
        reply.shot = finder.shot
        finder.shot = {}
    outgoing = (JSON.stringify(reply,"",false,true)+"\n").to_utf8_buffer()
    if not sensor.payload.is_empty():
        outgoing.append_array(sensor.payload)
        sensor.payload.clear()
    match robot.get("fault",""):
        "cache": cached = outgoing.duplicate()
        "replay": outgoing = cached
        "truncate": outgoing = outgoing.slice(0, outgoing.size()-100)
    pending = {}
    var sent := peer.put_partial_data(outgoing)
    if sent[0] != OK:
        get_tree().quit(1)
    else:
        outgoing = outgoing.slice(sent[1])

func _exit_tree() -> void:
    if finder != null:
        finder.release()
    if sensor != null:
        sensor.release()
    if second_sensor != null:
        second_sensor.release()

func _arm_display() -> void:
    get_viewport().msaa_3d = Viewport.MSAA_4X
    preview.environment.ssao_enabled = true
    preview.environment.ssao_radius = .76
    preview.environment.ssao_intensity = 3.6
    preview.fov = 48
    var panel := ColorRect.new()
    panel.position = Vector2(1472,48)
    panel.size = Vector2(400,496)
    panel.color = Color("122735ed")
    add_child(panel)
    var screen := TextureRect.new()
    screen.texture = sensor.views.rgb.get_texture()
    screen.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    screen.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
    screen.position = Vector2(12,12)
    screen.size = Vector2(376,376)
    panel.add_child(screen)
    telemetry = Label.new()
    telemetry.position = Vector2(18,401)
    telemetry.add_theme_font_size_override("font_size",23)
    telemetry.add_theme_color_override("font_color",Color("aef4ee"))
    panel.add_child(telemetry)

