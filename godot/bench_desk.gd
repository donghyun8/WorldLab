extends Node2D

# Screen-space editor for the integrated bench. Python owns the layout, this only sends requests.
const OBJECT = Color("ffc35c")
const GOAL = Color("79ffac")
const PICK = Color("6eeed6")
const BAD = Color("ff776c")
# MuJoCo X, Y and Z as directions in this world.
const WORLD = [Vector3(0,0,-1),Vector3(-1,0,0),Vector3(0,1,0)]
const TINT = [Color("ff6f61"),Color("8fe36a"),Color("5fa8ff")]
const REACH = 105.0  # pixels from the centre to an arrow tip, at any distance
const RING = 0.88
const GRAB = 9.0
const STEP = 0.005
const STEP_DEG = 5.0
const GHOST_LAYER = 1 << 19  # only the editing camera draws it, never a sensor
var finder
var app
var eye: Camera3D
var data: Dictionary
var episode := ""
var drag := ""
var hover := ""
var offset := Vector3.ZERO
var ghost := Vector3.ZERO
var panels: Array[Panel] = []
var files := OptionButton.new()
var assets := OptionButton.new()
var scene_title := Label.new()
var count := Label.new()
var chosen := Label.new()
var guide := Label.new()
var facts := Label.new()
var control := OptionButton.new()
var status_line := Label.new()
var difference := Label.new()
var known_controllers = null
var last_light := []
var buttons := {}
var tool := "move"
var local := false
var grip := ""  # handle under the mouse, or the one being dragged
var start := {}
var travel := Vector3.ZERO
var angle := 0.0
var last_mouse := Vector2.ZERO
var preview := MeshInstance3D.new()
var corners := PackedVector3Array()
var fields: Array[LineEdit] = []
var shown_fields := ["","","","","",""]
var known_files = null

func setup(owner_finder, studio, initial: Dictionary) -> void:
    finder = owner_finder
    app = studio
    var host = finder.get_parent()
    eye = Camera3D.new()
    eye.environment = host.preview.environment
    eye.cull_mask = host.preview.cull_mask | GHOST_LAYER
    eye.fov = host.preview.fov
    host.add_child(eye)
    eye.current = true
    var tint := StandardMaterial3D.new()
    tint.albedo_color = Color(PICK,0.5)
    tint.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
    tint.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
    tint.grow = true
    tint.grow_amount = 0.0004
    preview.material_override = tint
    preview.layers = GHOST_LAYER
    preview.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
    preview.visible = false
    host.add_child(preview)
    data = initial
    var left := card(Rect2(40,447,423,390))
    app.label(left,scene_title,"",20,15,20,app.PAPER)
    dropdown(left,files,Rect2(20,52,268,46))
    item(left,"open","열기",Rect2(298,52,105,46),func():
        if files.item_count > 0:
            send(["open",files.get_item_text(files.selected)]))
    item(left,"save","저장",Rect2(20,108,122,46),func(): send(["save",data.file]))
    item(left,"save_as","새 이름 저장",Rect2(152,108,136,46),func(): send(["save",""]))
    item(left,"new","새 장면",Rect2(298,108,105,46),func(): send(["new"]))
    app.label(left,count,"",20,176,18,app.MUTED)
    dropdown(left,assets,Rect2(20,206,268,46))
    for row in data.assets:
        assets.add_item(row.id)
        if row.id == app.get_meta("bench_asset",""):
            assets.select(assets.item_count-1)
    assets.item_selected.connect(func(i):
        app.set_meta("bench_asset",assets.get_item_text(i))
        describe())
    item(left,"add","추가",Rect2(298,206,105,46),func(): send(["add",assets.get_item_text(assets.selected)]))
    app.label(left,facts,"",20,262,17,app.PAPER)
    app.label(left,guide,"",20,324,17,app.MUTED)
    var right := card(Rect2(1548,345,332,300))
    app.label(right,chosen,"",20,15,19,app.PAPER)
    item(right,"tool_move","이동  W",Rect2(20,50,92,38),func(): choose_tool("move"))
    item(right,"tool_turn","회전  E",Rect2(120,50,92,38),func(): choose_tool("turn"))
    item(right,"space","",Rect2(220,50,92,38),swap_axes)
    for i in 6:
        number(right,i,Rect2(20+100*(i%3),96+60*int(i/3.0),92,56))
    item(right,"target","작업 대상으로",Rect2(20,218,140,34),func(): send(["target"]))
    item(right,"grasp","",Rect2(20,218,140,34),func(): send(["grasp"]))
    item(right,"delete","삭제  Del",Rect2(172,218,140,34),func(): send(["delete"]))
    item(right,"undo","되돌리기",Rect2(20,258,140,34),func(): send(["undo"]))
    item(right,"redo","다시 하기",Rect2(172,258,140,34),func(): send(["redo"]))
    var low := card(Rect2(1548,657,332,280))
    dropdown(low,control,Rect2(20,14,292,46))
    control.item_selected.connect(func(i): send(["controller",control.get_item_metadata(i)]))
    app.label(low,status_line,"",20,65,17,app.PAPER)
    app.label(low,difference,"",20,90,15,app.MUTED)
    # While something falls, the first row decides what happens to where it lands.
    item(low,"play","",Rect2(20,118,140,44),func(): send(["play"]))
    item(low,"settle","",Rect2(172,118,140,44),func(): send(["settle"]))
    item(low,"run","실행",Rect2(20,170,140,44),func(): send("pause" if data.editable else "reset"))
    item(low,"retry","다시 실행",Rect2(172,170,140,44),func(): send(["retry"]))
    item(low,"record","기록 실행",Rect2(20,222,140,44),func(): send(["cancel"] if data.recording else ["record"]))
    item(low,"desk","로봇 조작 열기",Rect2(172,222,140,44),func(): send(["desk"]))
    refresh(initial)

func card(bounds: Rect2) -> Panel:
    var panel := Panel.new()
    panel.position = bounds.position
    panel.size = bounds.size
    panel.add_theme_stylebox_override("panel",app.box(Color("0c2332f5")))
    add_child(panel)
    panels.append(panel)
    return panel

func item(parent: Panel, key: String, text: String, bounds: Rect2, action: Callable) -> void:
    var node := Button.new()
    app.button(parent,node,text,bounds,action)
    node.add_theme_font_size_override("font_size",18)
    buttons[key] = node

func number(parent: Panel, i: int, bounds: Rect2) -> void:
    app.label(parent,Label.new(),["X mm","Y mm","높이 mm","Roll °","Pitch °","Yaw °"][i],int(bounds.position.x)+4,int(bounds.position.y),14,app.MUTED)
    var line := LineEdit.new()
    line.position = bounds.position+Vector2(0,20)
    line.size = Vector2(bounds.size.x,34)
    line.max_length = 9
    line.select_all_on_focus = true
    line.context_menu_enabled = false
    line.add_theme_font_override("font",app.font)
    line.add_theme_font_size_override("font_size",17)
    var back: StyleBoxFlat = app.box(Color("081a27"),6)
    back.content_margin_left = 9
    line.add_theme_stylebox_override("normal",back)
    line.add_theme_stylebox_override("read_only",back)
    line.text_submitted.connect(func(_text): line.release_focus())
    line.focus_exited.connect(func(): typed(i))
    parent.add_child(line)
    fields.append(line)

func typed(i: int) -> void:
    var text := fields[i].text.strip_edges()
    if text != shown_fields[i] and text.is_valid_float() and data.editable and not data.selected.is_empty():
        send(["field",data.selected,i,text.to_float()])
    fields[i].text = shown_fields[i]

func typing() -> LineEdit:
    for line in fields:
        if line.has_focus():
            return line
    return null

func dropdown(parent: Panel, node: OptionButton, bounds: Rect2) -> void:
    node.position = bounds.position
    node.size = bounds.size
    node.fit_to_longest_item = false
    node.focus_mode = Control.FOCUS_NONE
    node.add_theme_font_override("font",app.font)
    node.add_theme_font_size_override("font_size",18)
    node.add_theme_stylebox_override("normal",app.box(Color("243e50"),8))
    node.add_theme_stylebox_override("hover",app.box(Color("29685f"),8))
    node.get_popup().add_theme_font_override("font",app.font)
    node.get_popup().add_theme_font_size_override("font_size",19)
    node.get_popup().max_size = Vector2i(480,520)
    parent.add_child(node)

func describe() -> void:
    if assets.selected < 0:
        facts.text = "등록된 에셋이 없어요."
        return
    var row: Dictionary = data.assets[assets.selected]
    facts.text = "%.1f g    패드 마찰 %.2f    Hull %d개\nCoM   %.1f / %.1f / %.1f mm" % [
        row.mass_g,row.friction,row.hulls,row.com_mm[0],row.com_mm[1],row.com_mm[2]]

func controllers() -> void:
    if known_controllers != data.controllers:
        known_controllers = data.controllers
        control.clear()
        for row in data.controllers:
            control.add_item(row[1])
            control.set_item_metadata(control.item_count-1,row[0])
    for i in control.item_count:
        if control.get_item_metadata(i) == data.controller and control.selected != i:
            control.select(i)
    control.disabled = not (data.editable or data.retry)
    control.modulate.a = 0.4 if control.disabled else 1.0
    status_line.modulate = app.PAPER
    difference.text = ""
    if data.controller == "script":
        status_line.text = "정답 위치로 경로를 계산해요"
        difference.text = data.record_note
        return
    if data.domain == null:
        status_line.text = "실행할 수 있는 배치가 아니에요"
        return
    var diff: Dictionary = data.domain
    status_line.text = {"unknown":"학습 영역 정보 없음","inside":"학습 조건 범위 안","partial":"일부 조건 미기록","outside":"학습 조건 범위 밖","unsupported":"비교할 수 없는 조건"}[diff.status]
    status_line.modulate = PICK if diff.status == "inside" else (OBJECT if diff.status == "outside" else app.PAPER)
    var names := PackedStringArray()
    for field in diff.differences:
        names.append({"block":"물체 위치","goal":"목표 위치","pair_friction":"마찰","mass_kg":"질량","contact_policy":"접촉 규칙","color":"색상","lighting":"조명","coupling":"결합 조건","asset":"물체 종류","other_objects":"다른 물체","orientation":"물체 방향"}[field])
    if data.fallen and "물체 방향" in names:
        names.remove_at(names.find("물체 방향"))
        names.insert(0,"넘어진 자세")
    if diff.get("asset") != null:
        status_line.text = "Asset Changed   " + diff.asset.trained + " → " + diff.asset.now
        status_line.modulate = OBJECT
    if not names.is_empty():
        difference.text = "차이   " + ", ".join(names.slice(0,3)) + ("  외 %d" % (names.size()-3) if names.size() > 3 else "")

func fit(node: Label, size: int, width: float) -> void:
    # Registered names can have any length. Smaller letters, never a cut sentence.
    while size > 9:
        node.add_theme_font_size_override("font_size",size)
        if node.get_minimum_size().x <= width:
            return
        size -= 1

func enable(key: String, on: bool) -> void:
    buttons[key].disabled = not on
    buttons[key].modulate.a = 1.0 if on else 0.4

func send(command) -> void:
    cancel()
    finder.events.append(command)

func choose_tool(name: String) -> void:
    cancel()
    tool = name
    mark_tool()

func swap_axes() -> void:
    cancel()
    local = not local
    mark_tool()

func mark_tool() -> void:
    buttons.space.text = "로컬  X" if local else "월드  X"
    buttons.tool_move.self_modulate = PICK if tool == "move" else Color.WHITE
    buttons.tool_turn.self_modulate = PICK if tool == "turn" else Color.WHITE

func flush_events() -> void:
    if app.menu.visible:
        cancel()
        if typing():
            typing().release_focus()
        return
    var sun = finder.get_parent().get_node("Sun")
    var now := [sun.light_energy,sun.light_color.to_html(false)]
    if last_light != now:
        finder.events.append(["light",now[0],now[1]])
        last_light = now

func cancel() -> void:
    drag = ""
    hover = ""
    grip = ""
    preview.visible = false
    queue_redraw()

func find(id: String):
    for row in data.objects:
        if row.id == id:
            return row
    return null

func refresh(ui: Dictionary) -> void:
    data = ui
    if episode != data.episode:
        cancel()
        episode = data.episode
        if data.goal != null:
            var ring: Node3D = finder.get_parent().nodes.placement_ring
            var at := xyz(data.goal)
            at.y = data.table+0.00025
            ring.global_position = at
    if known_files != data.files:
        known_files = data.files
        files.clear()
        for title in data.files:
            files.add_item(title)
    if not data.file.is_empty() and files.get_meta("shown","") != data.file:
        files.set_meta("shown",data.file)
        for i in files.item_count:
            if files.get_item_text(i) == data.file:
                files.select(i)
    eye.global_transform = finder.get_parent().pose(data.views[data.main_camera])
    app.robot_buttons(data)
    scene_title.text = (data.file if not data.file.is_empty() else "저장 전")+("   *" if data.dirty else "")
    count.text = "물체   %d / 8" % data.objects.size()
    var row = find(data.selected)
    var goal: bool = data.selected == "goal"
    chosen.text = "목표 링" if goal else ("선택한 물체 없음" if row == null else row.id+"   "+row.asset+("   ·   대상" if row.target else ""))
    var on: bool = data.editable
    enable("open",on and files.item_count > 0)
    enable("save",on and not data.file.is_empty() and data.dirty)
    for key in ["save_as","new"]:
        enable(key,on)
    describe()
    enable("add",on and not data.full and assets.selected >= 0)
    enable("delete",on and row != null)
    enable("target",on and row != null and not row.target)
    # Only a target with more than one wall has anything to choose.
    var choice: bool = row != null and row.target and data.grip.count > 1
    buttons.grasp.visible = choice
    buttons.target.visible = not choice
    enable("grasp",on and choice)
    if choice:
        buttons.grasp.text = "잡을 벽  %d / %d" % [data.grip.index,data.grip.count]
    enable("undo",on and data.undo)
    enable("redo",on and data.redo)
    mark_tool()
    var pose = data.goal_pose if goal else (row.pose if row != null else null)
    for i in 6:
        shown_fields[i] = "" if pose == null else "%.1f" % (snappedf(pose[i],0.1)+0.0)
        fields[i].editable = on and pose != null and not (goal and i in [2,3,4])
        fields[i].modulate.a = 1.0 if fields[i].editable else 0.45
        if not fields[i].has_focus():
            fields[i].text = shown_fields[i]
    buttons.play.text = "원래대로" if data.falling else "물리 재생"
    buttons.settle.text = "이 자세로 배치" if data.falling else "바로 안착"
    enable("play",data.falling or (on and not data.objects.is_empty()))
    enable("settle",data.keepable or (on and not data.objects.is_empty()))
    buttons.run.text = "정지하고 편집" if data.state == "SIM_RUNNING" else "실행"
    enable("run",data.runnable or (data.state == "SIM_RUNNING" and not data.recording))
    buttons.record.text = "기록 취소" if data.recording else "기록 실행"
    enable("record",data.recordable or data.recording)
    enable("retry",data.retry)
    enable("desk",data.transferable)
    controllers()
    fit(status_line,17,292)
    fit(difference,15,292)
    fit(chosen,19,292)
    if data.checking:
        guide.text = ("경로와 충돌을 확인하고 있어요." if data.controller == "script" else "시작 자세를 확인하고 모델을 준비해요.")+"\nR   취소"
    elif data.recording:
        guide.text = "기록 중에는 멈추거나 편집할 수 없어요."
    elif data.preroll:
        guide.text = "물체가 멈추면 모델을 시작해요.\nR   취소"
    elif data.falling:
        guide.text = "Space   멈춤 / 재생\nR   원래 배치로 돌아가기"
    elif data.state == "SIM_RUNNING":
        guide.text = "조종을 바꿔 다시 실행하면\n같은 배치에서 비교할 수 있어요." if data.retry else "실행 중에는 편집할 수 없어요.\nR   실행 전 배치로 돌아가기"
    elif data.main_camera == "wrist":
        guide.text = "메인을 고정 시점으로 바꾸면\n물체를 옮길 수 있어요."
    else:
        guide.text = "물체를 고르고 핸들을 드래그하세요.\nCtrl   5 mm · 5° 단위로 움직이기"
    guide.modulate = PICK if not on else Color.WHITE
    queue_redraw()

func xyz(v: Array) -> Vector3:
    return Vector3(v[0],v[1],v[2])

func spot(id: String) -> Vector3:
    return xyz(data.goal) if id == "goal" else xyz(find(id).at)

func hit(mouse: Vector2) -> String:
    for panel in panels:
        if panel.get_global_rect().has_point(mouse):
            return ""
    var closest := 46.0
    var found := ""
    for row in data.objects:
        var d := eye.unproject_position(xyz(row.at)).distance_to(mouse)
        if d < closest:
            closest = d
            found = row.id
    if data.goal != null and eye.unproject_position(xyz(data.goal)).distance_to(mouse) < closest:
        found = "goal"
    return found

func ray(mouse: Vector2, height: float) -> Vector3:
    var p := eye.project_ray_origin(mouse)
    var d := eye.project_ray_normal(mouse)
    if absf(d.y) < 0.00001:
        return p+d*eye.far
    return p+d*((height-p.y)/d.y)

func axes(id: String) -> Array:
    if not local:
        return WORLD
    return (data.goal_axes if id == "goal" else find(id).axes).map(func(v): return xyz(v))

func reach(at: Vector3) -> float:
    # World length that covers REACH pixels at this distance.
    var depth := -(eye.global_transform.affine_inverse()*at).z
    return maxf(depth,0.01)*2.0*tan(deg_to_rad(eye.fov)/2.0)*REACH/get_viewport_rect().size.y

func flat(at: Vector3) -> Vector2:
    return eye.unproject_position(at)

func handles(id: String) -> Array:
    if tool == "turn":
        return ["ring2"] if id == "goal" else ["ring0","ring1","ring2"]
    return ["axis0","axis1","plane2"] if id == "goal" else ["axis0","axis1","axis2","plane0","plane1","plane2"]

func side(way: Vector3, at: Vector3) -> float:
    # Plane handles sit in the corner nearest to the camera.
    return 1.0 if way.dot(eye.global_position-at) >= 0 else -1.0

func shape(key: String, at: Vector3, way: Array) -> PackedVector2Array:
    # Screen outline of one handle. Drawing and picking use the same points.
    var i := int(key.right(1))
    var size := reach(at)
    var out := PackedVector2Array()
    if key.begins_with("axis"):
        out = PackedVector2Array([flat(at+way[i]*size*0.2),flat(at+way[i]*size)])
        return out if out[0].distance_to(out[1]) > 14 else PackedVector2Array()
    var u: Vector3 = way[(i+1)%3]
    var v: Vector3 = way[(i+2)%3]
    var facing: float = absf((at-eye.global_position).normalized().dot(way[i]))
    if key.begins_with("plane"):
        u *= side(u,at)
        v *= side(v,at)
        if facing > 0.15:
            for c in [[0.3,0.3],[0.55,0.3],[0.55,0.55],[0.3,0.55]]:
                out.append(flat(at+(u*c[0]+v*c[1])*size))
        return out
    # The half of the circle behind the object is neither drawn nor picked.
    var toward := (eye.global_position-at).normalized()
    var first := 0
    var whole := true
    for n in 72:
        var here := (u*cos(TAU*n/72.0)+v*sin(TAU*n/72.0)).dot(toward) > -0.12
        var before := (u*cos(TAU*(n-1)/72.0)+v*sin(TAU*(n-1)/72.0)).dot(toward) > -0.12
        whole = whole and here
        if here and not before:
            first = n
    for n in range(first,first+73):
        var spoke := u*cos(TAU*n/72.0)+v*sin(TAU*n/72.0)
        if not whole and spoke.dot(toward) <= -0.12:
            break
        out.append(flat(at+spoke*size*RING))
    return out

func pick(mouse: Vector2) -> String:
    if data.selected.is_empty():
        return ""
    for panel in panels:
        if panel.get_global_rect().has_point(mouse):
            return ""
    var at := spot(data.selected)
    if flat(at).distance_to(mouse) < 10:
        return ""  # the middle stays free for dragging the object itself
    var way := axes(data.selected)
    var best := GRAB
    var found := ""
    for key in handles(data.selected):
        var line := shape(key,at,way)
        if key.begins_with("plane"):
            if line.size() > 2 and Geometry2D.is_point_in_polygon(mouse,line):
                return key
            continue
        for n in line.size()-1:
            var d := Geometry2D.get_closest_point_to_segment(mouse,line[n],line[n+1]).distance_to(mouse)
            if d < best:
                best = d
                found = key
    return found

func along(mouse: Vector2, at: Vector3, way: Vector3) -> float:
    # Point on the axis closest to the mouse ray.
    var d := eye.project_ray_normal(mouse)
    var w := at-eye.project_ray_origin(mouse)
    var b := way.dot(d)
    return (b*d.dot(w)-way.dot(w))/maxf(1.0-b*b,0.0001)

func across(mouse: Vector2, at: Vector3, normal: Vector3) -> Vector3:
    var p := eye.project_ray_origin(mouse)
    var d := eye.project_ray_normal(mouse)
    var slope := d.dot(normal)
    return p+d*((at-p).dot(normal)/(slope if absf(slope) > 0.0001 else 0.0001))-at

func hold(id: String, mouse: Vector2) -> void:
    # Everything a drag needs is fixed when it starts.
    drag = id
    ghost = spot(id)
    travel = Vector3.ZERO
    angle = 0.0
    last_mouse = mouse
    offset = ghost-ray(mouse,ghost.y)
    start = {"at":ghost,"way":axes(id),"i":int(grip.right(1)) if not grip.is_empty() else 0,"turn":0.0}
    if grip.begins_with("axis"):
        start.t = along(mouse,ghost,start.way[start.i])
    elif grip.begins_with("plane"):
        start.p = across(mouse,ghost,start.way[start.i])
    if id != "goal":
        var node: MeshInstance3D = finder.get_parent().nodes[id]
        start.pose = node.global_transform
        preview.mesh = node.mesh
        corners = node.mesh.get_faces()

func pull(mouse: Vector2, snap: bool) -> void:
    var way: Vector3 = start.way[start.i]
    if grip.is_empty():
        travel = ray(mouse,start.at.y)+offset-start.at
        if snap:
            travel = travel.snapped(Vector3.ONE*STEP)
    elif grip.begins_with("axis"):
        var t: float = along(mouse,start.at,way)-start.t
        travel = way*(snappedf(t,STEP) if snap else t)
    elif grip.begins_with("plane"):
        var u: Vector3 = start.way[(start.i+1)%3]
        var v: Vector3 = start.way[(start.i+2)%3]
        var d: Vector3 = across(mouse,start.at,way)-start.p
        travel = u*(snappedf(d.dot(u),STEP) if snap else d.dot(u))+v*(snappedf(d.dot(v),STEP) if snap else d.dot(v))
    else:
        if absf((start.at-eye.global_position).normalized().dot(way)) > 0.15:
            var a := across(last_mouse,start.at,way)
            var b := across(mouse,start.at,way)
            angle += rad_to_deg(atan2(way.dot(a.cross(b)),a.dot(b)))
        else:
            # Seen edge-on there is no usable angle, so distance along the circle counts.
            var a := across(last_mouse,start.at,(eye.global_position-start.at).normalized())
            var tangent := way.cross((eye.global_position-start.at).normalized())
            var b := across(mouse,start.at,(eye.global_position-start.at).normalized())
            angle += rad_to_deg((b-a).dot(tangent)/(reach(start.at)*RING))
        last_mouse = mouse
        start.turn = wrapf(snappedf(angle,STEP_DEG) if snap else angle,-180,180)
    ghost = start.at+travel
    if drag != "goal":
        var t: Transform3D = start.pose
        t.origin += travel
        if grip.begins_with("ring"):
            t.basis = Basis(way,deg_to_rad(start.turn))*t.basis
        var low := INF
        for v in corners:
            low = minf(low,(t*v).y-data.table)
        # Same rule as the bench: never below the mat, and a tilted object stays on it.
        var tilted: bool = grip.begins_with("ring") and absf(way.y) < 0.999999
        if low < 0 or (tilted and find(drag).pose[2] <= 1.0):
            t.origin.y -= low
        preview.global_transform = t
        preview.visible = not t.is_equal_approx(start.pose)
        ghost = t.origin

func drop() -> void:
    var id := drag
    if grip.begins_with("ring"):
        if absf(start.turn) < 0.05:
            cancel()
        else:
            send(["spin",id,start.i,start.turn,local])
    elif grip.is_empty():
        if travel.length() < 0.002:
            send(["select",id])
        else:
            send(["move",id,[ghost.x,ghost.y,ghost.z]])
    elif travel.length() < 0.0001:
        cancel()
    else:
        var to: Vector3 = start.at+travel
        send(["place",id,[to.x,to.y,to.z]])

func shortcut(e: InputEventKey) -> bool:
    if not drag.is_empty() or typing():
        return true
    if not e.pressed or e.echo:
        return false
    if e.ctrl_pressed and e.keycode in [KEY_Z,KEY_Y]:
        send(["redo"] if e.keycode == KEY_Y or e.shift_pressed else ["undo"])
    elif e.keycode == KEY_W:
        choose_tool("move")
    elif e.keycode == KEY_E:
        choose_tool("turn")
    elif e.keycode == KEY_X:
        swap_axes()
    elif e.keycode == KEY_DELETE:
        send(["delete"])
    else:
        return false
    return true

func handle(e: InputEvent) -> bool:
    if e is InputEventKey:
        return shortcut(e)
    if e is InputEventMouseButton and e.pressed and typing() and not typing().get_global_rect().has_point(e.position):
        typing().release_focus()
    if not e is InputEventMouse or not data.editable or data.main_camera == "wrist":
        return false
    if drag.is_empty():
        grip = pick(e.position)
        hover = hit(e.position) if grip.is_empty() else ""
        queue_redraw()
    if e is InputEventMouseButton:
        if e.button_index == MOUSE_BUTTON_RIGHT and e.pressed:
            cancel()
        if e.button_index == MOUSE_BUTTON_LEFT:
            if e.pressed and not (hover.is_empty() and grip.is_empty()):
                hold(data.selected if not grip.is_empty() else hover,e.position)
                get_viewport().set_input_as_handled()
                return true
            if not e.pressed and not drag.is_empty():
                pull(e.position,e.ctrl_pressed)
                drop()
                get_viewport().set_input_as_handled()
                return true
    if not drag.is_empty():
        pull(e.position,e.ctrl_pressed)
        queue_redraw()
        get_viewport().set_input_as_handled()
        return true
    return false

func circle(center: Vector3, r: float, color: Color, width: float) -> void:
    var points := PackedVector2Array()
    for i in 49:
        var a := TAU*i/48.0
        points.append(eye.unproject_position(center+Vector3(cos(a),0,sin(a))*r))
    draw_polyline(points,color,width,true)

func _draw() -> void:
    if data.is_empty() or data.main_camera == "wrist" or not data.editable or app.menu.visible:
        return
    for row in data.objects:
        var at := xyz(row.at)
        var tint := PICK if row.id == data.selected else OBJECT
        var strong: bool = row.id == data.selected or row.id == hover
        at.y = data.table
        circle(at,row.radius+0.004,Color(tint,0.95 if strong else 0.4),3 if strong else 1.5)
        if xyz(row.at).y-data.table > 0.045:
            draw_dashed_line(eye.unproject_position(at),eye.unproject_position(xyz(row.at)),Color(tint,0.8),2,5)
    if data.goal != null and (data.selected == "goal" or hover == "goal"):
        circle(xyz(data.goal),data.ring+0.004,Color(GOAL,0.95),3)
    var row = find(data.selected)
    if row != null and row.target and data.grip.shown and drag.is_empty():
        # Both faces the gripper will close on.
        var a := flat(xyz(data.grip.faces[0]))
        var b := flat(xyz(data.grip.faces[1]))
        var out := (a-b).normalized()*16
        for side in [[a,out],[b,-out]]:
            draw_line(side[0]+side[1],side[0],Color.WHITE,3,true)
            draw_circle(side[0],4,Color.WHITE)
    if data.selected == "goal" or drag == "goal":
        # The ring itself looks the same at any angle.
        var ahead := xyz(data.goal_axes[0])
        if drag == "goal" and grip.begins_with("ring"):
            ahead = ahead.rotated(WORLD[2],deg_to_rad(start.turn))
        var from := ghost if drag == "goal" else xyz(data.goal)
        draw_line(flat(from),flat(from+ahead*data.ring),GOAL,3,true)
    if not drag.is_empty():
        var r: float = data.ring if drag == "goal" else find(drag).radius
        var base := ghost
        if drag != "goal":
            base.y = data.table
        circle(base,r,GOAL if drag == "goal" else PICK,3)
        draw_dashed_line(flat(spot(drag)),flat(ghost),PICK,2,7)
        if not grip.is_empty():
            outline(grip,start.at if grip.begins_with("ring") else ghost,start.way,true)
        var words := "%s  %+.1f°" % ["XYZ"[start.i],start.turn] if grip.begins_with("ring") else "%.1f mm" % (travel.length()*1000)
        draw_string(app.font,flat(ghost)+Vector2(24,-28),words,HORIZONTAL_ALIGNMENT_LEFT,-1,22,Color.WHITE)
    elif not data.selected.is_empty():
        for key in handles(data.selected):
            outline(key,spot(data.selected),axes(data.selected),key == grip)

func outline(key: String, at: Vector3, way: Array, strong: bool) -> void:
    var line := shape(key,at,way)
    if line.size() < 2:
        return
    var i := int(key.right(1))
    var color: Color = Color.WHITE if strong else TINT[i]
    if key.begins_with("plane"):
        if absf((line[1]-line[0]).cross(line[2]-line[0])) > 4:
            draw_colored_polygon(line,Color(color,0.55 if strong else 0.35))
    elif key.begins_with("ring"):
        draw_polyline(line,color,4 if strong else 2.5,true)
    else:
        var d := (line[1]-line[0]).normalized()
        var n := d.orthogonal()
        draw_line(line[0],line[1]-d*10,color,4 if strong else 3,true)
        draw_colored_polygon(PackedVector2Array([line[1],line[1]-d*15+n*7,line[1]-d*15-n*7]),color)
        draw_string(app.font,line[1]+d*14+Vector2(-5,6),"XYZ"[i],HORIZONTAL_ALIGNMENT_LEFT,-1,16,color)
