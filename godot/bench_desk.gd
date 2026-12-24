extends Node2D

# Screen-space editor for the integrated bench. Python owns the layout, this only sends requests.
const OBJECT = Color("ffc35c")
const GOAL = Color("79ffac")
const PICK = Color("6eeed6")
const BAD = Color("ff776c")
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
var buttons := {}
var known_files = null

func setup(owner_finder, studio, initial: Dictionary) -> void:
    finder = owner_finder
    app = studio
    var host = finder.get_parent()
    eye = Camera3D.new()
    eye.environment = host.preview.environment
    eye.cull_mask = host.preview.cull_mask
    eye.fov = host.preview.fov
    host.add_child(eye)
    eye.current = true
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
    item(right,"ccw","↺ 15°",Rect2(20,60,140,46),func(): send(["turn",15]))
    item(right,"cw","↻ 15°",Rect2(172,60,140,46),func(): send(["turn",-15]))
    item(right,"up","올리기 20 mm",Rect2(20,116,140,46),func(): send(["lift",20]))
    item(right,"down","내리기 20 mm",Rect2(172,116,140,46),func(): send(["lift",-20]))
    item(right,"target","작업 대상으로",Rect2(20,172,140,46),func(): send(["target"]))
    item(right,"grasp","파지면 바꾸기",Rect2(172,172,140,46),func(): send(["grasp"]))
    item(right,"delete","삭제",Rect2(20,228,292,46),func(): send(["delete"]))
    var low := card(Rect2(1548,657,332,180))
    item(low,"settle","바닥에 안착",Rect2(20,20,140,62),func(): send(["settle"]))
    item(low,"run","실행",Rect2(172,20,140,62),func(): send("pause" if data.editable else "reset"))
    item(low,"record","기록 실행",Rect2(20,96,140,62),func(): send(["cancel"] if data.recording else ["record"]))
    item(low,"desk","모델로 실행",Rect2(172,96,140,62),func(): send(["desk"]))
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

func enable(key: String, on: bool) -> void:
    buttons[key].disabled = not on
    buttons[key].modulate.a = 1.0 if on else 0.4

func send(command) -> void:
    cancel()
    finder.events.append(command)

func flush_events() -> void:
    if app.menu.visible:
        cancel()

func cancel() -> void:
    drag = ""
    hover = ""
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
    for key in ["ccw","cw"]:
        enable(key,on and (goal or row != null))
    for key in ["up","down","delete"]:
        enable(key,on and row != null)
    enable("target",on and row != null and not row.target)
    enable("grasp",on and data.goal != null)
    enable("settle",on and not data.objects.is_empty())
    buttons.run.text = "실행" if data.state == "EDIT_PAUSED" else "정지하고 편집"
    enable("run",data.runnable or (data.state == "SIM_RUNNING" and not data.recording))
    buttons.record.text = "기록 취소" if data.recording else "기록 실행"
    enable("record",data.runnable or data.recording)
    enable("desk",data.transferable)
    if data.checking:
        guide.text = "경로와 충돌을 확인하고 있어요.\nR   취소"
    elif data.recording:
        guide.text = "기록 중에는 멈추거나 편집할 수 없어요."
    elif data.state == "SIM_RUNNING":
        guide.text = "실행이 끝났어요.   R   편집으로\n모델로 실행을 바로 눌러도 돼요." if data.transferable else "실행 중에는 편집할 수 없어요.\nR   실행 전 배치로 돌아가기"
    elif data.main_camera == "wrist":
        guide.text = "메인을 고정 시점으로 바꾸면\n물체를 옮길 수 있어요."
    else:
        guide.text = "물체나 초록 링을 드래그하세요.\n물리는 실행과 안착에서만 움직여요."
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

func handle(e: InputEvent) -> bool:
    if e is InputEventKey:
        return not drag.is_empty()
    if not e is InputEventMouse or not data.editable or data.main_camera == "wrist":
        return false
    if drag.is_empty():
        hover = hit(e.position)
        queue_redraw()
    if e is InputEventMouseButton:
        if e.button_index == MOUSE_BUTTON_RIGHT and e.pressed:
            cancel()
        if e.button_index == MOUSE_BUTTON_LEFT:
            if e.pressed and not hover.is_empty():
                drag = hover
                ghost = spot(drag)
                offset = ghost-ray(e.position,ghost.y)
                get_viewport().set_input_as_handled()
                return true
            if not e.pressed and not drag.is_empty():
                var id := drag
                ghost = ray(e.position,ghost.y)+offset
                if ghost.distance_to(spot(id)) < 0.002:
                    send(["select",id])
                else:
                    send(["move",id,[ghost.x,ghost.y,ghost.z]])
                get_viewport().set_input_as_handled()
                return true
    if not drag.is_empty():
        ghost = ray(e.position,ghost.y)+offset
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
    if not drag.is_empty():
        var r: float = data.ring if drag == "goal" else find(drag).radius
        circle(ghost,r,GOAL if drag == "goal" else PICK,4)
        draw_dashed_line(eye.unproject_position(spot(drag)),eye.unproject_position(ghost),PICK,2,7)
