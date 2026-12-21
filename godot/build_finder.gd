extends "res://finder.gd"

# Canvas-only UI. No geometry copies, physics bodies or sensor materials.
var editing := true
var collection_ui
var deploying := false
var board := Control.new()
var picking := false
var events := []
var regions := []
var captions := {}
var tiles := {}
var info := {}
var until := 0
var message := ""
var pointer := Vector2(-1,-1)
var overlay := Control.new()
const INK := Color("102431f5")
const TILE := Color("233e4d")
const MUTED := Color("a6c1ca")
const CYAN := Color("71e7cf")
const GOLD := Color("ffad64")
const PAPER := Color("f1f6f5")
const PANEL := Rect2(1500,38,382,1004)

func label(key: String, text: String, x: int, y: int, size: int, color: Color, width: int=0) -> void:
    var item := Label.new()
    item.text = text
    item.position = Vector2(x,y)
    item.add_theme_color_override("font_color",color)
    item.add_theme_font_size_override("font_size",size)
    item.mouse_filter = Control.MOUSE_FILTER_IGNORE
    if width > 0:
        item.size.x = width
        item.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
    captions[key] = item
    board.add_child(item)

func tile(key: String, text: String, x: int, y: int, w: int, h: int, color: Color=TILE) -> void:
    var area := Rect2(x,y,w,h)
    regions.append([area,key])
    _panel(area.position,area.size,color,board)
    tiles[key] = board.get_child(-1)
    label(key,text,x,y+(h-26)/2,18,PAPER,w)

func setup(settings: Dictionary) -> void:
    super.setup(settings)
    get_window().title = "WorldLab   |   Build Mode"
    add_child(board)
    board.add_child(overlay)
    overlay.draw.connect(draw_selection)
    _panel(Vector2(36,38),Vector2(378,62),INK,board)
    _panel(Vector2(36,38),Vector2(6,62),GOLD,board)
    label("brand","WorldLab",59,53,23,PAPER)
    tile("panel","G    Auto Capture",434,38,205,62,Color("16675f"))
    tile("inventory","I    Dataset",653,38,162,62,Color("25485a"))
    tile("deploy","P    Model",829,38,162,62,Color("25485a"))
    label("room","STUDIO 01     /     BUILD",198,58,16,CYAN)
    _panel(PANEL.position,PANEL.size,INK,board)
    _panel(PANEL.position,Vector2(382,4),CYAN,board)
    label("hdr","OBJECTS",1526,64,16,MUTED)
    label("qty","%02d" % settings.bench.names.size(),1821,63,18,CYAN)
    for i in settings.bench.names.size():
        tile("item"+str(i),settings.bench.names[i],1525,99+i*47,332,40)
    label("entity","",1526,302,21,PAPER)
    label("details","",1526,337,16,MUTED)
    _panel(Vector2(1525,378),Vector2(332,1),Color("3a5564"),board)
    label("modeLabel","WORLD AXES",1526,401,16,MUTED)
    tile("move","Move",1525,437,162,46)
    tile("rotate","Rotate",1695,437,162,46)
    for i in 3:
        var y := 506+54*i
        label("axis"+str(i),["X","Y","Z"][i],1532,y+5,21,[GOLD,CYAN,Color("83bdff")][i])
        label("value"+str(i),"",1572,y+5,20,PAPER)
        tile("minus"+str(i),"−",1747,y,50,41)
        tile("plus"+str(i),"+",1807,y,50,41)
    label("step","",1527,683,18,MUTED)
    tile("fine","Fine",1747,674,110,40)
    _panel(Vector2(1525,736),Vector2(332,1),Color("3a5564"),board)
    label("speed","",1526,763,18,PAPER)
    tile("slower","−",1747,754,50,41)
    tile("faster","+",1807,754,50,41)
    tile("stop","Stop spin",1525,814,162,40)
    tile("land","On mat",1695,814,162,40)
    tile("home","Reset object",1525,866,332,42)
    tile("save","Save   F5",1525,932,162,48,Color("16675f"))
    tile("load","Load   F9",1695,932,162,48)
    label("hint","",1526,995,16,GOLD)
    _panel(Vector2(36,978),Vector2(1300,64),INK,board)
    label("guide","LMB   Pick / drag       RMB   Look       WASD   Fly       Tab   Cycle       F   Focus       B   Explore       C   Sensor       Esc   Quit",59,996,19,PAPER)
    if not automatic:
        Input.mouse_mode = Input.MOUSE_MODE_VISIBLE

func draw_selection() -> void:
    if info.is_empty() or not editing:
        return
    var host = get_parent()
    var cam: Camera3D = host.preview
    var node: MeshInstance3D = host.nodes[info.id]
    var box := node.mesh.get_aabb().grow(.006)
    var points := []
    for i in 8:
        var p := node.to_global(box.get_endpoint(i))
        if cam.is_position_behind(p):
            return
        points.append(cam.unproject_position(p))
    for i in 8:
        for k in [1,2,4]:
            if i & k:
                continue
            var a: Vector2 = points[i]
            var b: Vector2 = points[i+k]
            overlay.draw_line(a,b,Color("142530a0"),4,true)
            overlay.draw_line(a,b,CYAN,2,true)
    var center := cam.unproject_position(node.global_position)
    overlay.draw_circle(center,6,Color("102431"))
    overlay.draw_circle(center,4,GOLD)

func push_ray(op: String, point: Vector2) -> void:
    var cam: Camera3D = get_parent().preview
    var pos := cam.project_ray_origin(point)
    var ray := cam.project_ray_normal(point)
    var event := [op,[pos.x,pos.y,pos.z],[ray.x,ray.y,ray.z]]
    if op=="drag" and not events.is_empty() and events.back()[0]=="drag":
        events.pop_back()
    events.append(event)

func handle(e: InputEvent) -> void:
    if collection_ui!=null:
        if e is InputEventKey and e.pressed and e.keycode==KEY_ESCAPE:
            collection_ui.submit("back")
        elif deploying and e is InputEventKey and e.pressed and e.keycode==KEY_F9:
            events.append(["load"])
        elif deploying and e is InputEventMouseMotion and e.button_mask & MOUSE_BUTTON_MASK_RIGHT:
            mouse += e.screen_relative
        return
    if e is InputEventKey and e.pressed and not e.echo:
        if e.keycode==KEY_B or (editing and e.keycode==KEY_C):
            editing = not editing
            picking = false
            mouse = Vector2.ZERO
            mounted = e.keycode==KEY_C
            if not automatic:
                Input.mouse_mode = Input.MOUSE_MODE_VISIBLE if editing else Input.MOUSE_MODE_CAPTURED
            return
        if editing:
            match e.keycode:
                KEY_TAB: events.append(["cycle"])
                KEY_P: events.append(["deploy"])
                KEY_I: events.append(["inventory"])
                KEY_G: events.append(["panel"])
                KEY_F5: events.append(["save"])
                KEY_F9: events.append(["load"])
                KEY_F: events.append(["focus"])
                KEY_M: events.append(["move"])
                KEY_R: events.append(["rotate"])
                KEY_ESCAPE: closing = true
    if not editing:
        super.handle(e)
        return
    if e is InputEventMouseButton and e.button_index==MOUSE_BUTTON_LEFT:
        if not e.pressed:
            picking = false
            events.append(["release"])
            return
        for region in regions:
            if region[0].has_point(e.position):
                events.append([region[1]])
                return
        if not PANEL.has_point(e.position) and e.position.y<978:
            picking = true
            push_ray("pick",e.position)
    if e is InputEventMouseMotion:
        pointer = e.position
        if picking and not PANEL.has_point(pointer):
            push_ray("drag",pointer)
        elif e.button_mask & MOUSE_BUTTON_MASK_RIGHT:
            mouse += e.screen_relative

func controls() -> Dictionary:
    var state := super.controls()
    if collection_ui!=null and (not deploying or get_viewport().gui_get_focus_owner() is LineEdit):
        state["move"]=[0,0,0]
        state["look"]=[0,0]
    if deploying:
        state["model_source"]=collection_ui.last_id
        state["pinned"]=collection_ui.frames.size()
    state["edits"]=events
    state["editing"]=editing
    events=[]
    return state

# Recorded checks use the same mouse and keyboard handlers as interactive use.
func inject(sample: Array) -> void:
    if sample[0]=="action" and collection_ui!=null:
        var button: Button=collection_ui.actions[sample[1]]
        if not button.disabled:
            button.pressed.emit()
    elif sample[0]=="field" and collection_ui!=null:
        var field=collection_ui.fields[sample[1]]
        if field is Button:
            field.pressed.emit()
        else:
            field.text=sample[2]
    elif sample[0]=="key":
        play_key(int(sample[1]))
    elif sample[0]=="drag":
        var motion := InputEventMouseMotion.new()
        motion.position=Vector2(sample[1],sample[2])
        handle(motion)
    else:
        var button := InputEventMouseButton.new()
        button.button_index= MOUSE_BUTTON_LEFT
        button.position=Vector2(sample[1],sample[2])
        button.pressed=sample[0]=="down"
        handle(button)

func start(settings: Dictionary) -> void:
    info=settings.bench
    var wanted: bool=info.has("panel") and info.panel.get("deploy",false)
    if deploying!=wanted:
        if collection_ui!=null:
            collection_ui.hide()
            collection_ui.queue_free()
            collection_ui=null
        deploying=wanted
        mounted=false
        edges.modulate.a=1.0
    if info.has("panel"):
        if collection_ui==null:
            picking=false
            var script_path="res://inventory_panel.gd" if info.panel.get("inventory",false) else "res://capture_panel.gd"
            collection_ui=load("res://model_panel.gd" if deploying else script_path).new()
            add_child(collection_ui)
            collection_ui.setup(info)
        collection_ui.refresh(info.panel)
        if deploying:
            mounted=info.panel.status=="running" and info.panel.mode!="offline"
            edges.modulate.a=0.0
    elif collection_ui!=null:
        collection_ui.queue_free()
        collection_ui=null
    if automatic:
        for sample in info.get("input",[]):
            inject(sample)
        settings.mounted=mounted
        settings.mode=selected
    super.start(settings)
    for node in get_children():
        if node!=board and node!=edges and node!=collection_ui:
            node.visible=not editing
    board.visible=editing and collection_ui==null
    if collection_ui!=null:
        return
    if not editing:
        if not mounted:
            tips.text="WASD   Move      B   Build      C   Camera      Esc   Quit" if get_parent().studio == null else "WASD   Move      Q/E   Height      B   Build      C   Camera"
        return
    if not settings.notice.is_empty():
        message=settings.notice
        until=Time.get_ticks_msec()+2200
    for region in regions:
        var key: String=region[1]
        var active: bool=key=="item"+str(int(info.index)) or key==info.tool or (key=="fine" and info.fine)
        var color: Color=Color("16675f") if key=="save" else TILE
        tiles[key].color=CYAN if active else (color.lightened(.14) if region[0].has_point(pointer) else color)
        captions[key].modulate=Color("102431") if active else Color.WHITE
    captions.entity.text=info.id+"   /   #"+str(int(info.instance))
    captions.details.text=info.detail
    for i in 3:
        captions["value"+str(i)].text=info.values[i]
    captions.step.text=info.step
    captions.speed.text=info.speed
    captions.hint.text=message if Time.get_ticks_msec()<until else "Layout 01    /    "+("On disk" if info.saved else "Save to disk")
    overlay.queue_redraw()
