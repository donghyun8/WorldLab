extends CanvasLayer

# Lives above the 3D worlds. Never attached to a sensor viewport.
const ROOMS = ["explore","build","sensor","capture","dataset","deploy","gravity","robot","bench"]
const TITLES = ["자유 탐험","물체 배치","센서 카메라","자동 수집","데이터셋","물체 검출","중력 실험","로봇 조작","통합 작업대"]
const DESCRIPTIONS = [
    "WASD 이동   ·   Q/E 높이 조절","드래그로 이동하고 회전하기","RGB · 깊이 · 물체 ID 촬영",
    "대상과 촬영 조건 정하기","수집한 이미지와 라벨 살펴보기","카메라에 모델 예측 표시하기",
    "낙하 · 마찰 · 쌓기 실험","직접 조작하거나 학습 모델로 실행하기","물체 배치 · 저장 · 실행 · 기록"]
const SAVE = "user://studio_audio.cfg"
const TEAL = Color("83edcf")
const PAPER = Color("eef7ff")
const MUTED = Color("aec5d4")
var current := "explore"
var go := ""
var busy := false
var menu := Control.new()
var chip := Button.new()
var buttons: Array[Button] = []
var message := Label.new()
var music := AudioStreamPlayer.new()
var mute := Button.new()
var volume := HSlider.new()
var level := Label.new()
var font := SystemFont.new()
var muted := false
var old_mouse := Input.MOUSE_MODE_VISIBLE
var active_finder
var settings := ConfigFile.new()
var hint := Label.new()
var hint_until := 0
var shortcuts := HBoxContainer.new()
var action_button: Button
var main_button: Button
var inset_button: Button
var nearby := Label.new()
var point_to := ""
var cover := CanvasLayer.new()
var still := TextureRect.new()
const STATIONS = {
    "target_12":"build", "arm_mockup_16":"robot", "sensor_head_17":"sensor",
    "sensor_head_19":"sensor", "station_35":"dataset", "station_36":"deploy"
}

func box(color: Color, radius: int = 12) -> StyleBoxFlat:
    var s := StyleBoxFlat.new()
    s.bg_color = color
    s.set_corner_radius_all(radius)
    return s

func label(parent: Node, node: Label, text: String, x: int, y: int, size: int, color: Color) -> Label:
    node.position = Vector2(x,y)
    node.text = text
    node.add_theme_font_override("font",font)
    node.add_theme_font_size_override("font_size",size)
    node.add_theme_color_override("font_color",color)
    node.mouse_filter = Control.MOUSE_FILTER_IGNORE
    parent.add_child(node)
    return node

func button(parent: Node, node: Button, text: String, bounds: Rect2, action: Callable) -> void:
    node.position = bounds.position
    node.size = bounds.size
    node.text = text
    node.focus_mode = Control.FOCUS_NONE
    node.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
    node.add_theme_font_override("font",font)
    node.add_theme_font_size_override("font_size",21)
    node.add_theme_color_override("font_color",PAPER)
    node.add_theme_stylebox_override("normal",box(Color("233f50")))
    node.add_theme_stylebox_override("hover",box(Color("29685f")))
    node.add_theme_stylebox_override("pressed",box(Color("1a504d")))
    node.pressed.connect(action)
    parent.add_child(node)

func _ready() -> void:
    layer = 80
    font.font_names = PackedStringArray(["Malgun Gothic","Noto Sans CJK KR","Apple SD Gothic Neo"])
    button(self,chip,"",Rect2(1060,40,346,52),toggle)
    label(self,hint,"",0,123,24,PAPER)
    hint.size = Vector2(1920,50)
    hint.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
    hint.add_theme_stylebox_override("normal",box(Color("0b1d2be0"),0))
    hint.hide()
    add_child(shortcuts)
    shortcuts.position = Vector2(48,864)
    shortcuts.add_theme_constant_override("separation",10)
    label(self,nearby,"",745,883,22,PAPER)
    nearby.size = Vector2(430,54)
    nearby.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
    nearby.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
    nearby.add_theme_stylebox_override("normal",box(Color("0a2536eb")))
    nearby.hide()
    add_child(menu)
    menu.hide()
    var shade := ColorRect.new()
    shade.size = Vector2(1920,1080)
    shade.color = Color("04131fcc")
    menu.add_child(shade)
    var page := Panel.new()
    page.position = Vector2(310,104)
    page.size = Vector2(1300,870)
    page.add_theme_stylebox_override("panel",box(Color("102634"),24))
    menu.add_child(page)
    label(page,Label.new(),"W O R L D L A B     /     STUDIO  01",48,32,18,TEAL)
    label(page,Label.new(),"작업 공간",46,66,40,PAPER)
    label(page,Label.new(),"숫자 키 또는 클릭으로 이동합니다. 실험실마다 물리 상태는 별도로 유지됩니다.",48,131,21,MUTED)
    button(page,Button.new(),"돌아가기    Esc",Rect2(1048,50,200,54),toggle)
    for i in ROOMS.size():
        var tile := Button.new()
        button(page,tile,"",Rect2(48+406*(i%3),186+144*floori(i/3.0),390,128),choose.bind(ROOMS[i]))
        label(tile,Label.new(),str(i+1),22,23,22,TEAL)
        label(tile,Label.new(),TITLES[i],63,17,27,PAPER)
        label(tile,Label.new(),DESCRIPTIONS[i],22,74,20,MUTED)
        buttons.append(tile)
    label(page,message,"",48,621,20,Color("ffba77"))
    label(page,Label.new(),"배경 음악    /    Quiet Circuit",48,684,22,PAPER)
    button(page,mute,"",Rect2(440,676,190,52),toggle_sound)
    volume.position = Vector2(674,687)
    volume.size = Vector2(429,32)
    volume.max_value = 100
    volume.step = 1
    volume.focus_mode = Control.FOCUS_NONE
    page.add_child(volume)
    label(page,level,"",1137,683,23,TEAL)
    label(page,Label.new(),"F1   메뉴 열기      ·      F8   음악 켜기 / 끄기",48,788,19,MUTED)
    button(page,Button.new(),"게임 종료",Rect2(1048,778,200,54),choose.bind("quit"))
    # Holds the last frame while an edited bench is rebuilt behind it.
    cover.layer = 90
    cover.visible = false
    still.size = Vector2(1920,1080)
    still.mouse_filter = Control.MOUSE_FILTER_IGNORE
    cover.add_child(still)
    add_child(cover)
    add_child(music)
    settings.load(SAVE)
    muted = settings.get_value("sound","muted",false)
    volume.value = settings.get_value("sound","level",25)
    var stream := AudioStreamOggVorbis.load_from_file("res://quiet_circuit.ogg")
    if stream:
        stream.loop = true
        music.stream = stream
    volume.value_changed.connect(func(_v): update_sound())
    update_sound()

func update_sound() -> void:
    settings.set_value("sound","level",volume.value)
    settings.set_value("sound","muted",muted)
    settings.save(SAVE)
    mute.text = "음악 켜기   F8" if muted else "음악 끄기   F8"
    level.text = "%d %%" % int(volume.value)
    music.volume_db = linear_to_db(maxf(volume.value / 100.0,0.0001))
    if music.stream != null:
        if not music.playing:
            music.play()
        music.stream_paused = muted or volume.value == 0

func toggle_sound() -> void:
    muted = not muted
    update_sound()
    if not menu.visible:
        tip("음악 꺼짐" if muted else "음악 켜짐    ·    %d %%" % int(volume.value))

func tip(text: String) -> void:
    hint.text = text
    hint_until = Time.get_ticks_msec() + 3200

func _process(_delta: float) -> void:
    hint.visible = not menu.visible and Time.get_ticks_msec() < hint_until

func toggle() -> void:
    if busy or not is_instance_valid(active_finder):
        return
    if menu.visible:
        menu.hide()
        Input.mouse_mode = old_mouse
        return
    if "collection_ui" in active_finder and active_finder.collection_ui != null:
        tip("현재 패널을 Esc로 닫은 뒤 메뉴를 열 수 있습니다.")
        return
    if current=="bench" and active_finder.desk:
        if active_finder.desk.data.recording or active_finder.desk.data.checking:
            tip("기록이나 경로 검사가 끝난 뒤 메뉴를 열 수 있습니다.   R   취소")
            return
        active_finder.desk.cancel()
    if current=="robot" and active_finder.desk:
        if active_finder.desk.data.get("job",{}).get("busy",false):
            tip("진행 중인 GPU 작업을 먼저 취소해 주세요.")
            return
        active_finder.desk.cancel()
    old_mouse = Input.mouse_mode
    Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
    active_finder.mouse = Vector2.ZERO
    if "picking" in active_finder and active_finder.picking:
        active_finder.picking = false
        active_finder.events.append(["release"])
    for i in ROOMS.size():
        buttons[i].add_theme_stylebox_override("normal",box(Color("176257") if ROOMS[i]==current else Color("203d4e")))
    message.text = "물리·로봇 실험은 다른 공간으로 이동하면 일시정지됩니다."
    menu.show()

func choose(room: String) -> void:
    if busy or not menu.visible:
        return
    if room == current:
        toggle()
        return
    go = room
    busy = true
    message.text = "불러오는 중…"

func uncover() -> void:
    cover.visible = false

func enter(room: String, notice: String) -> void:
    if room == current and room == "bench":
        still.texture = ImageTexture.create_from_image(get_viewport().get_texture().get_image())
        cover.visible = true
    current = room
    active_finder = null
    hint_until = 0
    if notice != "":
        tip(notice)

func prompt(finder) -> void:
    point_to = ""
    if current == "explore" and not menu.visible:
        var host = finder.get_parent()
        var eye: Camera3D = host.preview
        var distance := 195.0
        for id in STATIONS:
            if not host.nodes.has(id):
                continue
            var node: MeshInstance3D = host.nodes[id]
            var center := node.to_global(node.get_aabb().get_center())
            if eye.is_position_behind(center) or eye.global_position.distance_to(center) > 3.5:
                continue
            var delta := eye.unproject_position(center).distance_to(Vector2(960,540))
            if delta < distance:
                point_to = STATIONS[id]
                distance = delta
    nearby.visible = not point_to.is_empty()
    if nearby.visible:
        nearby.text = "F    /    " + TITLES[ROOMS.find(point_to)] + " 열기"

func quick(key: Key, text: String) -> Button:
    var item := Button.new()
    button(shortcuts,item,text,Rect2(),func():
        if not menu.visible and not busy and is_instance_valid(active_finder):
            active_finder.play_key(key))
    item.custom_minimum_size = Vector2(195,56)
    return item

func robot_buttons(data: Dictionary) -> void:
    if not is_instance_valid(main_button):
        return
    action_button.text = "자동 파지" if data.active.is_empty() else "다음 배치"
    main_button.text = "메인   ·   " + ("고정" if data.main_camera=="preview" else "손목")
    inset_button.text = "보조   ·   " + ("고정" if data.inset_camera=="preview" else "손목")

func attach(finder) -> void:
    active_finder = finder
    menu.hide()
    busy = false
    get_window().title = "WorldLab   |   Studio 01"
    if "editing" in finder:
        finder.editing = current not in ["explore","sensor"]
        finder.mounted = current == "sensor"
        Input.mouse_mode = Input.MOUSE_MODE_VISIBLE if finder.editing else Input.MOUSE_MODE_CAPTURED
        if current in ["capture","dataset","deploy"]:
            finder.events.append([{"capture":"panel","dataset":"inventory","deploy":"deploy"}[current]])
    else:
        Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
    for item in shortcuts.get_children():
        item.queue_free()
    shortcuts.visible = not ("editing" in finder)
    if shortcuts.visible:
        quick(KEY_SPACE,"실행 / 정지")
        quick(KEY_N,"한 단계")
        quick(KEY_R,"처음부터")
        if current == "gravity":
            quick(KEY_TAB,"물체 선택")
        else:
            action_button = quick(KEY_P,"")
            action_button.visible = current == "robot"
            quick(KEY_C,"화면 맞바꾸기")
            main_button = quick(KEY_M,"")
            inset_button = quick(KEY_V,"")
            robot_buttons(finder.desk.data)
        finder.tips.text = finder.tips.text.replace("ESC   Exit","F1   Menu")
    else:
        finder.captions.guide.text = finder.captions.guide.text.replace("Esc   Quit","F1   Menu")

func intercept(e: InputEvent, finder) -> bool:
    if e is InputEventKey and e.pressed and not e.echo:
        if e.keycode == KEY_F and not menu.visible and not point_to.is_empty() and current=="explore":
            toggle()
            choose(point_to)
            return true
        if e.keycode == KEY_F8:
            toggle_sound()
            return true
        if e.keycode == KEY_F1 or (e.keycode == KEY_ESCAPE and (menu.visible or not ("collection_ui" in finder and finder.collection_ui != null))):
            toggle()
            return true
        if menu.visible and e.keycode >= KEY_1 and e.keycode <= KEY_9:
            choose(ROOMS[e.keycode - KEY_1])
            return true
    if menu.visible:
        return true
    if e is InputEventMouseButton and chip.visible and Input.mouse_mode == Input.MOUSE_MODE_VISIBLE and chip.get_global_rect().has_point(e.position):
        return e.pressed or not ("picking" in finder and finder.picking)
    return false

func annotate(info: Dictionary, finder) -> void:
    var panel: bool = "collection_ui" in finder and finder.collection_ui != null
    if "editing" in finder and not panel:
        current = "build" if finder.editing else ("sensor" if finder.mounted else "explore")
    prompt(finder)
    chip.visible = not panel and not menu.visible
    chip.text = "F1    실험 메뉴    /    "+TITLES[ROOMS.find(current)]
    info.studio = {"route":go, "menu":menu.visible, "mode":current, "music":music.playing and not music.stream_paused,"cap":Engine.max_fps}
    go = ""
    if menu.visible:
        info.move = [0,0,0]
        info.look = [0,0]
        info.commands = []
