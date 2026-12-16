extends "res://finder.gd"

var events := []
var detail := Label.new()
var legend := Label.new()
var footer := Label.new()
const KEYS = {
    KEY_TAB:"select",KEY_SPACE:"play",KEY_N:"step",KEY_R:"reset",
    KEY_A:"-x",KEY_D:"+x",KEY_S:"-y",KEY_W:"+y",KEY_Q:"-z",KEY_E:"+z",
    KEY_X:"rx",KEY_Y:"ry",KEY_Z:"rz",KEY_MINUS:"mass-",KEY_EQUAL:"mass+",
    KEY_BRACKETLEFT:"mu-",KEY_BRACKETRIGHT:"mu+",KEY_F:"friction"
}

func setup(settings: Dictionary) -> void:
    automatic = settings.auto
    mounted = true
    add_child(bottom)
    var ink := Color("102534ed")
    var accent := Color("ff9848")
    _panel(Vector2(40,38),Vector2(423,67),ink,self)
    _panel(Vector2(40,38),Vector2(6,67),accent,self)
    _text(title,Vector2(64,54),24)
    title.text = "WorldLab     /     PHYSICS    01"
    _panel(Vector2(40,117),Vector2(423,316),ink,self)
    _text(status,Vector2(64,134),22)
    status.modulate = accent
    _text(detail,Vector2(64,178),19)
    _panel(Vector2(40,951),Vector2(1840,91),ink,self)
    _text(tips,Vector2(64,962),20)
    _text(footer,Vector2(64,999),19)
    footer.modulate = Color("7fede1")
    tips.text = "TAB   Select       A D / S W / Q E   XYZ       X Y Z   Rotate   (+ Shift to reverse)       - / =   Mass       F   Friction axis       [ / ]   Edit friction       1 2 3   Sensor       ESC   Exit"
    add_child(edges)
    _panel(Vector2(1548,38),Vector2(332,291),ink,edges)
    screen.position = Vector2(1554,44)
    screen.size = Vector2(320,240)
    screen.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    edges.add_child(screen)
    _text(legend,Vector2(1564,290),17)

func handle(e: InputEvent) -> void:
    if automatic and e is InputEventMouseButton and e.pressed and e.button_index == MOUSE_BUTTON_LEFT:
        clicked = shown.get("mounted",false)
    if e is InputEventKey and e.pressed and not e.echo:
        if e.keycode == KEY_ESCAPE:
            closing = true
        elif e.keycode in [KEY_1,KEY_2,KEY_3]:
            selected = e.keycode-KEY_1
            if not textures.is_empty():
                screen.texture = textures[selected]
        elif KEYS.has(e.keycode):
            var cmd: String = KEYS[e.keycode]
            events.append(cmd+"-" if cmd.begins_with("r") and cmd.length()==2 and e.shift_pressed else cmd)

func controls() -> Dictionary:
    var result := {"commands":events,"quit":closing}
    events = []
    return result

func poll_physics(ui: Dictionary) -> Dictionary:
    refresh(ui)
    return controls()

func start(settings: Dictionary) -> void:
    config = settings
    refresh(settings.physical)

func refresh(ui: Dictionary) -> void:
    if automatic and ui.get("key","") != "":
        play_key(OS.find_keycode_from_string(ui.key))
    status.text = "%s     /     %s ms" % [ui.state,ui.ms]
    detail.text = ui.detail
    footer.text = "SPACE   Run / Pause        N   Single step        R   Reset                  " + ui.message
    legend.text = "SENSOR     /     " + NAMES[selected]
