extends "res://finder.gd"

# Telemetry only. Joint targets and all link motion live in Python/MuJoCo.
var console := Control.new()
var keys := []
var axis_labels := []
var bars := []
var drive := Label.new()

func setup(settings: Dictionary) -> void:
    super.setup(settings)
    get_window().title = "WorldLab   |   DOFBOT Pro"
    add_child(console)
    var x := 1590.0
    _panel(Vector2(x,36),Vector2(294,278),Color("102736ec"),console)
    _panel(Vector2(x,36),Vector2(294,4),Color("ff903a"),console)
    _text(drive,Vector2(x+20,54),18)
    drive.reparent(console)
    drive.modulate = Color("91e4df")
    for i in 6:
        var y := 96.0 + i*35
        var text := Label.new()
        _text(text,Vector2(x+20,y),17)
        text.reparent(console)
        axis_labels.append(text)
        _panel(Vector2(x+140,y+10),Vector2(132,4),Color("49606d"),console)
        var bar := ColorRect.new()
        bar.position = Vector2(x+140,y+10)
        bar.color = Color("8ee5de")
        console.add_child(bar)
        bars.append(bar)
    if not automatic:
        _panel(Vector2(960,1002),Vector2(924,44),Color("112533e8"),console)
        var help := Label.new()
        _text(help,Vector2(979,1011),17)
        help.reparent(console)
        help.text = "Space   Auto / Hold     ↑ ↓   Select     ← →   Adjust     R   Home     F   View reset     V   Wrist     H   HUD"
    else:
        bottom.hide()

func handle(e: InputEvent) -> void:
    super.handle(e)
    if e is InputEventKey and e.pressed and not e.echo:
        match e.keycode:
            KEY_SPACE: keys.append("toggle")
            KEY_R: keys.append("home")
            KEY_UP: keys.append("prev")
            KEY_DOWN: keys.append("next")
            KEY_F: keys.append("view")
            KEY_V: keys.append("wrist")
            KEY_H: visible = not visible

func controls() -> Dictionary:
    var state := super.controls()
    state["keys"] = keys
    keys = []
    state["adjust"] = int(Input.is_key_pressed(KEY_RIGHT))-int(Input.is_key_pressed(KEY_LEFT)) if not automatic else 0
    return state

func start(settings: Dictionary) -> void:
    super.start(settings)
    var a: Dictionary = settings.dofbot
    console.visible = not mounted
    if not mounted:
        title.text = "WorldLab   /   DOFBOT Pro"
    drive.text = ("AUTO" if a.running else "HOLD") + "    /    " + ("WRIST" if a.wrist else "JOINTS") + "     %05.2f s" % a.time
    for i in 6:
        var active: bool = not a.running and i == int(a.index)
        axis_labels[i].text = ("J%d" % (i+1) if i < 5 else "GR") + "      %+.1f°" % a.angles[i]
        axis_labels[i].modulate = Color("ffad69") if active else Color.WHITE
        bars[i].size = Vector2(132*clampf(a.fractions[i],0,1),4)
        bars[i].color = Color("ff963e") if active else Color("8ee5de")
