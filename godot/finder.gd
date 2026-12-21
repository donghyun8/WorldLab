extends CanvasLayer

# Only one sensor set exists. This layer holds GPU texture references and input,
# never a second scene or independent physics/pose state.
var mounted := false
var selected := 0
var clicked := false
var closing := false
var mouse := Vector2.ZERO
var screen := TextureRect.new()
var edges := Control.new()
var title := Label.new()
var status := Label.new()
var tips := Label.new()
var notice_until := 0
var shown := {}
var shot := {}
var config := {}
var textures := []
var automatic := false
var bottom := Control.new()
var recording_reads := 0
var viewport_size := Vector2.ZERO
const NAMES = ["RGB", "DEPTH   /   0 – 10 m", "INSTANCE ID"]

func _panel(pos: Vector2, extent: Vector2, color: Color, parent: Node) -> void:
    var bar := ColorRect.new()
    bar.position = pos
    bar.size = extent
    bar.color = color
    bar.mouse_filter = Control.MOUSE_FILTER_IGNORE
    parent.add_child(bar)

func _text(label: Label, pos: Vector2, size: int) -> void:
    label.position = pos
    label.add_theme_font_size_override("font_size",size)
    label.add_theme_color_override("font_shadow_color",Color(0,0,0,0.65))
    add_child(label)

func setup(settings: Dictionary) -> void:
    automatic = settings.auto
    if not automatic:
        Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
    var vp := get_viewport()
    viewport_size = vp.get_visible_rect().size
    var c := viewport_size * 0.5
    var ink := Color("112533e8")
    var accent := Color("ff9146")
    _panel(Vector2(36,36),Vector2(263,48),ink,self)
    _panel(Vector2(36,36),Vector2(5,48),accent,self)
    _text(title, Vector2(55,46),19)
    add_child(bottom)
    _panel(Vector2(36,viewport_size.y-78),Vector2(502,44),ink,bottom)
    _text(tips,Vector2(53,viewport_size.y-69),17)
    _panel(c-Vector2(2,2),Vector2(4,4),Color.WHITE,self)
    add_child(edges)
    var wh := Vector2(1280,960)
    if viewport_size.y < 1060:
        wh = Vector2(640,480)
    var origin := (viewport_size-wh)*.5
    _panel(origin-Vector2(5,5),wh+Vector2(10,10),ink,edges)
    screen.position = origin
    screen.size = wh
    screen.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
    screen.texture_filter = CanvasItem.TEXTURE_FILTER_NEAREST
    edges.add_child(screen)
    for off in [Vector2(-5,-5), Vector2(wh.x-39,-5),Vector2(-5,wh.y),Vector2(wh.x-39,wh.y)]:
        _panel(origin+off,Vector2(44,5),accent,edges)
    _text(status,Vector2(viewport_size.x-284,47),21)
    tips.reparent(bottom)
    edges.hide()

func _input(e: InputEvent) -> void:
    if not automatic:
        if get_parent().studio != null and get_parent().studio.intercept(e, self):
            return
        handle(e)

func handle(e: InputEvent) -> void:
    if e is InputEventMouseMotion:
        mouse += e.screen_relative
    if e is InputEventMouseButton and e.pressed and e.button_index == MOUSE_BUTTON_LEFT:
        shutter()
    if e is InputEventKey and e.pressed and not e.echo:
        match e.keycode:
            KEY_C: mounted = not mounted
            KEY_1, KEY_2, KEY_3: selected = e.keycode - KEY_1
            KEY_ESCAPE: closing = true

func shutter() -> void:
    if shown.get("mounted",false) and not clicked:
        clicked = true
        notify("SAVING ...")

func notify(text: String) -> void:
    status.text = text
    status.modulate = Color("ffad69") if text.contains("FAIL") else Color.WHITE
    notice_until = Time.get_ticks_msec()+1800

func controls() -> Dictionary:
    var m := mouse
    mouse = Vector2.ZERO
    var axes := Vector3.ZERO
    if not automatic:
        axes = Vector3(int(Input.is_key_pressed(KEY_D))-int(Input.is_key_pressed(KEY_A)),
                       int(Input.is_key_pressed(KEY_E))-int(Input.is_key_pressed(KEY_Q)),
                       int(Input.is_key_pressed(KEY_W))-int(Input.is_key_pressed(KEY_S)))
    return {"move":[axes.x,axes.y,axes.z],"look":[m.x,m.y],"quit":closing}

# Deterministic tours exercise the same input handlers as the player.
func play_click() -> void:
    var event := InputEventMouseButton.new()
    event.pressed = true
    event.button_index = MOUSE_BUTTON_LEFT
    handle(event)

func play_key(code: Key) -> void:
    var event := InputEventKey.new()
    event.pressed = true
    event.keycode = code
    handle(event)

func start(settings: Dictionary) -> void:
    config = settings
    if automatic:
        if mounted != config.mounted:
            play_key(KEY_C)
        if selected != int(config.mode):
            play_key([KEY_1,KEY_2,KEY_3][int(config.mode)])
    edges.visible = mounted
    if mounted and not textures.is_empty():
        screen.texture = textures[selected]
    if config.notice:
        notify(config.notice)
    if Time.get_ticks_msec()>notice_until:
        status.text = ""
    title.text = NAMES[selected] if mounted else "WorldLab    /    Studio 01"
    bottom.position = Vector2(660,21) if mounted else Vector2.ZERO
    tips.text = "1   RGB      2   Z      3   ID       LMB   Capture       C   Exit" if mounted else "WASD   Move       Q / E   Height       C   Camera       Esc   Quit"

func bind_views(sensor) -> void:
    var rgb: ViewportTexture = sensor.views.rgb.get_texture()
    textures.append(rgb)
    for key in ["depth","instance_id"]:
        var tex := Texture2DRD.new()
        tex.texture_rd_rid = sensor.effects[key].display
        textures.append(tex)
    screen.texture = textures[selected]

func release() -> void:
    for i in range(1,textures.size()):
        textures[i].texture_rd_rid = RID()

func record() -> void:
    if config.get("dump","") == "":
        return
    # Explicit evidence recorder only. Never enabled during performance trials.
    var img := get_viewport().get_texture().get_image()
    recording_reads += 1
    var file: String = config.dump
    var err := img.save_png(file) if file.ends_with(".png") else img.save_jpg(file,.94)
    if err != OK:
        push_error("screenshot failed")
