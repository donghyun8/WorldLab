extends "res://physical_finder.gd"

const COMMANDS = {KEY_TAB:"select",KEY_SPACE:"pause",KEY_N:"step",KEY_R:"reset",KEY_P:"pick",
    KEY_C:"camera",KEY_J:"joint",KEY_MINUS:"minus",KEY_EQUAL:"plus",
    KEY_G:"grip",KEY_A:"-x",KEY_D:"+x",KEY_S:"-y",KEY_W:"+y",KEY_Q:"-z",KEY_E:"+z"}

var desk

func setup(settings: Dictionary) -> void:
    super.setup(settings)
    if settings.omx.has("lab"):
        desk = load("res://bench_desk.gd" if settings.omx.lab.has("bench") else "res://robot_desk.gd").new()
        add_child(desk)
        desk.setup(self,get_parent().studio,settings.omx.lab)
        screen.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
        screen.tooltip_text = "클릭해서 메인 화면과 맞바꾸기  (C)"
        screen.gui_input.connect(func(e):
            if e is InputEventMouseButton and e.button_index==MOUSE_BUTTON_LEFT and e.pressed:
                play_key(KEY_C))
    title.text = "WorldLab     /     OMX-F    01"
    tips.text = "TAB   Select OMX-F     J   Joint    - / =   Adjust     A D / S W / Q E   TCP XYZ     G   Gripper     C   Camera     1 2 3   RGB / Z / ID     ESC   Exit"

func handle(e: InputEvent) -> void:
    if desk and desk.handle(e):
        return
    if desk and e is InputEventKey and e.pressed and not e.echo and e.keycode in [KEY_M,KEY_V]:
        events.append("main_view" if e.keycode==KEY_M else "inset_view")
    elif e is InputEventKey and e.pressed and not e.echo and COMMANDS.has(e.keycode):
        events.append(COMMANDS[e.keycode])
    else:
        super.handle(e)

func controls() -> Dictionary:
    if desk:
        desk.flush_events()
    return super.controls()

func refresh(ui: Dictionary) -> void:
    if automatic and ui.get("key","") != "":
        play_key(OS.find_keycode_from_string(ui.key))
    status.text = ui.state
    detail.text = ui.detail
    footer.text = "P   Pick and place       SPACE   Run / Pause       N   Step       R   Reset           " + ui.message
    if desk:
        desk.refresh(ui.lab)
        tips.text = "SPACE   Run / Pause     N   Step     R   Reset     C   Swap     M   Main     V   Inset     1 2 3   RGB / Z / ID     F1   Menu"
        footer.text = ui.message
        if ui.lab.has("bench"):
            title.text = "WorldLab     /     WORKBENCH"
            tips.text = "SPACE   실행 / 일시정지     N   한 단계     R   정지하고 편집     W / E   이동 / 회전     X   월드 / 로컬     DEL   삭제     CTRL + Z   되돌리기     C   맞바꾸기     M / V   메인 / 보조     1 2 3   RGB / Z / ID     F1   메뉴"
    if ui.get("recording", false):
        footer.text = "REC    SPACE   Run / Pause      N   50 ms      P   Save & exit      R   Retry      ESC   Discard"
    legend.text = ui.view + "     /     " + NAMES[selected]

func poll_physics(ui: Dictionary) -> Dictionary:
    if desk and desk.data.inset_camera != ui.lab.inset_camera:
        # Display-only refresh from this paused snapshot. No new capture or simulation tick.
        var host = get_parent()
        host.sensor.request(host.inset_settings,host.pose(ui.lab.views[ui.lab.inset_camera]))
    return super.poll_physics(ui)

func start(settings: Dictionary) -> void:
    config = settings
    refresh(settings.omx)
