extends "res://physical_finder.gd"

const COMMANDS = {KEY_TAB:"select",KEY_SPACE:"pause",KEY_N:"step",KEY_R:"reset",KEY_P:"pick",
    KEY_C:"camera",KEY_J:"joint",KEY_MINUS:"minus",KEY_EQUAL:"plus",
    KEY_G:"grip",KEY_A:"-x",KEY_D:"+x",KEY_S:"-y",KEY_W:"+y",KEY_Q:"-z",KEY_E:"+z"}

func setup(settings: Dictionary) -> void:
    super.setup(settings)
    title.text = "WorldLab     /     OMX-F    01"
    tips.text = "TAB   Select OMX-F     J   Joint    - / =   Adjust     A D / S W / Q E   TCP XYZ     G   Gripper     C   Camera     1 2 3   RGB / Z / ID     ESC   Exit"

func handle(e: InputEvent) -> void:
    if e is InputEventKey and e.pressed and not e.echo and COMMANDS.has(e.keycode):
        events.append(COMMANDS[e.keycode])
    else:
        super.handle(e)

func refresh(ui: Dictionary) -> void:
    if automatic and ui.get("key","") != "":
        play_key(OS.find_keycode_from_string(ui.key))
    status.text = ui.state
    detail.text = ui.detail
    footer.text = "P   Pick and place       SPACE   Run / Pause       N   Step       R   Reset           " + ui.message
    if ui.get("recording", false):
        footer.text = "REC    SPACE   Run / Pause      N   50 ms      P   Save & exit      R   Retry      ESC   Discard"
    legend.text = ui.view + "     /     " + NAMES[selected]

func start(settings: Dictionary) -> void:
    config = settings
    refresh(settings.omx)
