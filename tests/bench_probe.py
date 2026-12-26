"""Real buttons, keys and drags on a copy of the Godot project. The product has no test hook."""

import shutil
from contextlib import contextmanager
from pathlib import Path

from core import ipc

INPUT = """
    if msg is Dictionary and msg.has("probe"):
        var cmd = msg.probe
        var desk = finder.desk if "desk" in finder else null
        if cmd[0]=="press":
            desk.buttons[cmd[1]].pressed.emit()
        elif cmd[0]=="asset":
            for i in desk.assets.item_count:
                if desk.assets.get_item_text(i)==cmd[1]:
                    desk.assets.select(i)
        elif cmd[0]=="file":
            for i in desk.files.item_count:
                if desk.files.get_item_text(i)==cmd[1]:
                    desk.files.select(i)
        elif cmd[0]=="controller":
            for i in desk.control.item_count:
                if desk.control.get_item_metadata(i)==cmd[1]:
                    desk.control.select(i)
                    desk.control.item_selected.emit(i)
        elif cmd[0]=="model":
            desk.send(["model",cmd[1]])
        elif cmd[0]=="write":
            # Any text, to prove that the overflow check itself works.
            (finder.status if cmd[1]=="status" else desk.get(cmd[1])).text = cmd[2]
            studio.set_meta("measured",overflow(desk,finder))
        elif cmd[0]=="aim":
            # Move the mouse onto one grip marker, or press it there.
            for row in desk.data.study.rows:
                if int(row.id)==int(cmd[1]):
                    for down in ([false,true] if cmd[2] else [false]):
                        var event = InputEventMouseButton.new() if down else InputEventMouseMotion.new()
                        if down:
                            event.button_index = MOUSE_BUTTON_LEFT
                            event.pressed = true
                        event.set_meta("studio_test",true)
                        event.position = desk.flat(desk.xyz(row.at))
                        get_viewport().push_input(event,true)
        elif cmd[0]=="steer":
            # Drag with one mouse button from a free spot, or turn the wheel there.
            var from := Vector2(cmd[2][0],cmd[2][1])
            var way := Vector2(cmd[3][0],cmd[3][1])
            var button := int(cmd[1])
            var plan := [["down",from]]
            if button in [MOUSE_BUTTON_RIGHT,MOUSE_BUTTON_MIDDLE]:
                for n in 8:
                    plan.append(["motion",from+way*(n+1)/8.0])
                plan.append(["up",from+way])
            for step in plan:
                var event = InputEventMouseMotion.new() if step[0]=="motion" else InputEventMouseButton.new()
                if step[0]=="motion":
                    event.button_mask = 1 << (button-1)
                else:
                    event.button_index = button
                    event.pressed = step[0]=="down"
                event.set_meta("studio_test",true)
                event.position = step[1]
                get_viewport().push_input(event,true)
        elif cmd[0]=="strike":
            # Left press where one point of the world is drawn.
            var event := InputEventMouseButton.new()
            event.button_index = MOUSE_BUTTON_LEFT
            event.pressed = true
            event.set_meta("studio_test",true)
            event.position = desk.flat(vec(cmd[1]))
            get_viewport().push_input(event,true)
        elif cmd[0]=="own":
            # Type one number of the placed grip and confirm it.
            var line: LineEdit = desk.own_fields[cmd[1]]
            line.grab_focus()
            line.text = cmd[2]
            line.text_submitted.emit(cmd[2])
        elif cmd[0]=="menu":
            studio.toggle()
            studio.choose(cmd[1])
        elif cmd[0]=="key":
            var key = InputEventKey.new()
            key.set_meta("studio_test",true)
            key.keycode = OS.find_keycode_from_string(cmd[1])
            key.ctrl_pressed = cmd.size() > 2 and cmd[2]=="ctrl"
            key.shift_pressed = cmd.size() > 2 and cmd[2]=="shift"
            key.pressed = true
            get_viewport().push_input(key,true)
        elif cmd[0]=="photo":
            get_viewport().get_texture().get_image().save_png(cmd[1])
        elif cmd[0]=="type":
            desk.fields[cmd[1]].grab_focus()
            for c in cmd[2]:
                var key = InputEventKey.new()
                key.set_meta("studio_test",true)
                key.unicode = c.unicode_at(0)
                key.keycode = OS.find_keycode_from_string(c.to_upper())
                key.pressed = true
                get_viewport().push_input(key,true)
        elif cmd[0]=="grab":
            # Press a handle where it can really be picked, then pull it by an exact world amount.
            var at: Vector3 = desk.spot(desk.data.selected)
            var way: Array = desk.axes(desk.data.selected)
            var i := int(cmd[1].right(1))
            var size: float = desk.reach(at)
            var u: Vector3 = way[(i+1)%3]
            var v: Vector3 = way[(i+2)%3]
            var tries := []
            for n in 72:
                var f := n/72.0
                if cmd[1].begins_with("axis"):
                    tries.append([at+way[i]*size*(0.25+0.7*f),at+way[i]*(size*(0.25+0.7*f)+cmd[2][0])])
                elif cmd[1].begins_with("plane"):
                    var c: Vector3 = at+(u*desk.side(u,at)+v*desk.side(v,at))*size*(0.31+0.23*f)
                    tries.append([c,c+u*cmd[2][0]+v*cmd[2][1]])
                else:
                    var spoke: Vector3 = (u*cos(TAU*f)+v*sin(TAU*f))*size*desk.RING
                    tries.append([at+spoke,at+spoke.rotated(way[i],deg_to_rad(cmd[2][0]))])
            for pair in tries:
                var a: Vector2 = desk.eye.unproject_position(pair[0])
                if desk.pick(a)==cmd[1]:
                    var b: Vector2 = desk.eye.unproject_position(pair[1])
                    studio.set_meta("held",[b,cmd[3]])
                    for step in [["motion",a],["down",a],["motion",b]]:
                        var event = InputEventMouseMotion.new() if step[0]=="motion" else InputEventMouseButton.new()
                        if step[0]=="down":
                            event.button_index = MOUSE_BUTTON_LEFT
                            event.pressed = true
                        event.ctrl_pressed = cmd[3]
                        event.set_meta("studio_test",true)
                        event.position = step[1]
                        get_viewport().push_input(event,true)
                    break
        elif cmd[0]=="release":
            var event = InputEventMouseButton.new()
            event.button_index = cmd[1]
            event.pressed = cmd[1]==MOUSE_BUTTON_RIGHT
            event.position = studio.get_meta("held")[0]
            event.ctrl_pressed = studio.get_meta("held")[1]
            event.set_meta("studio_test",true)
            get_viewport().push_input(event,true)
        elif cmd[0]=="drag":
            var a: Vector2 = desk.eye.unproject_position(desk.spot(cmd[1]))
            var to := vec(cmd[2])
            var b: Vector2 = desk.eye.unproject_position(to)
            for step in [["motion",a],["down",a],["motion",b],["up",b]]:
                var event = InputEventMouseMotion.new() if step[0]=="motion" else InputEventMouseButton.new()
                if step[0]!="motion":
                    event.button_index = MOUSE_BUTTON_LEFT
                    event.pressed = step[0]=="down"
                event.set_meta("studio_test",true)
                event.position = step[1]
                get_viewport().push_input(event,true)
"""
READBACK = """
        if "desk" in finder and finder.desk and "buttons" in finder.desk:
            var d = finder.desk
            var off := []
            for key in d.buttons:
                if d.buttons[key].disabled:
                    off.append(key)
            ack.controls.probe = {"world":str(get_instance_id()),"disabled":off,"notice":finder.footer.text,
                "objects":d.data.objects.size(),"assets":range(d.assets.item_count).map(func(i): return d.assets.get_item_text(i)),"facts":d.facts.text,"guide":d.guide.text,"status":d.status_line.text,"difference":d.difference.text,
                "controllers":range(d.control.item_count).map(func(i): return d.control.get_item_metadata(i)),"controller":d.control.get_item_metadata(d.control.selected),"chosen":d.chosen.text,
                "fields":d.fields.map(func(f): return f.text),"tool":d.tool,"local":d.local,"holding":d.grip if d.drag!="" else "","turning":d.start.get("turn",0.0),
                "handles":d.handles(d.data.selected) if d.data.selected!="" else [],"ghost":xyz(d.preview.global_position) if d.preview.visible else null,
                "tight":overflow(d,finder),"measured":studio.get_meta("measured",[]),"labels":{"play":d.buttons.play.text,"settle":d.buttons.settle.text,"run":d.buttons.run.text},
                "eye":{"origin":xyz(d.eye.global_position),"back":xyz(d.eye.global_basis.z)},"tips":finder.tips.text,"tips_end":finder.tips.global_position.x+finder.tips.get_minimum_size().x,
                "target_px":d.data.objects.filter(func(o): return o.target).map(func(o): return d.flat(d.xyz(o.at))).map(func(p): return [p.x,p.y]).reduce(func(_a,b): return b,null),
                "own":d.own_fields.map(func(f): return f.text),"own_shown":d.own_fields[0].is_visible_in_tree(),
                "info":d.info.text,"numbers":d.numbers.text,"near":d.near,"cards":[d.edit_cards[0].visible,d.study_cards[0].visible],
                "hands":d.hand.filter(func(n): return n.visible).size(),"hand_at":xyz(d.hand[0].global_position),
                "held":[xyz(d.held.global_position),xyz(d.held.global_basis.get_rotation_quaternion().get_euler())] if d.held.visible else null,
                "choice":d.buttons.grasp.text if d.buttons.grasp.visible else "",
                "sees_ghost":get_tree().root.find_children("*","Camera3D",true,false).filter(func(c): return c.cull_mask & d.GHOST_LAYER).size(),
                "ring":xyz(nodes.placement_ring.global_position) if nodes.has("placement_ring") else null}
"""
# Texts that would leave their panel, measured with the real font.
OVERFLOW = """

func overflow(d, finder) -> Array:
    var out := []
    for panel in d.panels:
        for node in panel.get_children():
            var need: Vector2 = node.get_minimum_size()
            if node is Label and (node.position.x+need.x > panel.size.x-6 or node.position.y+need.y > panel.size.y):
                out.append(node.text)
            elif node is Button and not node is OptionButton and node.visible and need.x > d.buttons.values().filter(func(b): return b == node)[0].size.x+0.5:
                out.append(node.text)
    # The status box is 423 x 316 and the message line ends with the bottom panel.
    var need: Vector2 = finder.detail.get_minimum_size()
    if finder.detail.global_position.x+need.x > 463 or finder.detail.global_position.y+need.y > 433:
        out.append(finder.detail.text)
    if finder.status.global_position.x+finder.status.get_minimum_size().x > 463:
        out.append(finder.status.text)
    if finder.footer.global_position.x+finder.footer.get_minimum_size().x > 1880:
        out.append(finder.footer.text)
    return out
"""
# Every drawn frame during a transition, reduced to a small grey image.
FRAMES = """
func _after_draw() -> void:
    if studio != null and studio.has_meta("film"):
        var img := get_viewport().get_texture().get_image()
        img.resize(96,54,Image.INTERPOLATE_BILINEAR)
        img.convert(Image.FORMAT_L8)
        var film: Array = studio.get_meta("film")
        film.append([Time.get_ticks_usec(),Marshalls.raw_to_base64(img.get_data())])
"""


def project(tmp_path, film=False):
    copy = shutil.copytree(ipc.ROOT / "godot", tmp_path / "godot", ignore=shutil.ignore_patterns(".godot"))
    # Desktop events of the real user must not reach the hidden test window.
    finder = copy / "finder.gd"
    text = finder.read_text(encoding="utf8")
    handler = "func _input(e: InputEvent) -> void:\n"
    assert handler in text
    finder.write_text(text.replace(
        handler, handler + '    if not e.has_meta("studio_test"):\n        return\n'), encoding="utf8")
    # Nor may the window take focus, or its buttons react to the real mouse.
    shell = copy / "studio.gd"
    text = shell.read_text(encoding="utf8")
    ready = "func _ready() -> void:\n"
    assert ready in text
    shell.write_text(text.replace(
        ready, ready + "    DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_MOUSE_PASSTHROUGH,true)\n"
        "    DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_NO_FOCUS,true)\n"), encoding="utf8")
    main = copy / "main.gd"
    text = main.read_text(encoding="utf8")
    marker = '    if msg is Dictionary and msg.has("studio_enter"):'
    ack = "        if studio != null:\n            studio.annotate(ack.controls, finder)"
    assert marker in text and ack in text
    extra = INPUT
    if film:
        extra += """
        if cmd[0]=="film":
            studio.set_meta("film",[])
        elif cmd[0]=="cut":
            var out := FileAccess.open(cmd[1],FileAccess.WRITE)
            out.store_string(JSON.stringify(studio.get_meta("film")))
            out.close()
            studio.remove_meta("film")
        elif cmd[0]=="cover":
            studio.still.modulate.a = cmd[1]
"""
        text = text.replace("func _after_draw() -> void:\n", FRAMES)
    text = text.replace(marker, extra + marker).replace(ack, READBACK + ack)
    main.write_text(text + OVERFLOW, encoding="utf8")
    return Path(tmp_path)


class Player:
    """Drives one Studio through its window. Python only ticks the loop."""

    def __init__(self, app, link):
        self.app, self.link, self.probe, self.pending = app, link, {}, []
        exchange = link._exchange

        def send(msg, *args, **kwargs):
            if self.pending and ("physics_ui" in msg or "poses" in msg and link.presented is not None):
                msg["probe"] = self.pending.pop(0)
            reply = exchange(msg, *args, **kwargs)
            if isinstance(reply, dict) and "probe" in reply.get("controls", {}):
                self.probe = reply["controls"]["probe"]
            return reply

        link._exchange = send

    def tick(self, n=1):
        for _ in range(n):
            assert self.app.tick(self.link, 0.016)

    def do(self, *cmd, n=5):
        self.pending.append(cmd)
        self.tick(n)
        assert not self.pending, cmd

    def pull(self, handle, *amount, snap=True):
        """Drag one handle of the selected object with the real mouse path."""
        self.do("grab", handle, list(amount), snap)
        assert self.probe["holding"] == handle, (handle, self.probe["chosen"])
        turning = self.probe["turning"]
        self.do("release", 1)
        return turning

    def turn(self, degrees):
        self.do("press", "tool_turn")
        self.pull("ring2", degrees)

    def until(self, done, limit=600000):
        for _ in range(limit):
            if done():
                return
            self.tick()
        raise AssertionError("no progress")


@contextmanager
def studio(app, tmp_path, monkeypatch, film=False):
    monkeypatch.setattr(ipc, "ROOT", project(tmp_path, film))
    monkeypatch.delenv("WORLDLAB_INTERACTIVE", raising=False)
    try:
        with ipc.connect(app.work.bench.cfg, renderer="forward_plus", timeout=30,
                         gameplay=True, studio=True) as link:
            monkeypatch.setenv("WORLDLAB_INTERACTIVE", "1")  # keeps sensor workers off screen
            player = Player(app, link)
            handle = app.bench.handle

            def traced(cmd):
                handle(cmd)
                print("CMD", cmd, app.bench.state, app.bench.notice, flush=True)

            app.bench.handle = traced
            player.tick()
            yield player
    finally:
        app.close()
