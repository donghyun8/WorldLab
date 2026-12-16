extends Control

# UI fields are drafts. Python validates the whole specification before starting.
const INK := Color("102431fa")
const TILE := Color("203c4b")
const CYAN := Color("71e7cf")
const WHITE := Color("ebf5f6")
const MUTED := Color("9cb8c6")
const GOLD := Color("ffb96c")
var fields := {}
var actions := {}
var labels := {}
var masks := {}
var preview: TextureRect
var shown_path := ""
var progress: ColorRect
var busy := false
var buttons := []

func rect(x,y,w,h,c):
    var r := ColorRect.new()
    r.position=Vector2(x,y)
    r.size=Vector2(w,h)
    r.color=c
    r.mouse_filter=Control.MOUSE_FILTER_IGNORE
    add_child(r)
    return r

func caption(id,text,x,y,font=18,color=MUTED):
    var l := Label.new()
    l.position=Vector2(x,y)
    l.text=text
    l.add_theme_font_size_override("font_size",font)
    l.add_theme_color_override("font_color",color)
    l.mouse_filter=Control.MOUSE_FILTER_IGNORE
    add_child(l)
    labels[id]=l
    return l

func button(text,x,y,w,primary=false):
    var b := Button.new()
    b.text=text
    b.position=Vector2(x,y)
    b.size=Vector2(w,45)
    b.add_theme_font_size_override("font_size",18)
    for k in ["normal","hover","pressed","disabled"]:
        var style := StyleBoxFlat.new()
        style.bg_color=CYAN if primary else TILE
        if k=="hover":
            style.bg_color=style.bg_color.lightened(.18)
        if k=="disabled":
            style.bg_color=Color("1a3240")
        b.add_theme_stylebox_override(k,style)
    for k in ["font_color","font_hover_color","font_pressed_color","font_focus_color"]:
        b.add_theme_color_override(k,INK if primary else WHITE)
    add_child(b)
    return b

func field(id,title,value,x,y,w=229):
    caption(id,title,x,y,16)
    if value is Array:
        var b=button(value[0],x,y+27,w)
        b.pressed.connect(func(): b.text=value[(value.find(b.text)+1)%value.size()])
        fields[id]=b
        buttons.append(b)
    else:
        var line := LineEdit.new()
        line.position=Vector2(x,y+27)
        line.size=Vector2(w,45)
        line.text=value
        line.add_theme_font_size_override("font_size",19)
        line.add_theme_color_override("font_color",WHITE)
        var box := StyleBoxFlat.new()
        box.bg_color=Color("0b1c27")
        box.content_margin_left=10
        line.add_theme_stylebox_override("normal",box)
        fields[id]=line
        add_child(line)

func submit(key):
    if key=="back" and busy:
        return
    if key in ["run","preview"]:
        var values := {}
        for name in fields:
            values[name]=fields[name].text
        values.all_objects=values.all_objects=="all four"
        values.include_negatives=values.include_negatives=="keep hidden"
        values.channels=[]
        for channel in masks:
            if masks[channel].button_pressed:
                values.channels.append(channel)
        get_parent().events.append([key,values])
    else:
        get_parent().events.append([key])

func setup(data):
    size=Vector2(1920,1080)
    rect(0,0,1920,1080,Color("04132185"))
    rect(84,52,1752,976,INK)
    rect(84,52,1752,4,CYAN)
    caption("title","Auto Capture",128,84,37,WHITE)
    caption("sub","STUDIO 01      /      FROZEN LAYOUT",435,103,16,CYAN)
    rect(128,157,1664,1,TILE)
    caption("left","01     COLLECTION",128,180,17,CYAN)
    caption("middle","02     CAMERA   /   VARIATION",674,180,17,CYAN)
    caption("right","03     SAMPLE   /   RGB",1220,180,17,CYAN)
    var ids: Array=data.entities.duplicate()
    ids.erase(data.id)
    ids.push_front(data.id)
    field("name","Name","workbench",128,221)
    field("target","Target",ids,382,221)
    field("mode","Mode",["orbit","scene","condition"],128,310)
    field("sampling","Sampling",["uniform","random"],382,310)
    field("count","Frames","24",128,399)
    field("seed","Seed","42",382,399)
    field("size","Resolution",["640x480","320x240","128x128"],128,488)
    field("validation","Validation",["strict","collection"],382,488)
    field("quota_mib","Budget   /   MiB","1024",128,577)
    field("group","Split group","studio-01",382,577)
    field("output","Destination   /   local folder",data.panel.home,128,666,483)
    caption("keep","Save channels",128,756,16)
    var x=128
    for name in ["rgb","depth","instance_id"]:
        var check := CheckBox.new()
        check.text={"rgb":"RGB","depth":"Depth","instance_id":"Instance ID"}[name]
        check.position=Vector2(x,785)
        check.button_pressed=true
        check.add_theme_font_size_override("font_size",18)
        add_child(check)
        masks[name]=check
        x+=147
    field("distance","Radius   /   m","0.65,1.15",674,221)
    field("azimuth","Azimuth   /   deg","135,225",928,221)
    field("elevation","Elevation   /   deg","22,52",674,310)
    field("aim","Aim offset   /   deg","0,0",928,310)
    field("shift","X / Y shift   /   m","-0.04,0.04",674,399)
    field("yaw","Yaw   /   deg","-35,35",928,399)
    field("sun","Sun energy","1,4",674,488)
    field("tint","Color   /   G,B gain","0.45,1",928,488)
    field("all_objects","Scene transform",["target only","all four"],674,577)
    field("variable","Condition variable",["sun","yaw","distance","tint","occlusion"],928,577)
    field("other","Occluder   /   Y shift",ids.slice(1)+[ids[0]],674,666)
    field("include_negatives","Invisible target",["retry","keep hidden"],928,666)
    caption("hint","",674,767,17,WHITE)
    rect(1220,222,572,429,Color("0a1b26"))
    caption("empty","Preview the first valid sample",1374,420,18)
    preview=TextureRect.new()
    preview.position=Vector2(1220,222)
    preview.size=Vector2(572,429)
    preview.expand_mode=TextureRect.EXPAND_IGNORE_SIZE
    preview.stretch_mode=TextureRect.STRETCH_KEEP_ASPECT_CENTERED
    add_child(preview)
    caption("state","",1220,674,22,WHITE)
    rect(1220,720,572,7,TILE)
    progress=rect(1220,720,0,7,CYAN)
    caption("rate","",1220,745,17)
    caption("space","",1220,782,17,WHITE)
    rect(128,840,1664,1,TILE)
    caption("reason","",128,857,17,GOLD)
    for desc in [["back","Back to Build",128],["preview","Preview",936],["run","Start",1150],["pause","Pause",1364],["stop","Stop",1578]]:
        var b=button(desc[1],desc[2],918,207,desc[0]=="run")
        actions[desc[0]]=b
        b.pressed.connect(submit.bind(desc[0]))

func refresh(s):
    busy=s.active
    for b in buttons:
        b.disabled=busy
    for f in fields.values():
        if f is LineEdit:
            f.editable=not busy
    for b in masks.values():
        b.disabled=busy
    for key in actions:
        actions[key].disabled=busy if key in ["run","preview","back"] else not busy
    actions.pause.text="Resume" if s.state=="paused" else "Pause"
    if s.preview!=shown_path:
        shown_path=s.preview
        if shown_path.is_empty():
            preview.texture=null
        else:
            preview.texture=ImageTexture.create_from_image(Image.load_from_file(shown_path))
        labels.empty.visible=preview.texture==null
    var n=maxi(0,int(fields.count.text))
    var res=fields.size.text.split("x")
    var estimate=1.+n*(int(res[0])*int(res[1])*8.+81920.)/1048576.
    var count=int(s.get("committed",0))
    labels.state.text="%s     %d / %d     ·     %d rejected" % [s.state.to_upper(),count,int(s.get("requested",n)),int(s.get("rejected",0))]
    progress.size.x=572.*count/maxi(1,int(s.get("requested",n)))
    labels.rate.text="%.1f fps      /      %.1f s elapsed      /      %.1f s left" % [s.get("fps",0),s.get("elapsed",0),s.get("eta",0)]
    labels.space.text="%.1f MiB written     /     %.1f MiB upper estimate" % [s.get("used",0)/1048576.,estimate]
    labels.reason.text=str(s.get("reason","")).left(145)
    if labels.reason.text.is_empty():
        labels.reason.text="Saved under   /   "+str(s.output).get_file() if s.has("output") else "Preview before starting. Click a selector to cycle options."
    labels.hint.text={"orbit":"Orbit the selected target. Layout stays fixed.","scene":"Vary camera, pose, sunlight and target color.","condition":"Hold the Build view. Vary only one condition."}[fields.mode.text]
