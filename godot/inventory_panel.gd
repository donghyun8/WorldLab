extends "res://capture_panel.gd"

var version := -1
var gallery := []
var outlines := Control.new()
var detail := TextureRect.new()
var last_state := {}

func action(key,text,x,y,w,primary=false):
    var b=button(text,x,y,w,primary)
    actions[key]=b
    b.pressed.connect(submit.bind(key))
    return b

func submit(key):
    if busy:
        return
    if key=="back":
        get_parent().events.append([key])
        return
    if key.begins_with("slot"):
        key="collection"+str(int(last_state.offset)+int(key.right(1)))
    var data := {}
    for id in fields:
        data[id]=fields[id].text
    get_parent().events.append([key,data])

func setup(data):
    size=Vector2(1920,1080)
    rect(0,0,1920,1080,Color("041321aa"))
    rect(40,32,1840,1016,INK)
    rect(40,32,1840,4,CYAN)
    caption("title","Dataset Inventory",76,58,34,WHITE)
    caption("studio","STUDIO 01    /    COLLECTIONS",435,73,16,CYAN)
    caption("notice","",763,70,16,GOLD)
    action("inspect_model","Run model",1495,58,150)
    action("back","Back to Build",1662,58,180)
    rect(76,124,1766,1,TILE)
    field("source","Library folder",data.panel.home,76,145,300)
    action("refresh","Scan",386,172,90)
    caption("count","COLLECTIONS",76,248,16,CYAN)
    action("less","‹",378,236,44)
    action("more","›",432,236,44)
    for i in 5:
        var b=action("slot"+str(i),"",76,298+i*62,400)
        b.clip_text=true
        b.size.y=54
    caption("summary","",76,632,17,WHITE)
    caption("help","SEARCH   /   SELECTED COLLECTION",76,792,16,CYAN)
    field("query","Use spaces between filters","",76,830,290)
    action("search","Apply",376,857,100,true)
    caption("examples","sun=2:3   pixels=500:   mode=scene\nentity=brick_15   negative=only",76,922,16)
    rect(504,148,1,854,TILE)
    caption("sample","",536,153,19,WHITE)
    action("boxes","Boxes",1226,144,126)
    rect(536,204,816,612,Color("091923"))
    detail.position=Vector2(536,204)
    detail.size=Vector2(816,612)
    detail.expand_mode=TextureRect.EXPAND_IGNORE_SIZE
    detail.stretch_mode=TextureRect.STRETCH_KEEP_ASPECT_CENTERED
    detail.mouse_filter=Control.MOUSE_FILTER_IGNORE
    add_child(detail)
    add_child(outlines)
    outlines.draw.connect(overlay_boxes)
    for i in 8:
        var b=action("photo"+str(i),"",536+103*i,839,95)
        b.size.y=74
        var im=TextureRect.new()
        im.position=Vector2(3,3)
        im.size=Vector2(89,68)
        im.expand_mode=TextureRect.EXPAND_IGNORE_SIZE
        im.stretch_mode=TextureRect.STRETCH_KEEP_ASPECT_CENTERED
        im.mouse_filter=Control.MOUSE_FILTER_IGNORE
        b.add_child(im)
        gallery.append(im)
    action("prev","‹",536,943,55)
    caption("page","",612,953,17,WHITE)
    action("next","›",799,943,55)
    action("rgb","RGB",913,943,118)
    action("depth","Depth",1041,943,130)
    action("instance_id","Instance ID",1181,943,171)
    rect(1384,148,1,854,TILE)
    caption("inspect","FRAME   /   GROUND TRUTH",1416,156,16,CYAN)
    action("stats","Stats",1735,144,107)
    caption("details","",1416,202,17,WHITE)
    caption("scale","",1416,545,16,GOLD)
    rect(1416,601,426,1,TILE)
    caption("export","YOLO   /   ALL MATCHING COLLECTIONS",1416,628,16,CYAN)
    field("policy","Group by",["layout","condition","asset","collection","train only"],1416,671,212)
    field("seed","Split seed","725",1640,671,202)
    field("classes","Semantic classes","test_object",1416,765,256)
    field("quota","Budget MiB","4096",1684,765,158)
    caption("tip","Same batch stays together. Hover for details.",1416,864,16)
    action("export","Split and export",1416,943,426,true)

func texture(path):
    if path=="":
        return null
    var img=Image.load_from_file(path)
    if img==null:
        return null
    return ImageTexture.create_from_image(img)

func overlay_boxes():
    if last_state.is_empty() or not last_state.overlay or detail.texture==null:
        return
    var dims=Vector2(last_state.shape[0],last_state.shape[1])
    var factor=minf(detail.size.x/dims.x,detail.size.y/dims.y)
    var origin=detail.position+(detail.size-dims*factor)/2
    for entry in last_state.boxes:
        var xy=entry[0]
        var p=origin+Vector2(xy[0],xy[1])*factor
        var extent=Vector2(xy[2]-xy[0],xy[3]-xy[1])*factor
        var color=GOLD if entry[2] else CYAN
        outlines.draw_rect(Rect2(p,extent),color,false,2.0)
        var pos=Vector2(minf(p.x,detail.position.x+detail.size.x-120),maxf(p.y-23,detail.position.y))
        var font=get_theme_default_font()
        var label_width=font.get_string_size(entry[1],HORIZONTAL_ALIGNMENT_LEFT,-1,15).x+12
        outlines.draw_rect(Rect2(pos,Vector2(label_width,22)),INK)
        outlines.draw_string(font,pos+Vector2(6,16),entry[1],HORIZONTAL_ALIGNMENT_LEFT,-1,15,color)

func refresh(s):
    busy=s.active
    labels.notice.text=s.notice.left(70) if s.notice!="" else ("Checking files…" if busy else "")
    for key in actions:
        actions[key].disabled=busy
    if s.version==0:
        for id in actions:
            actions[id].disabled=busy or id not in ["refresh","back"]
            if id.begins_with("slot") or id.begins_with("photo"):
                actions[id].visible=false
    if s.version==0 or version==s.version:
        return
    version=s.version
    last_state=s
    labels.count.text="COLLECTIONS   %d    /    %d alerts" % [s.total,s.rejected]
    for i in 5:
        var b=actions["slot"+str(i)]
        b.visible=i<s.collections.size()
        if b.visible:
            var c=s.collections[i]
            b.text="%s     %d   ·   %s" % c
            b.modulate=Color.WHITE if s.offset+i==s.selected else Color("9abac7")
            b.add_theme_color_override("font_color",CYAN if s.offset+i==s.selected else WHITE)
    labels.summary.text=s.summary if s.total else "No committed collections here.\nUse G in Build to collect frames."
    labels.summary.mouse_filter=Control.MOUSE_FILTER_STOP
    labels.summary.tooltip_text=s.get("plan","")
    labels.sample.text=s.title if s.title else "No matching frames"
    labels.inspect.text="LIBRARY   /   MATCHES" if s.stats!="" else "FRAME   /   GROUND TRUTH"
    actions.stats.text="Frame" if s.stats!="" else "Stats"
    labels.details.text=s.stats if s.stats!="" else s.details
    labels.details.mouse_filter=Control.MOUSE_FILTER_STOP
    labels.details.tooltip_text=s.get("calibration","")+"\n"+s.get("params","")
    labels.scale.text={"rgb":"RGB    /    sRGB","depth":"Z    /    0–3 m    •    invalid black","instance_id":"Instance ID    /    false color"}[s.channel]
    labels.page.text="%d – %d   /   %d" % [s.page*8+1 if s.count else 0,s.page*8+s.photos.size(),s.count]
    detail.texture=texture(s.image)
    for i in 8:
        var b=actions["photo"+str(i)]
        b.visible=i<s.photos.size()
        gallery[i].texture=texture(s.photos[i][1]) if b.visible else null
        if b.visible:
            b.tooltip_text="#%06d" % s.photos[i][0]
            b.text="—" if s.photos[i][1]=="" else ""
        b.modulate=Color.WHITE if i==s.index else Color("8297a3")
    for key in ["rgb","depth","instance_id","boxes"]:
        var on=(key=="boxes" and s.overlay) or key==s.channel
        actions[key].add_theme_color_override("font_color",CYAN if on else WHITE)
    outlines.queue_redraw()
