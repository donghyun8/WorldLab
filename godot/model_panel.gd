extends "res://capture_panel.gd"

# Only CPU copies of completed sensor RGBs. Never draw on a sensor viewport.
var frames := {}
var incoming := ""
var view := TextureRect.new()
var canvas := Control.new()
var current := {}
var last_id := ""
var library := false
var prior_cap := 0

var shade:ColorRect
const ORANGE := Color("ffad60")
const SKY := Color("68e6ff")

func _exit_tree():
    Engine.max_fps=prior_cap

func action(key,text,x,y,w,primary=false):
    var b=button(text,x,y,w,primary)
    actions[key]=b
    b.pressed.connect(submit.bind(key))

func submit(key):
    var values={}
    for name in fields:
        values[name]=fields[name].text
    if key=="start" and values.adapter=="custom":
        values.adapter=values.module
    get_parent().events.append([key,values])

func defaults():
    var yolo=fields.adapter.text=="yolo"
    fields.path.text=".tools/weights/yolo11n.pt" if yolo else "examples/red.json"
    fields.device.text="cuda" if yolo else "cpu"
    fields.confidence.text="0.10" if yolo else "0.25"

func setup(data):
    prior_cap=Engine.max_fps
    library=data.panel.mode=="offline"
    size=Vector2(1920,1080)
    shade=rect(0,0,1920,1080,Color("04132199"))
    rect(42,36,488,1008,INK)
    rect(42,36,488,5,CYAN)
    caption("name","Model Deployment",74,67,31,WHITE)
    caption("sub","STUDIO 01     /     DETECTION",76,119,16,CYAN)
    field("adapter","Adapter",["opencv","yolo","custom"],76,168,199)
    fields.adapter.pressed.connect(defaults)
    field("device","Device",["cpu","cuda"],286,168,210)
    field("path","Local checkpoint or config","examples/red.json",76,259,420)
    field("module","Custom Python class","experiments.detectors:Color",76,350,420)
    field("mode","Observation",["offline"] if library else ["live","sync"],76,441,199)
    field("size","Input side   /   px","320",286,441,210)
    field("confidence","Confidence","0.25",76,532,130)
    field("iou","Match IoU","0.50",218,532,130)
    field("timeout","Timeout   /   s","5",360,532,136)
    action("start","Start / Reload",76,642,267,true)
    action("stop","Stop",355,642,141)
    action("pred","Prediction",76,706,199)
    action("gt","Ground truth",286,706,210)
    caption("status","READY",76,790,19,WHITE)
    caption("speed","",76,829,17,CYAN)
    caption("queue","",76,860,17)
    caption("hint","WASD   Fly    /    RMB   Look    /    Esc   Back",76,912,16)
    action("wide","Game view",76,961,199)
    action("back","Back to Build",286,961,210)
    view.expand_mode=TextureRect.EXPAND_IGNORE_SIZE
    view.stretch_mode=TextureRect.STRETCH_KEEP_ASPECT_CENTERED
    view.texture_filter=CanvasItem.TEXTURE_FILTER_NEAREST
    view.mouse_filter=Control.MOUSE_FILTER_IGNORE
    add_child(view)
    add_child(canvas)
    canvas.draw.connect(draw_view)
    caption("msg","Choose a model and press Start",600,492,23,WHITE)

func remember(tag,wh,raw):
    var id=tag.episode_id+"-"+tag.request_id
    incoming=id
    frames[id]=[tag,Image.create_from_data(int(wh[0]),int(wh[1]),false,Image.FORMAT_RGB8,raw)]

func refresh(s):
    current=s
    # Prevent unlimited duplicate draws while synchronous evaluation waits on CUDA.
    Engine.max_fps=mini(120,prior_cap if prior_cap>0 else 120) if s.mode=="sync" and s.status=="running" else prior_cap
    var result=s.result
    shade.visible=s.wide and result!=null
    actions.wide.text="Game view" if s.wide else "Viewfinder"
    actions.pred.add_theme_color_override("font_color",ORANGE if s.pred else MUTED)
    actions.gt.add_theme_color_override("font_color",SKY if s.gt else MUTED)
    labels.status.text=s.status.to_upper()+"     /     "+s.mode+"     "+s.get("model","").left(16)
    labels.speed.text="%d results     /     %.1f predictions/s" % [s.done,s.rate]
    labels.queue.text="%d waiting     /     %d replaced" % [s.queued,s.dropped]
    labels.msg.visible=result==null
    labels.msg.text=s.error.left(90) if s.error!="" else ("Loading model…" if s.status=="loading" else "Select an adapter and press Start")
    labels.msg.tooltip_text=s.error
    if library:
        labels.hint.text="Offline    /    Selected Inventory frame"
    if result==null:
        view.texture=null
        last_id=""
    else:
        var src=result.source
        var id=src.frame_id
        if id!=last_id:
            var image:Image
            if library:
                var original=FileAccess.get_file_as_bytes(s.image)
                var check=HashingContext.new()
                check.start(HashingContext.HASH_SHA256)
                check.update(original)
                if check.finish().hex_encode()==s.image_hash:
                    image=Image.new()
                    if image.load_png_from_buffer(original)!=OK:
                        image=null
            elif frames.has(id):
                var tag=frames[id][0]
                if int(tag.simulation_tick)==int(src.tick) and int(tag.scene_revision)==int(src.revision) and tag.camera_id==src.camera_id and tag.episode_id==src.episode_id and tag.calibration_id==src.calibration_id and tag.render_profile_id==src.profile_id:
                    image=frames[id][1]
            if image==null:
                view.texture=null
                last_id=""
                canvas.queue_redraw()
                push_error("No matching source RGB")
                return
            view.texture=ImageTexture.create_from_image(image)
            last_id=id
    view.size=Vector2(1152,864) if s.wide else Vector2(512,384)
    view.position=Vector2(627,103) if s.wide else Vector2(1356,104)
    for id in frames.keys():
        if id!=incoming and id not in s.keep:
            frames.erase(id)
    incoming=""
    canvas.queue_redraw()

func words(at,text,color,font_size=18):
    canvas.draw_string(get_theme_default_font(),at,text,HORIZONTAL_ALIGNMENT_LEFT,-1,font_size,color)

func box(entry,prediction,origin,scale_factor):
    var xy=entry.xyxy
    var p=origin+Vector2(xy[0],xy[1])*scale_factor
    var wh=Vector2(xy[2]-xy[0],xy[3]-xy[1])*scale_factor
    var col=ORANGE if prediction else SKY
    var text=("P   %s  %.2f" % [entry.label,entry.confidence]) if prediction else ("GT   "+entry.semantic)
    var font_size=16 if current.wide else 13
    var width=get_theme_default_font().get_string_size(text,HORIZONTAL_ALIGNMENT_LEFT,-1,font_size).x+14
    var y=p.y+wh.y if prediction else p.y-25
    var pt=Vector2(minf(p.x,view.position.x+view.size.x-width),clampf(y,view.position.y,view.position.y+view.size.y-25))
    canvas.draw_rect(Rect2(p,wh),col,false,2 if prediction else 3)
    canvas.draw_rect(Rect2(pt,Vector2(width,25)),INK)
    words(pt+Vector2(7,18),text,col,font_size)

func draw_view():
    if view.texture==null or current.get("result")==null:
        return
    var r=current.result
    var e=r.evaluation
    var src=r.source
    var dims=view.texture.get_size()
    var factor=minf(view.size.x/dims.x,view.size.y/dims.y)
    var origin=view.position+(view.size-dims*factor)*0.5
    var p=view.position
    var w=view.size.x
    canvas.draw_rect(Rect2(p-Vector2(2,2),view.size+Vector2(4,4)),INK,false,3)
    canvas.draw_rect(Rect2(p-Vector2(0,52),Vector2(w,52)),INK)
    var key=src.frame_id.right(9)
    words(p+Vector2(17,-19),"RGB    /    "+key+"    •    tick "+str(int(src.tick)),WHITE)
    words(p+Vector2(w-148,-19),("%.0f ms old" % r.age) if not library else "INVENTORY",CYAN)
    if current.gt:
        for entry in e.gt:
            box(entry,false,origin,factor)
    if current.pred:
        for entry in r.detections:
            box(entry,true,origin,factor)
    var bottom=p+Vector2(0,view.size.y)
    canvas.draw_rect(Rect2(bottom,Vector2(w,65)),INK)
    words(bottom+Vector2(16,26),"TP %d     FP %d     FN %d     /     IoU %.2f" % [e.tp,e.fp,e.fn,e.iou_threshold],WHITE,16)
    words(bottom+Vector2(16,51),"Pre %.1f    Infer %.1f    Post %.1f    E2E %.1f ms" % [r.ms.pre,r.ms.inference,r.ms.post,r.ms.e2e],MUTED,16)
    if current.wide:
        words(bottom+Vector2(708,37),"P    PREDICTION",ORANGE,17)
        words(bottom+Vector2(916,37),"GT    VISIBLE",SKY,17)
