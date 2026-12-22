extends Node2D

# Screen-space tools only. Neither the sensor cameras nor the worker see these.
const BLOCK = Color("ffc35c")
const GOAL = Color("79ffac")
const AREA = Color("6eeed6")
const BAD = Color("ff776c")
var finder
var app
var eye: Camera3D
var data: Dictionary
var family := OptionButton.new()
var variant := OptionButton.new()
var groups := {}
var load_button := Button.new()
var manual := Button.new()
var shuffle := Button.new()
var guide := Label.new()
var hover := ""
var drag := ""
var offset := Vector3.ZERO
var ghost := Vector3.ZERO
var allowed := false
var status_line := Label.new()
var offsets := Label.new()
var nearest := Label.new()
var conditions := Label.new()
var reach := Label.new()
var pending_point := false
var gesture := 0
var last_light := []
var bands := []
var last_diff := {}
var inspector := Panel.new()
var model_title := Label.new()
var input_note := Label.new()
var layout_title := Label.new()
var episode := ""
var job_card := Panel.new()
var collect := Button.new()
var train := Button.new()
var stop_job := Button.new()
var job_status := Label.new()
var known_choices = null
var saved_cap := -1
var action_title := Label.new()
var action_note := Label.new()
var reinforce := Button.new()
var width_slider := HSlider.new()
var angle_slider := HSlider.new()
var scores := Label.new()

func patch_change(_value: float) -> void:
    if data.get("patch")!=null:
        send(["width",int(width_slider.value),int(angle_slider.value)])

func patch_action() -> void:
    if data.patch==null:
        send(["patch"])
    else:
        send(["job","reinforce"])

func make_jobs() -> void:
    job_card.position = Vector2(1548,646)
    job_card.size = Vector2(332,191)
    job_card.add_theme_stylebox_override("panel",app.box(Color("0c2332f5")))
    add_child(job_card)
    app.label(job_card,action_title,"GPU 작업   /   파이프라인 검증",20,15,18,app.MUTED)
    app.label(job_card,job_status,"",20,50,17,AREA)
    app.button(job_card,collect,"2회 수집",Rect2(20,89,135,46),send.bind(["job","collect"]))
    app.button(job_card,train,"ACT 40회",Rect2(165,89,147,46),send.bind(["job","train"]))
    app.button(job_card,stop_job,"작업 취소",Rect2(20,89,292,46),send.bind(["job","cancel"]))
    app.label(job_card,action_note,"고정 시드 2개   ·   성능 평가용 아님",20,149,16,app.MUTED)
    app.button(job_card,reinforce,"주변 보강 수집",Rect2(20,89,292,46),patch_action)
    reinforce.add_theme_font_size_override("font_size",18)
    app.label(job_card,scores,"",20,54,17,app.PAPER)
    for slider in [width_slider,angle_slider]:
        slider.min_value = 1
        slider.max_value = 20 if slider==width_slider else 15
        slider.step = 1
        slider.value = 10
        slider.focus_mode = Control.FOCUS_NONE
        slider.position = Vector2(20 if slider==width_slider else 170,56)
        slider.size = Vector2(139,25)
        slider.value_changed.connect(patch_change)
        job_card.add_child(slider)

func refresh_jobs() -> bool:
    var job: Dictionary = data.get("job",{})
    job_card.visible = job.get("enabled",false)
    if not job_card.visible:
        return false
    var running: bool = job.busy
    if running and saved_cap < 0:
        saved_cap = Engine.max_fps
        Engine.max_fps = 15
    elif not running and saved_cap >= 0:
        Engine.max_fps = saved_cap
        saved_cap = -1
    app.shortcuts.visible = not running
    stop_job.visible = running
    stop_job.disabled = job.message=="cancelling"
    collect.visible = not running
    train.visible = not running
    collect.disabled = data.path_status=="checking"
    train.disabled = collect.disabled or job.dataset.is_empty()
    train.modulate.a = 0.4 if train.disabled else 1.0
    var labels := {"":"대기 중","collect":"수집 준비 중","train":"학습 준비 중","Starting":"시작 중","Packaging":"모델 패키징","Verifying":"무결성 검사","Verified":"등록 준비 중","cancelling":"중단 중…","SUCCEEDED":"완료","CANCELLED":"취소됨","FAILED":"실패 · 작업 로그 확인","LOAD_FAILED":"모델 복원 실패"}
    job_status.text = labels.get(job.message,job.message)
    if not running and not job.dataset.is_empty():
        job_status.text += "   /   데이터  "+job.dataset.left(8)
    job_status.modulate = BAD if job.message.ends_with("FAILED") else AREA
    var editing: bool = not running and data.get("patch")!=null
    var offer: bool = not running and data.get("offer",false)
    var show_scores: bool = not running and data.get("scores")!=null
    width_slider.visible = editing
    angle_slider.visible = editing
    reinforce.visible = editing or offer
    scores.visible = show_scores
    job_status.visible = not editing and not show_scores
    collect.visible = not (running or editing or offer or show_scores)
    train.visible = collect.visible
    action_title.text = "GPU 작업   /   파이프라인 검증"
    action_note.text = "고정 시드 2개   ·   성능 평가용 아님"
    action_note.modulate = Color.WHITE
    if editing:
        width_slider.set_value_no_signal(round((data.patch.radius_m[1]-data.patch.radius_m[0])*500))
        angle_slider.set_value_no_signal(round((data.patch.yaw_rad[1]-data.patch.yaw_rad[0])*50))
        action_title.text = "반경 ±%d mm        각도 ±%.2f rad" % [width_slider.value,angle_slider.value/100.0]
        action_note.text = "중심 IK 통과   ·   10회 선검사 예정" if data.patch_ok else "범위 중첩 또는 작업 영역 초과"
        action_note.modulate = AREA if data.patch_ok else BAD
        reinforce.text = "50회 보강 + 대조 50회 → 재학습"
        reinforce.disabled = not data.patch_ok
        reinforce.modulate.a = 1.0 if data.patch_ok else 0.45
    elif offer:
        action_title.text = "TASK FAILED   /   블록 범위 밖"
        job_status.text = "파지 %s     유지 %s     진입 %s" % ["O" if data.phases[0] else "X","O" if data.phases[1] else "X","O" if data.phases[2] else "X"]
        action_note.text = "실패한 배치를 중심으로 범위 설정"
        reinforce.text = "주변 보강 수집"
        reinforce.disabled = false
        reinforce.modulate.a = 1.0
    elif show_scores:
        action_title.text = "배치 성공   /   기존 50     확장 50"
        scores.text = ""
        for arm in ["M0","M1","M2"]:
            var row: Dictionary = data.scores[arm]
            scores.text += "%s   %s       %02d             %02d\n" % [arm,{"M0":"기준","M1":"일반","M2":"보강"}[arm],row.retention,row.extension]
        action_note.text = "M2   ·   보강 실험 결과"
    elif running:
        action_title.text = "GPU 작업 중   /   15 FPS"
        action_note.text = "취소 시 기존 모델과 초기 배치 복원"
    return running

func bind_episode() -> void:
    cancel()
    episode = data.episode
    if data.choices != known_choices:
        family.clear()
        variant.clear()
        groups.clear()
        known_choices = data.choices
        for row in data.choices:
            if not groups.has(row[1]):
                groups[row[1]] = []
                family.add_item(row[1])
            groups[row[1]].append(row)
        if not groups.is_empty():
            family.select(0)
            fill(0)
        else:
            family.add_item("모델 없음")
    # The visual-only marker shares its transform with its Depth and ID children.
    finder.get_parent().nodes.placement_ring.global_position = xyz(data.goal)
    layout_title.text = "직접 배치" if data.edited else "배치  %d" % int(data.seed)
    model_title.text = "수동 조작"
    input_note.text = "직접 제어   /   P 자동 파지"
    if learned():
        for i in family.item_count:
            var group: String = family.get_item_text(i)
            for j in groups[group].size():
                var row: Array = groups[group][j]
                if row[0] == data.active:
                    family.select(i)
                    fill(i)
                    variant.select(j)
                    model_title.text = group + "  ·  " + row[2]
        input_note.text = "시뮬레이터 GT 사용" if data.gt else ("RGB + 관절 상태" if data.vision else "관절 상태 기반")
    guide.modulate = Color.WHITE
    app.hint_until = 0


# Only the latest pointer sample rides the normal control poll. No new IPC round trip.
func flush_events() -> void:
    if app.menu.visible:
        cancel()
        return
    var sun = finder.get_parent().get_node("Sun")
    var now := [sun.light_energy, sun.light_color.to_html(false)]
    if last_light != now:
        finder.events.append(["light",now[0],now[1]])
        last_light = now
    if pending_point and not drag.is_empty():
        finder.events.append(["preview",gesture,drag,[ghost.x,ghost.y,ghost.z]])
        pending_point = false

func make_inspector() -> void:
    inspector.position = Vector2(1548,345)
    inspector.size = Vector2(332,288)
    inspector.add_theme_stylebox_override("panel",app.box(Color("0c2332f5")))
    add_child(inspector)
    app.label(inspector,Label.new(),"초기 배치   /   DOMAIN",20,16,18,app.MUTED)
    app.label(inspector,status_line,"",20,51,19,Color.WHITE)
    app.label(inspector,offsets,"",20,92,17,app.PAPER)
    app.label(inspector,nearest,"",20,124,17,app.PAPER)
    app.label(inspector,conditions,"",20,159,16,app.MUTED)
    conditions.size.x = 296
    conditions.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
    app.label(inspector,reach,"",20,245,17,Color.WHITE)

func mm(value) -> String:
    return "—" if value == null else "%.1f mm" % (value*1000.0)

func inspect_domain(diff: Dictionary) -> void:
    last_diff = diff
    var state: String = diff.status
    status_line.text = {"unknown":"Unknown (학습 영역 정보 없음)", "inside":"학습 조건 범위 안", "partial":"일부 조건 미기록", "outside":"학습 조건 범위 밖", "unsupported":"비교할 수 없는 조건"}[state]
    status_line.modulate = AREA if state=="inside" else (BLOCK if state=="outside" or diff.get("asset")!=null else app.PAPER)
    offsets.text = "블록  %s    목표  %s" % [mm(diff.block_m),mm(diff.goal_m)]
    if diff.get("asset")!=null:
        status_line.text = "Asset Changed"
        offsets.text = "학습 %s → 현재 %s" % [diff.asset.trained,diff.asset.now]
    nearest.text = "최근접 시연  " + ("Unknown" if diff.nearest_demo_dist==null else mm(diff.nearest_demo_dist)+"   ·   #"+str(int(diff.demo_seed)))
    var labels := {"block":"블록 위치","goal":"목표 위치","pair_friction":"접촉 마찰","mass_kg":"질량","contact_policy":"접촉 규칙","color":"색상","lighting":"조명","coupling":"결합 조건","asset":"물체 종류","other_objects":"다른 물체","orientation":"물체 방향"}
    var names := PackedStringArray()
    for field in diff.differences:
        names.append(labels[field])
    conditions.text = "비교할 학습 영역이 없어요."
    if diff.region == null and not names.is_empty():
        conditions.text += "\n학습 때와 다름   " + ", ".join(names)
    if diff.region != null:
        conditions.text = "영역  " + str(diff.region).left(13) + "   ·   거리  " + mm(diff.distance_m)
        if not names.is_empty():
            conditions.text += "\n차이   " + ", ".join(names)
        elif not diff.missing.is_empty():
            conditions.text += "\n미확인 조건이 있어요."
        else:
            conditions.text += "\n범위 안에서도 실패할 수 있어요."

func refresh_inspector() -> void:
    if drag.is_empty():
        inspect_domain(data.domain)
        reach.text = {"valid":"기구학적 접근 가능", "checking":"경로 · 충돌 검사 중…", "rejected":"접근 불가  ·  이전 배치 유지"}[data.path_status]
        reach.modulate = {"valid":AREA,"checking":BLOCK,"rejected":BAD}[data.path_status]
    elif data.preview != null and int(data.preview.seq)==gesture:
        inspect_domain(data.preview.diff)

func learned() -> bool:
    return not data.active.is_empty()

func setup(owner_finder, studio, initial: Dictionary) -> void:
    finder = owner_finder
    app = studio
    # Keep the large gameplay camera separate from the calibrated inset.
    var host = finder.get_parent()
    eye = Camera3D.new()
    eye.environment = host.preview.environment
    eye.cull_mask = host.preview.cull_mask
    eye.fov = host.preview.fov
    host.add_child(eye)
    eye.current = true
    data = initial
    make_inspector()
    make_jobs()
    var card := Panel.new()
    card.position = Vector2(40,447)
    card.size = Vector2(423,390)
    card.add_theme_stylebox_override("panel",app.box(Color("0c2332f5")))
    add_child(card)
    app.label(card,model_title,"",20,15,21,app.PAPER)
    app.label(card,input_note,"",21,51,17,AREA)
    dropdown(card,family,Rect2(20,88,174,49))
    dropdown(card,variant,Rect2(204,88,199,49))
    family.item_selected.connect(fill)
    app.button(card,load_button,"모델 불러오기",Rect2(20,150,227,51),apply_model)
    app.button(card,manual,"수동 조작",Rect2(258,150,145,51),send.bind(["model",""]))
    manual.disabled = not learned()
    manual.modulate.a = 0.5 if manual.disabled else 1.0
    var divider := ColorRect.new()
    divider.color = Color("335363")
    divider.position = Vector2(20,221)
    divider.size = Vector2(383,1)
    card.add_child(divider)
    app.label(card,layout_title,"",21,238,21,app.PAPER)
    app.label(card,Label.new(),"초기 위치 편집",21,272,17,app.MUTED)
    app.button(card,shuffle,"다음 배치",Rect2(244,242,159,49),send.bind("shuffle"))
    app.label(card,guide,"",21,309,18,app.MUTED)
    refresh(initial)

func dropdown(parent: Panel, node: OptionButton, bounds: Rect2) -> void:
    node.position = bounds.position
    node.size = bounds.size
    node.fit_to_longest_item = false
    node.focus_mode = Control.FOCUS_NONE
    node.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
    node.add_theme_font_override("font",app.font)
    node.add_theme_font_size_override("font_size",18)
    node.add_theme_stylebox_override("normal",app.box(Color("243e50"),8))
    node.add_theme_stylebox_override("hover",app.box(Color("29685f"),8))
    var popup := node.get_popup()
    popup.max_size = Vector2i(480,520)
    popup.add_theme_font_override("font",app.font)
    popup.add_theme_font_size_override("font_size",19)
    popup.add_theme_constant_override("v_separation",12)
    parent.add_child(node)

func fill(index: int) -> void:
    variant.clear()
    for row in groups[family.get_item_text(index)]:
        variant.add_item(row[2])
        variant.set_item_metadata(variant.item_count-1,row[0])

func apply_model() -> void:
    app.tip("모델을 불러오는 중입니다. 첫 실행은 조금 걸릴 수 있어요.")
    send(["model",variant.get_selected_metadata()])

func send(command) -> void:
    cancel()
    finder.events.append(command)

func refresh(ui: Dictionary) -> void:
    data = ui
    if episode != data.episode:
        bind_episode()
    eye.global_transform = finder.get_parent().pose(data.views[data.main_camera])
    app.robot_buttons(data)
    if app.menu.visible and not drag.is_empty():
        cancel()
    refresh_inspector()
    var running := refresh_jobs()
    family.disabled = running or groups.is_empty()
    variant.disabled = family.disabled
    load_button.disabled = running or groups.is_empty() or data.path_status=="checking"
    shuffle.disabled = running or data.path_status=="checking"
    manual.disabled = running or not learned() or data.path_status=="checking"
    manual.modulate.a = 0.5 if manual.disabled else 1.0
    load_button.modulate.a = 0.5 if load_button.disabled else 1.0
    if running:
        cancel()
        guide.modulate = AREA
        guide.text = "GPU 작업 중   ·   조작 일시 정지\n종료 후 같은 초기 배치로 돌아와요."
    elif data.get("patch")!=null:
        guide.text = "두 슬라이더로 범위를 조절하세요.\n장시간 작업   ·   R로 편집 취소"
    elif not data.result.is_empty():
        cancel()
        var reason: String = {"placed":"배치 성공", "time_limit":"제한 시간 종료","error":"실행 오류"}.get(data.result,"배치 실패")
        guide.text = reason + "   ·   R로 같은 배치 다시 시도\n모델을 바꿔 결과를 비교해 보세요."
        guide.modulate = AREA if data.result=="placed" else BLOCK
    elif data.path_status=="checking":
        cancel()
        guide.text = "전체 경로를 확인하고 있어요."
    elif not data.editable:
        cancel()
        guide.text = "R로 처음으로 돌아가면 배치할 수 있어요.\n모델 교체 시 같은 배치에서 다시 시작해요."
    elif data.main_camera == "wrist":
        guide.text = "메인을 고정 시점으로 바꾸면\n블록과 목표를 옮길 수 있어요."
    elif drag.is_empty():
        guide.text = "노란 블록이나 초록 링을 드래그하세요.\n민트색은 이동 영역" + (", 점선은 학습 영역" if not data.regions.is_empty() else "")
    queue_redraw()

func cancel() -> void:
    pending_point = false
    drag = ""
    hover = ""
    queue_redraw()

func xyz(v: Array) -> Vector3:
    return Vector3(v[0],v[1],v[2])

func table(v: Vector3) -> Vector3:
    return Vector3(v.x,data.center[1],v.z)

func hit(mouse: Vector2) -> String:
    var closest := 46.0
    var name_hit := ""
    for kind in ["block","goal"]:
        var d := eye.unproject_position(xyz(data[kind])).distance_to(mouse)
        if d < closest:
            closest = d
            name_hit = kind
    return name_hit

func ray(mouse: Vector2) -> Vector3:
    var p := eye.project_ray_origin(mouse)
    var d := eye.project_ray_normal(mouse)
    if absf(d.y)<0.00001:
        return p+d*eye.far
    return p+d*((data.center[1]-p.y)/d.y)

func update_drag(mouse: Vector2) -> void:
    ghost = table(ray(mouse)+offset)
    var delta := ghost-xyz(data.center)
    var other := table(xyz(data.goal if drag=="block" else data.block))
    allowed = -delta.z>=data.near and delta.length()<=data.far and ghost.distance_to(other)>=data.clearance
    pending_point = true
    reach.text = "놓으면 경로 검사" if allowed else "접근 불가  ·  이동 영역 확인"
    reach.modulate = BLOCK if allowed else BAD
    guide.text = ("놓아서 이동하기" if allowed else "범위 밖이거나 블록과 링이 겹쳐요.")+"\n오른쪽 클릭으로 취소"
    queue_redraw()

func handle(e: InputEvent) -> bool:
    if e is InputEventKey:
        if not drag.is_empty():
            return true
        return learned() and e.keycode not in [KEY_N,KEY_SPACE,KEY_R,KEY_P,KEY_C,KEY_M,KEY_V,KEY_1,KEY_2,KEY_3]
    if data.path_status=="checking":
        return true
    if data.get("patch")!=null or data.main_camera == "wrist" or not data.editable or not e is InputEventMouse:
        return false
    if drag.is_empty():
        hover = hit(e.position)
        queue_redraw()
    if e is InputEventMouseButton:
        if e.button_index==MOUSE_BUTTON_RIGHT and e.pressed:
            cancel()
        if e.button_index==MOUSE_BUTTON_LEFT:
            if e.pressed and not hover.is_empty():
                gesture += 1
                drag = hover
                offset = table(xyz(data[drag]))-ray(e.position)
                update_drag(e.position)
            elif not e.pressed and not drag.is_empty():
                update_drag(e.position)
                if allowed:
                    send(["move",drag,[ghost.x,ghost.y,ghost.z]])
                else:
                    app.tip("이동 가능한 영역에 놓아 주세요. 블록과 링은 겹칠 수 없어요.")
                    cancel()
                get_viewport().set_input_as_handled()
                return true
    if not drag.is_empty():
        update_drag(e.position)
        get_viewport().set_input_as_handled()
        return true
    return false

func arc_points(center: Vector3, r: float, start: float, end: float, count: int) -> PackedVector2Array:
    var points := PackedVector2Array()
    for i in count+1:
        var a := lerpf(start,end,float(i)/count)
        points.append(eye.unproject_position(center+Vector3(-sin(a),0,-cos(a))*r))
    return points

func _draw() -> void:
    bands.clear()
    if data.is_empty() or data.main_camera == "wrist" or not data.editable or app.menu.visible:
        return
    var o := xyz(data.center)
    if data.get("patch")!=null:
        var patch_r: Array = data.patch.radius_m
        var patch_a: Array = data.patch.yaw_rad
        var poly := arc_points(o,patch_r[0],patch_a[0],patch_a[1],24)
        poly.append_array(arc_points(o,patch_r[1],patch_a[1],patch_a[0],24))
        var shade := AREA if data.patch_ok else BAD
        draw_colored_polygon(poly,Color(shade,0.32))
        poly.append(poly[0])
        draw_polyline(poly,shade,3,true)
    var limit := acos(data.near/data.far)
    var area := arc_points(o,data.far,-limit,limit,72)
    var focused := not hover.is_empty() or not drag.is_empty()
    draw_colored_polygon(area,Color(AREA,0.16 if focused else 0.055))
    area.append(area[0])
    draw_polyline(area,Color(AREA,0.85 if focused else 0.43),2.5,true)
    for kind in ["block","goal"]:
        var tint := BLOCK if kind=="block" else GOAL
        for region in data.regions:
            var spec: Dictionary = region[kind]
            var r: Array = spec.radius_m
            var yaw: Array = spec.yaw_rad
            var band := arc_points(o,r[0],yaw[0],yaw[1],16)
            band.append_array(arc_points(o,r[1],yaw[1],yaw[0],16))
            bands.append(band)
            for i in band.size():
                if i==16 or i==33:
                    draw_dashed_line(band[i],band[(i+1)%band.size()],Color(tint,0.95),2,4)
                elif i%2==0:
                    draw_line(band[i],band[i+1],Color(tint,0.95),2,true)
        var p := xyz(data[kind])
        var mouse_over: bool = hover==kind
        var c := eye.unproject_position(p)
        draw_arc(c,43 if mouse_over else 38,0,TAU,60,Color(tint,0.98 if mouse_over else 0.48),3 if mouse_over else 2,true)
        if not drag.is_empty() and drag!=kind:
            var zone := arc_points(table(p),data.clearance,0,TAU,60)
            draw_colored_polygon(zone,Color(BAD,0.16))
            draw_polyline(zone,Color(BAD,0.7),2,true)
    if not drag.is_empty():
        var color := (BLOCK if drag=="block" else GOAL) if allowed else BAD
        var end := eye.unproject_position(ghost)
        draw_dashed_line(eye.unproject_position(xyz(data[drag])),end,color,2,7)
        if drag=="goal":
            var ring := arc_points(ghost,data.ring,0,TAU,48)
            draw_polyline(ring,Color(color,0.82),8,true)
        else:
            var angle := atan2(ghost.x-o.x,o.z-ghost.z)
            var base := PackedVector2Array()
            var top := PackedVector2Array()
            for corner in [Vector2(-1,-1),Vector2(1,-1),Vector2(1,1),Vector2(-1,1)]:
                var local := Vector3(corner.x*data.size[1],0,corner.y*data.size[0])*0.5
                var at := ghost+local.rotated(Vector3.UP,-angle)
                base.append(eye.unproject_position(at))
                top.append(eye.unproject_position(at+Vector3.UP*data.size[2]))
            for i in 4:
                draw_line(base[i],top[i],color,2,true)
            draw_colored_polygon(top,Color(color,0.42))
            top.append(top[0])
            base.append(base[0])
            draw_polyline(top,color,2,true)
            draw_polyline(base,color,2,true)
