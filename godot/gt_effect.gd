extends CompositorEffect

# The callback runs before built-in tonemapping. RD resources stay on the render thread.
var label := false
var rd: RenderingDevice
var shader := RID()
var pipeline := RID()
var output := RID()
var sampler := RID()
var size := Vector2i.ZERO
var formats := {}
var completed := 0
var finder := false
var display := RID()


func _init() -> void:
    effect_callback_type = EFFECT_CALLBACK_TYPE_POST_TRANSPARENT


func _prepare() -> void:
    rd = RenderingServer.get_rendering_device()
    var source := RDShaderSource.new()
    var code := FileAccess.get_file_as_string("res://decode.glsl.txt")
    if label:
        code = code.replace("#version 450", "#version 450\n#define LABEL")
    if finder:
        code = code.replace("#version 450","#version 450\n#define FINDER")
    source.source_compute = code
    var spirv := rd.shader_compile_spirv_from_source(source)
    if not spirv.compile_error_compute.is_empty():
        push_error(spirv.compile_error_compute)
        return
    shader = rd.shader_create_from_spirv(spirv)
    pipeline = rd.compute_pipeline_create(shader)
    var state := RDSamplerState.new()
    state.mag_filter = RenderingDevice.SAMPLER_FILTER_NEAREST
    state.min_filter = RenderingDevice.SAMPLER_FILTER_NEAREST
    sampler = rd.sampler_create(state)


func _render_callback(_stage: int, data: RenderData) -> void:
    if not shader.is_valid():
        _prepare()
    if not pipeline.is_valid():
        return
    var buffers: RenderSceneBuffersRD = data.get_render_scene_buffers()
    var src := buffers.get_color_layer(0)
    var frame_size := buffers.get_internal_size()
    if frame_size != size:
        if output.is_valid():
            rd.free_rid(output)
        if display.is_valid():
            rd.free_rid(display)
        size = frame_size
        var fmt := RDTextureFormat.new()
        fmt.width = size.x
        fmt.height = size.y
        fmt.format = RenderingDevice.DATA_FORMAT_R16_UINT if label else RenderingDevice.DATA_FORMAT_R32_SFLOAT
        fmt.usage_bits = RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
        output = rd.texture_create(fmt, RDTextureView.new())
        if finder:
            fmt.format = RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM
            fmt.usage_bits = RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
            display = rd.texture_create(fmt, RDTextureView.new())
    formats = {"packed": rd.texture_get_format(src).format,
        "z_test": rd.texture_get_format(buffers.get_depth_layer(0)).format,
        "target": rd.texture_get_format(output).format}
    var inp := RDUniform.new()
    inp.uniform_type = RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE
    inp.binding = 0
    inp.add_id(sampler)
    inp.add_id(src)
    var dst := RDUniform.new()
    dst.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
    dst.binding = 1
    dst.add_id(output)
    var uniforms: Array[RDUniform] = [inp,dst]
    if finder:
        var out_view := RDUniform.new()
        out_view.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
        out_view.binding = 2
        out_view.add_id(display)
        uniforms.append(out_view)
    var bindings := UniformSetCacheRD.get_cache(shader, 0, uniforms)
    var list := rd.compute_list_begin()
    rd.compute_list_bind_compute_pipeline(list, pipeline)
    rd.compute_list_bind_uniform_set(list, bindings, 0)
    rd.compute_list_dispatch(list, ceili(size.x / 8.0), ceili(size.y / 8.0), 1)
    rd.compute_list_end()
    completed += 1


func release() -> void:
    for rid in [display, output, sampler, shader]:
        if rid.is_valid():
            rd.free_rid(rid)
