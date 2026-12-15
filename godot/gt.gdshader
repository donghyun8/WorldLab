shader_type spatial;
render_mode unshaded, fog_disabled, shadows_disabled, cull_back;
uniform int label = 0;
uniform mat3 rays;
varying flat vec4 face;

void vertex() {
    // CUSTOM0 is the actual triangle normal, independent of shading normals.
    vec3 n = MODELVIEW_NORMAL_MATRIX * CUSTOM0.xyz;
    vec3 p = (MODELVIEW_MATRIX * vec4(VERTEX, 1.0)).xyz;
    face = vec4(n, dot(p, n));
}

void fragment() {
    if (label != 0) {
        // Two exact byte lanes. Never convert the whole ID to a half.
        ALBEDO = vec3(float(label & 255), float(label >> 8), 0.0) / 256.0;
    } else {
        // Each binary16 lane holds at most 11 significant bits, exactly.
        vec3 ray = rays * vec3(FRAGCOORD.xy, 1.0);
        uint bits = floatBitsToUint(face.w / dot(face.xyz, ray));
        ALBEDO = vec3(float(bits & 2047u), float((bits >> 11u) & 2047u),
                      float(bits >> 22u)) / 2048.0;
    }
}
