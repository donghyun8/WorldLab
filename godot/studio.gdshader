shader_type spatial;
render_mode cull_back, diffuse_burley;
uniform sampler2D labels : source_color, filter_nearest, repeat_disable;
uniform float warmth = 1.0;
varying vec3 pos;
void vertex(){
    pos = VERTEX;
}
float noise2(vec2 p) {
    vec2 i=floor(p), f=fract(p);
    f=f*f*(3.-2.*f);
    vec4 v=fract(sin(dot(i,vec2(12.31,68.5))+vec4(0.,12.31,68.5,80.81))*4713.23);
    return mix(mix(v.x,v.y,f.x),mix(v.z,v.w,f.x),f.y);
}
void fragment(){
    vec3 base=COLOR.rgb;
    float kind=round(-UV.x);
    ROUGHNESS=.68;
    vec2 xz=pos.xz+pos.y*vec2(.01,1.);
    if(UV.x>=0.) {
        base=texture(labels,UV).rgb;
    } else if(kind==2.) {
        vec2 uv=xz*vec2(2.,60.);
        uv.y+=noise2(xz*3.)*1.4;
        base*=.77+.21*noise2(uv)+.12*noise2(uv*4.)+.07*sin(uv.y*2.);
        ROUGHNESS=.51;
    } else if(kind==3.) {
        vec2 tile=abs(fract(pos.xz/1.65)-.5);
        base*=.85+.085*noise2(xz*4.)+.08*noise2(xz*140.);
        base*=mix(.6,1.,smoothstep(.0,.004,min(tile.x,tile.y)));
    } else if(kind==4.) {
        base*=.935+.065*noise2((pos.xy+pos.zy)*80.);
    } else if(kind==5.) {
        METALLIC=.38;
        ROUGHNESS=.38;
    } else if(kind==6.) {
        EMISSION=base*1.55;
    } else if(kind==8.) {
        base*=mix(.25,1.,smoothstep(.12,.18,length(fract(pos.xy*19.)-.5)));
    }
    vec3 world_n=normalize((INV_VIEW_MATRIX*vec4(NORMAL,0.)).xyz);
    float fill=clamp(.79+.24*world_n.y-.12*world_n.x+.06*world_n.z,.38,1.);
    if (kind==4.) fill=.98;
    ALBEDO=base*fill*vec3(1.0,warmth,warmth);
}
