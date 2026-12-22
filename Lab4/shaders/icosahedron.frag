#version 450

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;

layout(set = 0, binding = 0) uniform Scene {
    mat4 viewproj;
    mat4 light_viewproj;
    vec4 camera_pos;
    vec4 light_dir;
    vec4 light_color;
    vec4 ambient;
    vec4 shadow_params;
} scene;

layout(set = 0, binding = 1) uniform Model {
    mat4 model;
    vec4 specular;
} obj;

layout(set = 1, binding = 0) uniform sampler2D albedo_tex;
layout(set = 1, binding = 1) uniform sampler2DShadow shadow_map;

layout(location = 0) out vec4 out_color;

float shadow_factor(vec3 N, vec3 L) {
    vec4 lp = scene.light_viewproj * vec4(v_world_pos, 1.0);
    vec3 p = lp.xyz / lp.w;
    vec2 uv = p.xy * 0.5 + 0.5;
    if (p.z > 1.0 || p.z < 0.0) return 1.0;
    float bias = max(scene.shadow_params.x * (1.0 - dot(N, L)), scene.shadow_params.x * 0.1);
    return texture(shadow_map, vec3(uv, p.z - bias));
}

void main() {
    vec3 albedo = texture(albedo_tex, v_uv).rgb;

    vec3 N = normalize(v_normal);
    vec3 V = normalize(scene.camera_pos.xyz - v_world_pos);
    vec3 L = normalize(-scene.light_dir.xyz);
    vec3 H = normalize(L + V);

    float diff = max(dot(N, L), 0.0);
    float spec = diff > 0.0 ? pow(max(dot(N, H), 0.0), obj.specular.w) : 0.0;
    float shadow = shadow_factor(N, L);

    vec3 color = scene.ambient.rgb * albedo
               + shadow * scene.light_color.rgb * (albedo * diff + obj.specular.rgb * spec);

    out_color = vec4(color, 1.0);
}