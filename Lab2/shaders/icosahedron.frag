#version 450

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;

layout(set = 0, binding = 0) uniform Scene {
    mat4 model;
    mat4 viewproj;
    vec4 camera_pos;
    vec4 light_dir;
    vec4 light_color;
    vec4 ambient;
    vec4 albedo;
    vec4 specular;
} u;

layout(location = 0) out vec4 out_color;

void main() {
    vec3 N = normalize(v_normal);
    vec3 V = normalize(u.camera_pos.xyz - v_world_pos);
    vec3 L = normalize(-u.light_dir.xyz);
    vec3 H = normalize(L + V);

    float diff = max(dot(N, L), 0.0);
    float spec = diff > 0.0 ? pow(max(dot(N, H), 0.0), u.specular.w) : 0.0;

    vec3 color = u.ambient.rgb * u.albedo.rgb
               + u.light_color.rgb * (u.albedo.rgb * diff + u.specular.rgb * spec);

    out_color = vec4(color, 1.0);
}