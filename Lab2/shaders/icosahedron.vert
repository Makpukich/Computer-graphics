#version 450

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;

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

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;

void main() {
    vec4 world = u.model * vec4(in_pos, 1.0);
    v_world_pos = world.xyz;
    v_normal = transpose(inverse(mat3(u.model))) * in_normal;
    gl_Position = u.viewproj * world;
}