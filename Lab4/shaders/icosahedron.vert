#version 450

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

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

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;

void main() {
    vec4 world = obj.model * vec4(in_pos, 1.0);
    v_world_pos = world.xyz;
    v_normal = transpose(inverse(mat3(obj.model))) * in_normal;
    v_uv = in_uv;
    gl_Position = scene.viewproj * world;
}