#version 450

layout(location = 0) in vec3 in_pos;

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

void main() {
    gl_Position = scene.light_viewproj * obj.model * vec4(in_pos, 1.0);
}