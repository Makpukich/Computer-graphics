#version 450

layout(push_constant) uniform PC {
    mat4 model;
    mat4 viewproj;
} pc;

layout(location = 0) flat out vec3 v_color;

const float t = 1.618033988749895;

const vec3 V[12] = vec3[](
    vec3(-1, t, 0), vec3(1, t, 0), vec3(-1, -t, 0), vec3(1, -t, 0),
    vec3(0, -1, t), vec3(0, 1, t), vec3(0, -1, -t), vec3(0, 1, -t),
    vec3(t, 0, -1), vec3(t, 0, 1), vec3(-t, 0, -1), vec3(-t, 0, 1)
);

const int F[60] = int[](
    0, 11, 5,  0, 5, 1,  0, 1, 7,  0, 7, 10,  0, 10, 11,
    1, 5, 9,  5, 11, 4,  11, 10, 2,  10, 7, 6,  7, 1, 8,
    3, 9, 4,  3, 4, 2,  3, 2, 6,  3, 6, 8,  3, 8, 9,
    4, 9, 5,  2, 4, 11,  6, 2, 10,  8, 6, 7,  9, 8, 1
);

void main() {
    int f = gl_VertexIndex / 3;
    int k = gl_VertexIndex % 3;

    vec3 a = normalize(V[F[f * 3 + 0]]);
    vec3 b = normalize(V[F[f * 3 + 1]]);
    vec3 c = normalize(V[F[f * 3 + 2]]);

    if (dot(cross(b - a, c - a), a) < 0.0) {
        vec3 tmp = b;
        b = c;
        c = tmp;
    }

    vec3 p = (k == 0) ? a : ((k == 1) ? b : c);

    vec3 wa = (pc.model * vec4(a, 1.0)).xyz;
    vec3 wb = (pc.model * vec4(b, 1.0)).xyz;
    vec3 wc = (pc.model * vec4(c, 1.0)).xyz;
    vec3 n = normalize(cross(wb - wa, wc - wa));

    float d = max(dot(n, normalize(vec3(0.5, 0.8, 0.6))), 0.0);
    vec3 base = 0.5 + 0.5 * sin(float(f) * 0.9 + vec3(0.0, 2.0, 4.0));
    v_color = base * (0.2 + 0.8 * d);

    gl_Position = pc.viewproj * pc.model * vec4(p, 1.0);
}