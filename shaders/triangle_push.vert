#version 450

// Push constants - using scalar floats to avoid alignment issues
layout(push_constant) uniform PushConstants {
    float offsetX;
    float offsetY;
    float r;
    float g;
    float b;
    float a;
} push;

// Hardcoded triangle vertices
vec2 positions[3] = vec2[](
    vec2(0.0, -0.15),
    vec2(0.15, 0.15),
    vec2(-0.15, 0.15)
);

layout(location = 0) out vec4 fragColor;

void main() {
    vec2 pos = positions[gl_VertexIndex] + vec2(push.offsetX, push.offsetY);
    gl_Position = vec4(pos, 0.0, 1.0);
    fragColor = vec4(push.r, push.g, push.b, push.a);
}
