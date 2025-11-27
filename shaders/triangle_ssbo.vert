#version 450

// Instance data from storage buffer
struct InstanceData {
    vec2 position;
    vec2 scale;
    vec4 color;
};

layout(std430, set = 0, binding = 0) readonly buffer InstanceBuffer {
    InstanceData instances[];
};

// Hardcoded triangle vertices (small triangle)
vec2 vertices[3] = vec2[](
    vec2(0.0, -0.1),
    vec2(0.1, 0.1),
    vec2(-0.1, 0.1)
);

layout(location = 0) out vec4 fragColor;

void main() {
    InstanceData inst = instances[gl_InstanceIndex];

    // Apply scale and position
    vec2 pos = vertices[gl_VertexIndex] * inst.scale + inst.position;

    gl_Position = vec4(pos, 0.0, 1.0);
    fragColor = inst.color;
}
