#version 450

// Instance data from storage buffer (48 bytes, std430 aligned)
struct InstanceData {
    vec2 position;   // 8 bytes (offset 0)
    vec2 scale;      // 8 bytes (offset 8)
    vec4 color;      // 16 bytes (offset 16)
    float world_id;  // 4 bytes (offset 32)
    float _pad1;     // 4 bytes (offset 36)
    float _pad2;     // 4 bytes (offset 40)
    float _pad3;     // 4 bytes (offset 44) - total 48 bytes (multiple of 16)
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
layout(location = 1) flat out uint fragWorldId;

void main() {
    InstanceData inst = instances[gl_InstanceIndex];

    // Apply scale and position in original coordinate space
    vec2 pos = vertices[gl_VertexIndex] * inst.scale + inst.position;

    // Map to quadrant based on world_id:
    // world_id 0: top-left     (-1 to 0, -1 to 0 in Vulkan coords)
    // world_id 1: top-right    (0 to 1, -1 to 0)
    // world_id 2: bottom-left  (-1 to 0, 0 to 1)
    // world_id 3: bottom-right (0 to 1, 0 to 1)

    uint wid = uint(inst.world_id);
    float col = float(wid & 1u);   // 0 or 1
    float row = float(wid >> 1u);  // 0 or 1

    // Scale to half size and offset to quadrant
    pos = pos * 0.5;
    pos.x += col - 0.5;  // -0.5 for col 0, +0.5 for col 1
    pos.y += row - 0.5;  // -0.5 for row 0, +0.5 for row 1

    gl_Position = vec4(pos, 0.0, 1.0);
    fragColor = inst.color;
    fragWorldId = wid;
}
