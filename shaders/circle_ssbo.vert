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

// Quad vertices (two triangles forming a square)
// UV coordinates go from -1 to 1 so we can check distance from center
vec2 vertices[6] = vec2[](
    // Triangle 1
    vec2(-1.0, -1.0),
    vec2( 1.0, -1.0),
    vec2( 1.0,  1.0),
    // Triangle 2
    vec2(-1.0, -1.0),
    vec2( 1.0,  1.0),
    vec2(-1.0,  1.0)
);

// Aspect ratio correction (1920/1080 = 16/9)
const float ASPECT_RATIO = 1920.0 / 1080.0;

layout(location = 0) out vec4 fragColor;
layout(location = 1) flat out uint fragWorldId;
layout(location = 2) out vec2 fragUV;  // For circle calculation

void main() {
    InstanceData inst = instances[gl_InstanceIndex];

    // Get quad vertex and use as UV for circle calculation
    vec2 quadVertex = vertices[gl_VertexIndex];
    fragUV = quadVertex;  // Pass to fragment shader

    // Apply scale (multiply by 0.1 to match original triangle size)
    // Correct for aspect ratio: shrink X to make circles round
    vec2 aspectScale = vec2(1.0 / ASPECT_RATIO, 1.0);
    vec2 pos = quadVertex * 0.1 * inst.scale * aspectScale + inst.position;

    // Map to 4x4 grid based on world_id (0-15)
    uint wid = uint(inst.world_id);
    float col = float(wid & 3u);   // 0, 1, 2, or 3
    float row = float(wid >> 2u);  // 0, 1, 2, or 3

    // Scale to quarter size and offset to cell
    pos = pos * 0.25;
    pos.x += (col - 1.5) * 0.5;  // -0.75, -0.25, +0.25, +0.75
    pos.y += (row - 1.5) * 0.5;  // -0.75, -0.25, +0.25, +0.75

    gl_Position = vec4(pos, 0.0, 1.0);
    fragColor = inst.color;
    fragWorldId = wid;
}
