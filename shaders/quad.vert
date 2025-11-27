#version 450

// Push constants for per-instance data
layout(push_constant) uniform PushConstants {
    vec2 position;    // Position in pixels
    vec2 size;        // Size in pixels
    vec2 screenSize;  // Screen dimensions
    vec4 color;       // RGBA color (passed to fragment)
} push;

// Quad vertices (two triangles)
vec2 vertices[6] = vec2[](
    vec2(0.0, 0.0),  // Bottom-left
    vec2(1.0, 0.0),  // Bottom-right
    vec2(0.0, 1.0),  // Top-left
    vec2(1.0, 0.0),  // Bottom-right
    vec2(1.0, 1.0),  // Top-right
    vec2(0.0, 1.0)   // Top-left
);

layout(location = 0) out vec4 fragColor;

void main() {
    vec2 vertex = vertices[gl_VertexIndex];

    // Scale vertex by size
    vec2 pos = push.position + vertex * push.size;

    // Convert from pixel coordinates to NDC (-1 to 1)
    vec2 ndc = (pos / push.screenSize) * 2.0 - 1.0;

    // Flip Y axis (Vulkan has Y pointing down)
    ndc.y = -ndc.y;

    gl_Position = vec4(ndc, 0.0, 1.0);
    fragColor = push.color;
}
