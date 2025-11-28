#version 450

layout(location = 0) in vec4 fragColor;
layout(location = 1) flat in uint fragWorldId;

layout(location = 0) out vec4 outColor;

// Screen dimensions (must match config.py)
const float SCREEN_WIDTH = 800.0;
const float SCREEN_HEIGHT = 600.0;

void main() {
    // Calculate which quadrant this fragment should be in based on world_id
    // world_id 0: top-left     (x < half, y < half)
    // world_id 1: top-right    (x >= half, y < half)
    // world_id 2: bottom-left  (x < half, y >= half)
    // world_id 3: bottom-right (x >= half, y >= half)

    float halfWidth = SCREEN_WIDTH * 0.5;
    float halfHeight = SCREEN_HEIGHT * 0.5;

    uint col = fragWorldId & 1u;   // 0 or 1
    uint row = fragWorldId >> 1u;  // 0 or 1

    // Calculate expected bounds for this world_id
    float minX = col * halfWidth;
    float maxX = minX + halfWidth;
    float minY = row * halfHeight;
    float maxY = minY + halfHeight;

    // Discard fragments outside their quadrant
    if (gl_FragCoord.x < minX || gl_FragCoord.x >= maxX ||
        gl_FragCoord.y < minY || gl_FragCoord.y >= maxY) {
        discard;
    }

    outColor = fragColor;
}
