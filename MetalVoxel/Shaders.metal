//
//  Shaders.metal
//  MetalVoxel
//
//  Created by Tatsuya Ogawa on 2025/12/25.
//

#include <metal_stdlib>
#include <simd/simd.h>

#import "ShaderTypes.h"

using namespace metal;

struct VSOut {
    float4 position [[position]];
    float3 normalView;
    float3 normalModel;
    float3 viewPos;
    float3 modelPos;
};

vertex VSOut voxelVertexShader(device const VoxelVertex *vertices [[buffer(BufferIndexVoxelVertices)]],
                               constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]],
                               uint vid [[vertex_id]]) {
    VSOut out;
    float4 pos = float4(vertices[vid].position, 1.0);
    float4 worldPos = uniforms.modelViewMatrix * pos;
    out.position = uniforms.projectionMatrix * worldPos;
    float3 n = (uniforms.modelViewMatrix * float4(vertices[vid].normal, 0.0)).xyz;
    out.normalView = normalize(n);
    out.normalModel = normalize(vertices[vid].normal);
    out.viewPos = worldPos.xyz;
    out.modelPos = vertices[vid].position;
    return out;
}

inline float2 equirectangularUV(float3 n) {
    float3 nn = normalize(n);
    float u = atan2(nn.z, nn.x) * (0.5f / M_PI_F) + 0.5f;
    float v = 0.5f - asin(clamp(nn.y, -1.0f, 1.0f)) / M_PI_F;
    return float2(u, v);
}

inline float3 decodeNormal(float3 c) {
    return normalize(c * 2.0 - 1.0);
}

inline float3 decodeNormalDX(float3 c) {
    float3 n = c * 2.0 - 1.0;
    n.y = -n.y;
    return normalize(n);
}

float2 getWaveOffset(float2 uv, float time) {
    float2 offset = float2(0.0);
    
    // Pole attenuation: reduce waves near top/bottom to avoid aliasing artifacts
    float poleAtten = smoothstep(0.0, 0.15, uv.y) * smoothstep(1.0, 0.85, uv.y);
    
    // Wave 1: Main swell
    float2 dir1 = normalize(float2(0.8, 0.4));
    float freq1 = 50.0;
    float phase1 = dot(uv, dir1) * freq1 + time * 0.8;
    offset += dir1 * cos(phase1);
    
    // Wave 2: Crossing swell
    float2 dir2 = normalize(float2(-0.5, 0.7));
    float freq2 = 90.0;
    float phase2 = dot(uv, dir2) * freq2 + time * 1.1;
    offset += dir2 * cos(phase2) * 0.5;
    
    // Wave 3: Detail
    float2 dir3 = normalize(float2(0.2, -0.9));
    float freq3 = 160.0;
    float phase3 = dot(uv, dir3) * freq3 + time * 1.4;
    offset += dir3 * cos(phase3) * 0.25;
    
    return offset * poleAtten;
}

fragment float4 voxelFragmentShader(VSOut in [[stage_in]],
                                    constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]],
                                    texture2d<float> colorTex [[texture(TextureIndexColor)]],
                                    texture2d<float> normalTex [[texture(TextureIndexNormal)]],
                                    texture2d<float> specularTex [[texture(TextureIndexSpecular)]],
                                    texture2d<float> lavaColorTex [[texture(TextureIndexLavaColor)]],
                                    texture2d<float> lavaNormalTex [[texture(TextureIndexLavaNormal)]],
                                    texture2d<float> lavaEmissionTex [[texture(TextureIndexLavaEmission)]],
                                    texture2d<float> rockColorTex [[texture(TextureIndexRockColor)]],
                                    texture2d<float> rockNormalTex [[texture(TextureIndexRockNormal)]],
                                    texture2d<float> rockRoughnessTex [[texture(TextureIndexRockRoughness)]],
                                    texture2d<float> cloudTex [[texture(TextureIndexCloud)]],
                                    sampler colorSampler [[sampler(0)]]) {
    float3 lightDir = normalize(float3(0.4, 0.8, 0.6));
    float3 normalModel = normalize(in.normalModel);
    // Use position for texture mapping to avoid distortions in dents/craters
    // (Texture stays "glued" to the sphere location, regardless of surface slope)
    float2 uv = equirectangularUV(normalize(in.modelPos));
    float seamWidth = 0.004;
    float seamDist = min(uv.x, 1.0 - uv.x);
    float seamBlend = 1.0 - smoothstep(0.0, seamWidth, seamDist);
    float uOther = (uv.x < 0.5) ? (uv.x + 1.0) : (uv.x - 1.0);
    float3 baseColorA = colorTex.sample(colorSampler, uv).rgb;
    float3 baseColorB = colorTex.sample(colorSampler, float2(uOther, uv.y)).rgb;
    float3 baseColor = mix(baseColorA, baseColorB, seamBlend);

    float3 up = (abs(normalModel.y) < 0.999f) ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0);
    float3 tangent = normalize(cross(up, normalModel));
    float3 bitangent = cross(normalModel, tangent);
    float3x3 tbn = float3x3(tangent, bitangent, normalModel);
    float3 normalSampleA = decodeNormal(normalTex.sample(colorSampler, uv).xyz);
    float3 normalSampleB = decodeNormal(normalTex.sample(colorSampler, float2(uOther, uv.y)).xyz);
    float3 normalSample = normalize(mix(normalSampleA, normalSampleB, seamBlend));

    float specA = specularTex.sample(colorSampler, uv).r;
    float specB = specularTex.sample(colorSampler, float2(uOther, uv.y)).r;
    float specStrength = mix(specA, specB, seamBlend);
    float oceanMask = smoothstep(0.45, 0.85, specStrength);
    
    // Improved wave logic
    float time = uniforms.materialParams.w;
    float2 waveA = getWaveOffset(uv, time);
    float2 waveB = getWaveOffset(float2(uOther, uv.y), time);
    float2 wave = mix(waveA, waveB, seamBlend);
    
    // Apply wave to normal (scaled strength)
    normalSample.xy += wave * (0.05 * oceanMask);
    normalSample = normalize(normalSample);

    float3 mappedNormalModel = normalize(tbn * normalSample);
    float3 mappedNormalView = normalize((uniforms.modelViewMatrix * float4(mappedNormalModel, 0.0)).xyz);

    float ndotl = max(dot(mappedNormalView, lightDir), 0.0);
    float3 viewDir = normalize(-in.viewPos);
    float3 halfDir = normalize(lightDir + viewDir);
    float specular = pow(max(dot(mappedNormalView, halfDir), 0.0), 32.0) * specStrength;

    float3 earthShaded = baseColor * (0.25 + 0.75 * ndotl) + float3(specular);

    // --- Dynamic Clouds ---
    float cloudSpeed = 0.03; 
    // Layer 1: Main movement
    float2 cloudOffset1 = float2(time * cloudSpeed, 0.0);
    // Layer 2: Interference movement (slower, slightly different direction)
    float2 cloudOffset2 = float2(time * cloudSpeed * 0.8, time * 0.002);
    
    // Sample Cloud Layer 1
    float2 cuv1 = uv + cloudOffset1;
    float2 cuv1Other = float2(uOther, uv.y) + cloudOffset1;
    float3 c1A = cloudTex.sample(colorSampler, cuv1).rgb;
    float3 c1B = cloudTex.sample(colorSampler, cuv1Other).rgb;
    float3 c1 = mix(c1A, c1B, seamBlend);
    
    // Sample Cloud Layer 2 (No scaling to preserve equirectangular mapping)
    // Just offset differently to create interference pattern
    float2 cuv2 = uv + cloudOffset2;
    float2 cuv2Other = float2(uOther, uv.y) + cloudOffset2;
    float3 c2A = cloudTex.sample(colorSampler, cuv2).rgb;
    float3 c2B = cloudTex.sample(colorSampler, cuv2Other).rgb;
    float3 c2 = mix(c2A, c2B, seamBlend);
    
    // Combine layers
    float cloudVal = (c1.r + c2.r * 0.7) * 0.75; // Increased from 0.6 to 0.75
    
    // Dynamic Density (Spatial & Temporal) using 3D position to avoid polar distortion
    float3 pos = normalModel; // Use unit sphere normal as position
    float densityNoise = sin(pos.x * 10.0 + time * 0.1) * sin(pos.y * 8.0 - time * 0.15) * sin(pos.z * 9.0 + time * 0.12);
    float densityMod = smoothstep(-0.6, 0.6, densityNoise); 
    
    // Global Weather Cycle (Thick "Moku-Moku" vs Thin)
    // Oscillates with multiple frequencies. 
    float weatherCycle = sin(time * 0.06) * 0.7 + sin(time * 0.14) * 0.3 + sin(time * 0.35) * 0.1; 
    
    // densityBoost range: 
    // Increased base and sensitivity to cycle
    float densityBoost = 1.2 + 1.3 * weatherCycle; 

    // Final Cloud Mask
    float rawCloudMask = cloudVal * (densityBoost + 0.5 * densityMod);
    float cloudMask = smoothstep(0.18, 0.7, rawCloudMask);
    
    float cloudEnable = saturate(uniforms.renderFlags.x);
    // Shadow (Fake) - offset mask slightly
    float shadowMask = smoothstep(0.12, 0.6, rawCloudMask - 0.05) * cloudEnable;
    float3 cloudShadowColor = float3(0.0, 0.0, 0.0);
    
    // Composite: Earth -> Shadow -> Cloud
    // Shadow
    earthShaded = mix(earthShaded, earthShaded * 0.6, shadowMask * 0.6); // Darken for shadow
    // Cloud (Add white)
    earthShaded = mix(earthShaded, float3(1.0, 1.0, 1.0), cloudMask * 0.95 * cloudEnable);

    float triplanarScale = uniforms.materialParams.z;
    float3 p = in.modelPos * triplanarScale;
    float3 absN = abs(normalModel);
    float3 weights = pow(absN, 4.0);
    weights /= (weights.x + weights.y + weights.z + 1e-5);

    float2 uvX = p.zy;
    float2 uvY = p.xz;
    float2 uvZ = p.xy;
    float3 lavaColorX = lavaColorTex.sample(colorSampler, uvX).rgb;
    float3 lavaColorY = lavaColorTex.sample(colorSampler, uvY).rgb;
    float3 lavaColorZ = lavaColorTex.sample(colorSampler, uvZ).rgb;
    float3 lavaColor = lavaColorX * weights.x + lavaColorY * weights.y + lavaColorZ * weights.z;

    float3 lavaEmissionX = lavaEmissionTex.sample(colorSampler, uvX).rgb;
    float3 lavaEmissionY = lavaEmissionTex.sample(colorSampler, uvY).rgb;
    float3 lavaEmissionZ = lavaEmissionTex.sample(colorSampler, uvZ).rgb;
    float3 lavaEmission = lavaEmissionX * weights.x + lavaEmissionY * weights.y + lavaEmissionZ * weights.z;
    float flicker = 0.7 + 0.3 * sin(time * 4.0 + dot(p, float3(1.7, 2.1, 2.7)) * 2.0);
    lavaEmission *= flicker;

    float sx = (normalModel.x >= 0.0) ? 1.0 : -1.0;
    float sy = (normalModel.y >= 0.0) ? 1.0 : -1.0;
    float sz = (normalModel.z >= 0.0) ? 1.0 : -1.0;
    float3 nX = decodeNormalDX(lavaNormalTex.sample(colorSampler, uvX).xyz);
    float3 nY = decodeNormalDX(lavaNormalTex.sample(colorSampler, uvY).xyz);
    float3 nZ = decodeNormalDX(lavaNormalTex.sample(colorSampler, uvZ).xyz);
    float3 lavaNormalModel = normalize(float3(nX.z * sx, nX.y, nX.x) * weights.x +
                                        float3(nY.x, nY.z * sy, nY.y) * weights.y +
                                        float3(nZ.x, nZ.y, nZ.z * sz) * weights.z);
    float3 lavaNormalView = normalize((uniforms.modelViewMatrix * float4(lavaNormalModel, 0.0)).xyz);
    float lavaNdotl = max(dot(lavaNormalView, lightDir), 0.0);
    float3 lavaShaded = lavaColor * (0.15 + 0.85 * lavaNdotl) + lavaEmission * 1.2;

    float baseRadius = uniforms.materialParams.x;
    float carveBlend = max(uniforms.materialParams.y, 0.0001);
    // Extremely thin Earth "skin" (1% of carveBlend)
    float shell = max(carveBlend * 0.01, 0.0001);
    float depth = baseRadius - length(in.modelPos);
    float rockStart = shell;
    // Sharper transition to rock (10% of carveBlend)
    float rockBlend = carveBlend * 0.1;
    // Push lava deeper: start lava well after rock has fully transitioned
    // Added explicit thickness for the rock layer (0.5 * carveBlend)
    float lavaStart = rockStart + rockBlend + carveBlend * 0.5;
    float lavaBlend = carveBlend * 0.9;

    float2 rockUvX = uvX;
    float2 rockUvY = uvY;
    float2 rockUvZ = uvZ;
    float3 rockColorX = rockColorTex.sample(colorSampler, rockUvX).rgb;
    float3 rockColorY = rockColorTex.sample(colorSampler, rockUvY).rgb;
    float3 rockColorZ = rockColorTex.sample(colorSampler, rockUvZ).rgb;
    float3 rockColor = rockColorX * weights.x + rockColorY * weights.y + rockColorZ * weights.z;

    float3 rockNormalX = decodeNormalDX(rockNormalTex.sample(colorSampler, rockUvX).xyz);
    float3 rockNormalY = decodeNormalDX(rockNormalTex.sample(colorSampler, rockUvY).xyz);
    float3 rockNormalZ = decodeNormalDX(rockNormalTex.sample(colorSampler, rockUvZ).xyz);
    float3 rockNormalModel = normalize(float3(rockNormalX.z * sx, rockNormalX.y, rockNormalX.x) * weights.x +
                                        float3(rockNormalY.x, rockNormalY.z * sy, rockNormalY.y) * weights.y +
                                        float3(rockNormalZ.x, rockNormalZ.y, rockNormalZ.z * sz) * weights.z);
    float3 rockNormalView = normalize((uniforms.modelViewMatrix * float4(rockNormalModel, 0.0)).xyz);
    float rockNdotl = max(dot(rockNormalView, lightDir), 0.0);
    float rockRoughX = rockRoughnessTex.sample(colorSampler, rockUvX).r;
    float rockRoughY = rockRoughnessTex.sample(colorSampler, rockUvY).r;
    float rockRoughZ = rockRoughnessTex.sample(colorSampler, rockUvZ).r;
    float rockRough = rockRoughX * weights.x + rockRoughY * weights.y + rockRoughZ * weights.z;
    float rockSpec = pow(max(dot(rockNormalView, halfDir), 0.0), 16.0) * (1.0 - rockRough) * 0.2;
    float3 rockShaded = rockColor * (0.2 + 0.8 * rockNdotl) + float3(rockSpec);

    float rockMask = smoothstep(rockStart, rockStart + rockBlend, depth);
    float lavaMask = smoothstep(lavaStart, lavaStart + lavaBlend, depth);
    float3 shaded = mix(earthShaded, rockShaded, rockMask);
    shaded = mix(shaded, lavaShaded, lavaMask);
    return float4(shaded, 1.0);
}

inline uint voxelIndex(uint x, uint y, uint z, uint size) {
    return (z * size + y) * size + x;
}

inline float3 gridPosition(uint x, uint y, uint z, constant VoxelParams &params) {
    return params.origin + float3(x, y, z) * params.voxelSize;
}

bool intersectRayAABB(float3 origin, float3 dir, float3 minB, float3 maxB, thread float &tNear, thread float &tFar) {
    float3 invDir = 1.0 / dir;
    float3 t0 = (minB - origin) * invDir;
    float3 t1 = (maxB - origin) * invDir;
    float3 tMin = min(t0, t1);
    float3 tMax = max(t0, t1);
    tNear = max(max(tMin.x, tMin.y), tMin.z);
    tFar = min(min(tMax.x, tMax.y), tMax.z);
    return tFar >= tNear && tFar > 0;
}

kernel void raycastKernel(device VoxelEdit &edit [[buffer(BufferIndexVoxelEdit)]],
                          constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                          device float *densities [[buffer(BufferIndexVoxelDensities)]],
                          uint3 gid [[thread_position_in_grid]]) {
    if (gid.x > 0 || edit.active == 0 || edit.useRaycast == 0) return;

    float extent = (float(params.size) - 1.0) * params.voxelSize;
    float3 minB = params.origin;
    float3 maxB = params.origin + float3(extent);
    
    float tNear, tFar;
    if (!intersectRayAABB(edit.rayOrigin, edit.rayDirection, minB, maxB, tNear, tFar)) {
        edit.active = 0;
        return;
    }
    
    float t = max(0.0, tNear);
    float step = params.voxelSize * 0.5;
    float3 pos;
    bool hit = false;
    
    while (t <= tFar) {
        pos = edit.rayOrigin + edit.rayDirection * t;
        
        float3 localPos = pos - params.origin;
        int3 coord = int3(round(localPos / params.voxelSize));
        
        if (coord.x >= 0 && coord.x < int(params.size) &&
            coord.y >= 0 && coord.y < int(params.size) &&
            coord.z >= 0 && coord.z < int(params.size)) {
            
            uint idx = voxelIndex(coord.x, coord.y, coord.z, params.size);
            float d = densities[idx];
            
            if (d > params.isoLevel) {
                hit = true;
                break;
            }
        }
        
        t += step;
    }
    
    if (hit) {
        edit.center = pos;
    } else {
        edit.active = 0;
    }
}

kernel void initVoxels(device float *densities [[buffer(BufferIndexVoxelDensities)]],
                       constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                       uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.size || gid.y >= params.size || gid.z >= params.size) {
        return;
    }
    uint idx = voxelIndex(gid.x, gid.y, gid.z, params.size);
    float extent = (float(params.size) - 1.0) * params.voxelSize;
    float3 center = params.origin + float3(extent * 0.5);
    float radius = extent * 0.45;
    float3 pos = gridPosition(gid.x, gid.y, gid.z, params);
    float3 d = pos - center;
    // SDF: Inside is positive
    densities[idx] = radius - length(d);
}

float sdBox(float3 p, float3 b) {
  float3 q = abs(p) - b;
  return length(max(q,0.0)) + min(max(q.x,max(q.y,q.z)),0.0);
}

kernel void applyEdit(device float *densities [[buffer(BufferIndexVoxelDensities)]],
                      constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                      device VoxelEdit &edit [[buffer(BufferIndexVoxelEdit)]],
                      uint3 gid [[thread_position_in_grid]]) {
    if (edit.active == 0 || edit.performCarve == 0) {
        return;
    }
    if (gid.x >= params.size || gid.y >= params.size || gid.z >= params.size) {
        return;
    }
    
    float3 pos = gridPosition(gid.x, gid.y, gid.z, params);
    uint idx = voxelIndex(gid.x, gid.y, gid.z, params.size);
    float currentVal = densities[idx];
    
    float brushVal;
    if (edit.type == 0) {
        // Sphere
        float dist = length(pos - edit.center);
        brushVal = edit.radius - dist; // Positive inside
    } else {
        // Box
        // sdBox returns negative inside. We want positive inside.
        brushVal = -sdBox(pos - edit.center, edit.halfSize);
    }
    
    // Subtraction: min(A, -B)
    // A = currentVal (Positive inside)
    // B = brushVal (Positive inside)
    // -B = dist to brush surface (Negative inside brush)
    densities[idx] = min(currentVal, -brushVal);
}

kernel void clearVertexCounter(device atomic_uint *counter [[buffer(BufferIndexVertexCounter)]],
                               uint3 gid [[thread_position_in_grid]]) {
    if (gid.x == 0 && gid.y == 0 && gid.z == 0) {
        atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
}

constant ushort edgeTable[256] = {
    0x0000, 0x0109, 0x0203, 0x030a, 0x0406, 0x050f, 0x0605, 0x070c,
    0x080c, 0x0905, 0x0a0f, 0x0b06, 0x0c0a, 0x0d03, 0x0e09, 0x0f00,
    0x0190, 0x0099, 0x0393, 0x029a, 0x0596, 0x049f, 0x0795, 0x069c,
    0x099c, 0x0895, 0x0b9f, 0x0a96, 0x0d9a, 0x0c93, 0x0f99, 0x0e90,
    0x0230, 0x0339, 0x0033, 0x013a, 0x0636, 0x073f, 0x0435, 0x053c,
    0x0a3c, 0x0b35, 0x083f, 0x0936, 0x0e3a, 0x0f33, 0x0c39, 0x0d30,
    0x03a0, 0x02a9, 0x01a3, 0x00aa, 0x07a6, 0x06af, 0x05a5, 0x04ac,
    0x0bac, 0x0aa5, 0x09af, 0x08a6, 0x0faa, 0x0ea3, 0x0da9, 0x0ca0,
    0x0460, 0x0569, 0x0663, 0x076a, 0x0066, 0x016f, 0x0265, 0x036c,
    0x0c6c, 0x0d65, 0x0e6f, 0x0f66, 0x086a, 0x0963, 0x0a69, 0x0b60,
    0x05f0, 0x04f9, 0x07f3, 0x06fa, 0x01f6, 0x00ff, 0x03f5, 0x02fc,
    0x0dfc, 0x0cf5, 0x0fff, 0x0ef6, 0x09fa, 0x08f3, 0x0bf9, 0x0af0,
    0x0650, 0x0759, 0x0453, 0x055a, 0x0256, 0x035f, 0x0055, 0x015c,
    0x0e5c, 0x0f55, 0x0c5f, 0x0d56, 0x0a5a, 0x0b53, 0x0859, 0x0950,
    0x07c0, 0x06c9, 0x05c3, 0x04ca, 0x03c6, 0x02cf, 0x01c5, 0x00cc,
    0x0fcc, 0x0ec5, 0x0dcf, 0x0cc6, 0x0bca, 0x0ac3, 0x09c9, 0x08c0,
    0x08c0, 0x09c9, 0x0ac3, 0x0bca, 0x0cc6, 0x0dcf, 0x0ec5, 0x0fcc,
    0x00cc, 0x01c5, 0x02cf, 0x03c6, 0x04ca, 0x05c3, 0x06c9, 0x07c0,
    0x0950, 0x0859, 0x0b53, 0x0a5a, 0x0d56, 0x0c5f, 0x0f55, 0x0e5c,
    0x015c, 0x0055, 0x035f, 0x0256, 0x055a, 0x0453, 0x0759, 0x0650,
    0x0af0, 0x0bf9, 0x08f3, 0x09fa, 0x0ef6, 0x0fff, 0x0cf5, 0x0dfc,
    0x02fc, 0x03f5, 0x00ff, 0x01f6, 0x06fa, 0x07f3, 0x04f9, 0x05f0,
    0x0b60, 0x0a69, 0x0963, 0x086a, 0x0f66, 0x0e6f, 0x0d65, 0x0c6c,
    0x036c, 0x0265, 0x016f, 0x0066, 0x076a, 0x0663, 0x0569, 0x0460,
    0x0ca0, 0x0da9, 0x0ea3, 0x0faa, 0x08a6, 0x09af, 0x0aa5, 0x0bac,
    0x04ac, 0x05a5, 0x06af, 0x07a6, 0x00aa, 0x01a3, 0x02a9, 0x03a0,
    0x0d30, 0x0c39, 0x0f33, 0x0e3a, 0x0936, 0x083f, 0x0b35, 0x0a3c,
    0x053c, 0x0435, 0x073f, 0x0636, 0x013a, 0x0033, 0x0339, 0x0230,
    0x0e90, 0x0f99, 0x0c93, 0x0d9a, 0x0a96, 0x0b9f, 0x0895, 0x099c,
    0x069c, 0x0795, 0x049f, 0x0596, 0x029a, 0x0393, 0x0099, 0x0190,
    0x0f00, 0x0e09, 0x0d03, 0x0c0a, 0x0b06, 0x0a0f, 0x0905, 0x080c,
    0x070c, 0x0605, 0x050f, 0x0406, 0x030a, 0x0203, 0x0109, 0x0000
};

constant short triTable[256][16] = {
    {-1},
    {0, 8, 3, -1},
    {0, 1, 9, -1},
    {1, 8, 3, 9, 8, 1, -1},
    {1, 2, 10, -1},
    {0, 8, 3, 1, 2, 10, -1},
    {9, 2, 10, 0, 2, 9, -1},
    {2, 8, 3, 2, 10, 8, 10, 9, 8, -1},
    {3, 11, 2, -1},
    {0, 11, 2, 8, 11, 0, -1},
    {1, 9, 0, 2, 3, 11, -1},
    {1, 11, 2, 1, 9, 11, 9, 8, 11, -1},
    {3, 10, 1, 11, 10, 3, -1},
    {0, 10, 1, 0, 8, 10, 8, 11, 10, -1},
    {3, 9, 0, 3, 11, 9, 11, 10, 9, -1},
    {9, 8, 10, 10, 8, 11, -1},
    {4, 7, 8, -1},
    {4, 3, 0, 7, 3, 4, -1},
    {0, 1, 9, 8, 4, 7, -1},
    {4, 1, 9, 4, 7, 1, 7, 3, 1, -1},
    {1, 2, 10, 8, 4, 7, -1},
    {3, 4, 7, 3, 0, 4, 1, 2, 10, -1},
    {9, 2, 10, 9, 0, 2, 8, 4, 7, -1},
    {2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1},
    {8, 4, 7, 3, 11, 2, -1},
    {11, 4, 7, 11, 2, 4, 2, 0, 4, -1},
    {9, 0, 1, 8, 4, 7, 2, 3, 11, -1},
    {4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1},
    {3, 10, 1, 3, 11, 10, 7, 8, 4, -1},
    {1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1},
    {4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1},
    {4, 7, 11, 4, 11, 9, 9, 11, 10, -1},
    {9, 5, 4, -1},
    {9, 5, 4, 0, 8, 3, -1},
    {0, 5, 4, 1, 5, 0, -1},
    {8, 5, 4, 8, 3, 5, 3, 1, 5, -1},
    {1, 2, 10, 9, 5, 4, -1},
    {3, 0, 8, 1, 2, 10, 4, 9, 5, -1},
    {5, 2, 10, 5, 4, 2, 4, 0, 2, -1},
    {2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1},
    {9, 5, 4, 2, 3, 11, -1},
    {0, 11, 2, 0, 8, 11, 4, 9, 5, -1},
    {0, 5, 4, 0, 1, 5, 2, 3, 11, -1},
    {2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1},
    {10, 3, 11, 10, 1, 3, 9, 5, 4, -1},
    {4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1},
    {5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1},
    {5, 4, 8, 5, 8, 10, 10, 8, 11, -1},
    {9, 7, 8, 5, 7, 9, -1},
    {9, 3, 0, 9, 5, 3, 5, 7, 3, -1},
    {0, 7, 8, 0, 1, 7, 1, 5, 7, -1},
    {1, 5, 3, 3, 5, 7, -1},
    {9, 7, 8, 9, 5, 7, 10, 1, 2, -1},
    {10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1},
    {8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1},
    {2, 10, 5, 2, 5, 3, 3, 5, 7, -1},
    {7, 9, 5, 7, 8, 9, 3, 11, 2, -1},
    {9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1},
    {2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1},
    {11, 2, 1, 11, 1, 7, 7, 1, 5, -1},
    {9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1},
    {5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1},
    {11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1},
    {11, 10, 5, 7, 11, 5, -1},
    {10, 6, 5, -1},
    {0, 8, 3, 5, 10, 6, -1},
    {9, 0, 1, 5, 10, 6, -1},
    {1, 8, 3, 1, 9, 8, 5, 10, 6, -1},
    {1, 6, 5, 2, 6, 1, -1},
    {1, 6, 5, 1, 2, 6, 3, 0, 8, -1},
    {9, 6, 5, 9, 0, 6, 0, 2, 6, -1},
    {5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1},
    {2, 3, 11, 10, 6, 5, -1},
    {11, 0, 8, 11, 2, 0, 10, 6, 5, -1},
    {0, 1, 9, 2, 3, 11, 5, 10, 6, -1},
    {5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1},
    {6, 3, 11, 6, 5, 3, 5, 1, 3, -1},
    {0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1},
    {3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1},
    {6, 5, 9, 6, 9, 11, 11, 9, 8, -1},
    {5, 10, 6, 4, 7, 8, -1},
    {4, 3, 0, 4, 7, 3, 6, 5, 10, -1},
    {1, 9, 0, 5, 10, 6, 8, 4, 7, -1},
    {10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1},
    {6, 1, 2, 6, 5, 1, 4, 7, 8, -1},
    {1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1},
    {8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1},
    {7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1},
    {3, 11, 2, 7, 8, 4, 10, 6, 5, -1},
    {5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1},
    {0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1},
    {9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1},
    {8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1},
    {5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1},
    {0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1},
    {6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1},
    {10, 4, 9, 6, 4, 10, -1},
    {4, 10, 6, 4, 9, 10, 0, 8, 3, -1},
    {10, 0, 1, 10, 6, 0, 6, 4, 0, -1},
    {8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1},
    {1, 4, 9, 1, 2, 4, 2, 6, 4, -1},
    {3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1},
    {0, 2, 4, 4, 2, 6, -1},
    {8, 3, 2, 8, 2, 4, 4, 2, 6, -1},
    {10, 4, 9, 10, 6, 4, 11, 2, 3, -1},
    {0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1},
    {3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1},
    {6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1},
    {9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1},
    {8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1},
    {3, 11, 6, 3, 6, 0, 0, 6, 4, -1},
    {6, 4, 8, 11, 6, 8, -1},
    {7, 10, 6, 7, 8, 10, 8, 9, 10, -1},
    {0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1},
    {10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1},
    {10, 6, 7, 10, 7, 1, 1, 7, 3, -1},
    {1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1},
    {2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1},
    {7, 8, 0, 7, 0, 6, 6, 0, 2, -1},
    {7, 3, 2, 6, 7, 2, -1},
    {2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1},
    {2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1},
    {1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1},
    {11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1},
    {8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1},
    {0, 9, 1, 11, 6, 7, -1},
    {7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1},
    {7, 11, 6, -1},
    {7, 6, 11, -1},
    {3, 0, 8, 11, 7, 6, -1},
    {0, 1, 9, 11, 7, 6, -1},
    {8, 1, 9, 8, 3, 1, 11, 7, 6, -1},
    {10, 1, 2, 6, 11, 7, -1},
    {1, 2, 10, 3, 0, 8, 6, 11, 7, -1},
    {2, 9, 0, 2, 10, 9, 6, 11, 7, -1},
    {6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1},
    {7, 2, 3, 6, 2, 7, -1},
    {7, 0, 8, 7, 6, 0, 6, 2, 0, -1},
    {2, 7, 6, 2, 3, 7, 0, 1, 9, -1},
    {1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1},
    {10, 7, 6, 10, 1, 7, 1, 3, 7, -1},
    {10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1},
    {0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1},
    {7, 6, 10, 7, 10, 8, 8, 10, 9, -1},
    {6, 8, 4, 11, 8, 6, -1},
    {3, 6, 11, 3, 0, 6, 0, 4, 6, -1},
    {8, 6, 11, 8, 4, 6, 9, 0, 1, -1},
    {9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1},
    {6, 8, 4, 6, 11, 8, 2, 10, 1, -1},
    {1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1},
    {4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1},
    {10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1},
    {8, 2, 3, 8, 4, 2, 4, 6, 2, -1},
    {0, 4, 2, 4, 6, 2, -1},
    {1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1},
    {1, 9, 4, 1, 4, 2, 2, 4, 6, -1},
    {8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1},
    {10, 1, 0, 10, 0, 6, 6, 0, 4, -1},
    {4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1},
    {10, 9, 4, 6, 10, 4, -1},
    {4, 9, 5, 7, 6, 11, -1},
    {0, 8, 3, 4, 9, 5, 11, 7, 6, -1},
    {5, 0, 1, 5, 4, 0, 7, 6, 11, -1},
    {11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1},
    {9, 5, 4, 10, 1, 2, 7, 6, 11, -1},
    {6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1},
    {7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1},
    {3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1},
    {7, 2, 3, 7, 6, 2, 5, 4, 9, -1},
    {9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1},
    {3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1},
    {6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1},
    {9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1},
    {1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1},
    {4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1},
    {7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1},
    {6, 9, 5, 6, 11, 9, 11, 8, 9, -1},
    {3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1},
    {0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1},
    {6, 11, 3, 6, 3, 5, 5, 3, 1, -1},
    {1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1},
    {0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1},
    {11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1},
    {6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1},
    {5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1},
    {9, 5, 6, 9, 6, 0, 0, 6, 2, -1},
    {1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1},
    {1, 5, 6, 2, 1, 6, -1},
    {1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1},
    {10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1},
    {0, 3, 8, 5, 6, 10, -1},
    {10, 5, 6, -1},
    {11, 5, 10, 7, 5, 11, -1},
    {11, 5, 10, 11, 7, 5, 8, 3, 0, -1},
    {5, 11, 7, 5, 10, 11, 1, 9, 0, -1},
    {10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1},
    {11, 1, 2, 11, 7, 1, 7, 5, 1, -1},
    {0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1},
    {9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1},
    {7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1},
    {2, 5, 10, 2, 3, 5, 3, 7, 5, -1},
    {8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1},
    {9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1},
    {9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1},
    {1, 3, 5, 3, 7, 5, -1},
    {0, 8, 7, 0, 7, 1, 1, 7, 5, -1},
    {9, 0, 3, 9, 3, 5, 5, 3, 7, -1},
    {9, 8, 7, 5, 9, 7, -1},
    {5, 8, 4, 5, 10, 8, 10, 11, 8, -1},
    {5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1},
    {0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1},
    {10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1},
    {2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1},
    {0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1},
    {0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1},
    {9, 4, 5, 2, 11, 3, -1},
    {2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1},
    {5, 10, 2, 5, 2, 4, 4, 2, 0, -1},
    {3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1},
    {5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1},
    {8, 4, 5, 8, 5, 3, 3, 5, 1, -1},
    {0, 4, 5, 1, 0, 5, -1},
    {8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1},
    {9, 4, 5, -1},
    {4, 11, 7, 4, 9, 11, 9, 10, 11, -1},
    {0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1},
    {1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1},
    {3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1},
    {4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1},
    {9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1},
    {11, 7, 4, 11, 4, 2, 2, 4, 0, -1},
    {11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1},
    {2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1},
    {9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1},
    {3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1},
    {1, 10, 2, 8, 7, 4, -1},
    {4, 9, 1, 4, 1, 7, 7, 1, 3, -1},
    {4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1},
    {4, 0, 3, 7, 4, 3, -1},
    {4, 8, 7, -1},
    {9, 10, 8, 10, 11, 8, -1},
    {3, 0, 9, 3, 9, 11, 11, 9, 10, -1},
    {0, 1, 10, 0, 10, 8, 8, 10, 11, -1},
    {3, 1, 10, 11, 3, 10, -1},
    {1, 2, 11, 1, 11, 9, 9, 11, 8, -1},
    {3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1},
    {0, 2, 11, 8, 0, 11, -1},
    {3, 2, 11, -1},
    {2, 3, 8, 2, 8, 10, 10, 8, 9, -1},
    {9, 10, 2, 0, 9, 2, -1},
    {2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1},
    {1, 10, 2, -1},
    {1, 3, 8, 9, 1, 8, -1},
    {0, 9, 1, -1},
    {0, 3, 8, -1},
    {-1}
};

inline float3 vertexInterp(float iso, float3 p1, float3 p2, float v1, float v2) {
    float denom = (v2 - v1);
    float t = 0.5;
    if (abs(denom) > 0.00001f) {
        t = (iso - v1) / denom;
    }
    return p1 + t * (p2 - p1);
}

inline float3 normalInterp(float iso, float3 n1, float3 n2, float v1, float v2) {
    float denom = (v2 - v1);
    float t = 0.5;
    if (abs(denom) > 0.00001f) {
        t = (iso - v1) / denom;
    }
    return normalize(n1 + t * (n2 - n1));
}

float3 getGradient(device const float *densities, constant VoxelParams &params, uint3 coord) {
    uint size = params.size;
    uint x = coord.x;
    uint y = coord.y;
    uint z = coord.z;
    
    uint x0 = (x > 0) ? x - 1 : 0;
    uint x1 = (x < size - 1) ? x + 1 : size - 1;
    uint y0 = (y > 0) ? y - 1 : 0;
    uint y1 = (y < size - 1) ? y + 1 : size - 1;
    uint z0 = (z > 0) ? z - 1 : 0;
    uint z1 = (z < size - 1) ? z + 1 : size - 1;
    
    float dx = densities[voxelIndex(x1, y, z, size)] - densities[voxelIndex(x0, y, z, size)];
    float dy = densities[voxelIndex(x, y1, z, size)] - densities[voxelIndex(x, y0, z, size)];
    float dz = densities[voxelIndex(x, y, z1, size)] - densities[voxelIndex(x, y, z0, size)];
    
    return float3(dx, dy, dz);
}

constant ushort2 dualContourEdgeCorners[12] = {
    ushort2(0, 1), ushort2(1, 2), ushort2(2, 3), ushort2(3, 0),
    ushort2(4, 5), ushort2(5, 6), ushort2(6, 7), ushort2(7, 4),
    ushort2(0, 4), ushort2(1, 5), ushort2(2, 6), ushort2(3, 7)
};

inline bool hasSignChange(float a, float b, float isoLevel) {
    return (a < isoLevel) != (b < isoLevel);
}

inline bool solveSymmetric3x3(float a00,
                              float a01,
                              float a02,
                              float a11,
                              float a12,
                              float a22,
                              float3 b,
                              thread float3 &solution) {
    float c00 = a11 * a22 - a12 * a12;
    float c01 = a02 * a12 - a01 * a22;
    float c02 = a01 * a12 - a02 * a11;
    float c11 = a00 * a22 - a02 * a02;
    float c12 = a01 * a02 - a00 * a12;
    float c22 = a00 * a11 - a01 * a01;

    float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (fabs(det) <= 1e-6f) {
        return false;
    }

    float invDet = 1.0f / det;
    solution = float3((c00 * b.x + c01 * b.y + c02 * b.z) * invDet,
                      (c01 * b.x + c11 * b.y + c12 * b.z) * invDet,
                      (c02 * b.x + c12 * b.y + c22 * b.z) * invDet);
    return all(isfinite(solution));
}

inline bool computeDualContourVertex(device const float *densities,
                                     constant VoxelParams &params,
                                     uint3 cell,
                                     thread float3 &outPosition,
                                     thread float3 &outNormal) {
    uint size = params.size;
    if (cell.x >= size - 1 || cell.y >= size - 1 || cell.z >= size - 1) {
        return false;
    }

    float3 cornerPos[8];
    float cornerVal[8];
    float3 cornerGrad[8];

    cornerPos[0] = gridPosition(cell.x, cell.y, cell.z, params);
    cornerPos[1] = gridPosition(cell.x + 1, cell.y, cell.z, params);
    cornerPos[2] = gridPosition(cell.x + 1, cell.y + 1, cell.z, params);
    cornerPos[3] = gridPosition(cell.x, cell.y + 1, cell.z, params);
    cornerPos[4] = gridPosition(cell.x, cell.y, cell.z + 1, params);
    cornerPos[5] = gridPosition(cell.x + 1, cell.y, cell.z + 1, params);
    cornerPos[6] = gridPosition(cell.x + 1, cell.y + 1, cell.z + 1, params);
    cornerPos[7] = gridPosition(cell.x, cell.y + 1, cell.z + 1, params);

    uint base = voxelIndex(cell.x, cell.y, cell.z, size);
    uint row = size;
    uint slice = size * size;
    cornerVal[0] = densities[base];
    cornerVal[1] = densities[base + 1];
    cornerVal[2] = densities[base + 1 + row];
    cornerVal[3] = densities[base + row];
    cornerVal[4] = densities[base + slice];
    cornerVal[5] = densities[base + slice + 1];
    cornerVal[6] = densities[base + slice + 1 + row];
    cornerVal[7] = densities[base + slice + row];

    uint cubeIndex = 0;
    if (cornerVal[0] < params.isoLevel) cubeIndex |= 1;
    if (cornerVal[1] < params.isoLevel) cubeIndex |= 2;
    if (cornerVal[2] < params.isoLevel) cubeIndex |= 4;
    if (cornerVal[3] < params.isoLevel) cubeIndex |= 8;
    if (cornerVal[4] < params.isoLevel) cubeIndex |= 16;
    if (cornerVal[5] < params.isoLevel) cubeIndex |= 32;
    if (cornerVal[6] < params.isoLevel) cubeIndex |= 64;
    if (cornerVal[7] < params.isoLevel) cubeIndex |= 128;

    if (cubeIndex == 0 || cubeIndex == 255) {
        return false;
    }

    cornerGrad[0] = getGradient(densities, params, uint3(cell.x, cell.y, cell.z));
    cornerGrad[1] = getGradient(densities, params, uint3(cell.x + 1, cell.y, cell.z));
    cornerGrad[2] = getGradient(densities, params, uint3(cell.x + 1, cell.y + 1, cell.z));
    cornerGrad[3] = getGradient(densities, params, uint3(cell.x, cell.y + 1, cell.z));
    cornerGrad[4] = getGradient(densities, params, uint3(cell.x, cell.y, cell.z + 1));
    cornerGrad[5] = getGradient(densities, params, uint3(cell.x + 1, cell.y, cell.z + 1));
    cornerGrad[6] = getGradient(densities, params, uint3(cell.x + 1, cell.y + 1, cell.z + 1));
    cornerGrad[7] = getGradient(densities, params, uint3(cell.x, cell.y + 1, cell.z + 1));

    float3 massPoint = float3(0.0);
    float3 normalSum = float3(0.0);
    float3 atb = float3(0.0);
    float a00 = 0.0;
    float a01 = 0.0;
    float a02 = 0.0;
    float a11 = 0.0;
    float a12 = 0.0;
    float a22 = 0.0;
    uint intersectionCount = 0;

    for (uint edge = 0; edge < 12; ++edge) {
        ushort2 corners = dualContourEdgeCorners[edge];
        float v0 = cornerVal[corners.x];
        float v1 = cornerVal[corners.y];
        if (!hasSignChange(v0, v1, params.isoLevel)) {
            continue;
        }

        float denom = v1 - v0;
        float t = 0.5f;
        if (fabs(denom) > 0.00001f) {
            t = (params.isoLevel - v0) / denom;
        }

        float3 p = cornerPos[corners.x] + t * (cornerPos[corners.y] - cornerPos[corners.x]);
        float3 grad = cornerGrad[corners.x] + t * (cornerGrad[corners.y] - cornerGrad[corners.x]);
        float gradLengthSq = dot(grad, grad);
        if (gradLengthSq <= 1e-10f) {
            continue;
        }

        float3 planeNormal = grad * rsqrt(gradLengthSq);
        float planeDistance = dot(planeNormal, p);

        massPoint += p;
        normalSum += -planeNormal;
        atb += planeNormal * planeDistance;
        a00 += planeNormal.x * planeNormal.x;
        a01 += planeNormal.x * planeNormal.y;
        a02 += planeNormal.x * planeNormal.z;
        a11 += planeNormal.y * planeNormal.y;
        a12 += planeNormal.y * planeNormal.z;
        a22 += planeNormal.z * planeNormal.z;
        intersectionCount += 1;
    }

    if (intersectionCount == 0) {
        return false;
    }

    massPoint /= float(intersectionCount);
    float regularization = 0.01f * float(intersectionCount);
    a00 += regularization;
    a11 += regularization;
    a22 += regularization;
    atb += massPoint * regularization;

    float3 solution = massPoint;
    if (!solveSymmetric3x3(a00, a01, a02, a11, a12, a22, atb, solution)) {
        solution = massPoint;
    }

    float3 cellMin = gridPosition(cell.x, cell.y, cell.z, params);
    float3 cellMax = cellMin + float3(params.voxelSize);
    outPosition = clamp(solution, cellMin, cellMax);

    float normalLengthSq = dot(normalSum, normalSum);
    if (normalLengthSq <= 1e-10f) {
        outNormal = float3(0.0, 1.0, 0.0);
    } else {
        outNormal = normalize(normalSum);
    }
    return true;
}

inline void writeDualContourQuad(device VoxelVertex *outVertices,
                                 device atomic_uint *counter,
                                 constant VoxelParams &params,
                                 float3 p0,
                                 float3 p1,
                                 float3 p2,
                                 float3 p3,
                                 float3 n0,
                                 float3 n1,
                                 float3 n2,
                                 float3 n3) {
    float3 triNormalA = cross(p1 - p0, p2 - p0);
    float3 triNormalB = cross(p2 - p0, p3 - p0);
    float areaSq = dot(triNormalA, triNormalA) + dot(triNormalB, triNormalB);
    if (areaSq <= 1e-12f) {
        return;
    }

    float3 avgNormal = n0 + n1 + n2 + n3;
    if (dot(avgNormal, avgNormal) <= 1e-10f) {
        avgNormal = triNormalA + triNormalB;
    }
    bool flip = dot(triNormalA + triNormalB, avgNormal) < 0.0f;

    uint writeIndex = atomic_fetch_add_explicit(counter, 6u, memory_order_relaxed);
    if (writeIndex + 5u >= params.maxVertexCount) {
        return;
    }

    if (!flip) {
        outVertices[writeIndex + 0] = { p0, n0 };
        outVertices[writeIndex + 1] = { p1, n1 };
        outVertices[writeIndex + 2] = { p2, n2 };
        outVertices[writeIndex + 3] = { p0, n0 };
        outVertices[writeIndex + 4] = { p2, n2 };
        outVertices[writeIndex + 5] = { p3, n3 };
    } else {
        outVertices[writeIndex + 0] = { p0, n0 };
        outVertices[writeIndex + 1] = { p2, n2 };
        outVertices[writeIndex + 2] = { p1, n1 };
        outVertices[writeIndex + 3] = { p0, n0 };
        outVertices[writeIndex + 4] = { p3, n3 };
        outVertices[writeIndex + 5] = { p2, n2 };
    }
}

kernel void marchingCubes(device const float *densities [[buffer(BufferIndexVoxelDensities)]],
                          constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                          device VoxelVertex *outVertices [[buffer(BufferIndexVoxelVertices)]],
                          device atomic_uint *counter [[buffer(BufferIndexVertexCounter)]],
                          uint3 gid [[thread_position_in_grid]]) {
    uint size = params.size;
    uint chunkLimit = params.chunkSize > 0 ? params.chunkSize - 1 : size - 1;
    if (gid.x >= chunkLimit || gid.y >= chunkLimit || gid.z >= chunkLimit) {
        return;
    }

    uint3 v = params.chunkOrigin + gid;
    if (v.x >= size - 1 || v.y >= size - 1 || v.z >= size - 1) {
        return;
    }

    float3 cornerPos[8];
    float cornerVal[8];
    float3 cornerGrad[8];

    cornerPos[0] = gridPosition(v.x, v.y, v.z, params);
    cornerPos[1] = gridPosition(v.x + 1, v.y, v.z, params);
    cornerPos[2] = gridPosition(v.x + 1, v.y + 1, v.z, params);
    cornerPos[3] = gridPosition(v.x, v.y + 1, v.z, params);
    cornerPos[4] = gridPosition(v.x, v.y, v.z + 1, params);
    cornerPos[5] = gridPosition(v.x + 1, v.y, v.z + 1, params);
    cornerPos[6] = gridPosition(v.x + 1, v.y + 1, v.z + 1, params);
    cornerPos[7] = gridPosition(v.x, v.y + 1, v.z + 1, params);

    uint base = voxelIndex(v.x, v.y, v.z, size);
    uint row = size;
    uint slice = size * size;
    cornerVal[0] = densities[base];
    cornerVal[1] = densities[base + 1];
    cornerVal[2] = densities[base + 1 + row];
    cornerVal[3] = densities[base + row];
    cornerVal[4] = densities[base + slice];
    cornerVal[5] = densities[base + slice + 1];
    cornerVal[6] = densities[base + slice + 1 + row];
    cornerVal[7] = densities[base + slice + row];

    uint cubeIndex = 0;
    if (cornerVal[0] < params.isoLevel) cubeIndex |= 1;
    if (cornerVal[1] < params.isoLevel) cubeIndex |= 2;
    if (cornerVal[2] < params.isoLevel) cubeIndex |= 4;
    if (cornerVal[3] < params.isoLevel) cubeIndex |= 8;
    if (cornerVal[4] < params.isoLevel) cubeIndex |= 16;
    if (cornerVal[5] < params.isoLevel) cubeIndex |= 32;
    if (cornerVal[6] < params.isoLevel) cubeIndex |= 64;
    if (cornerVal[7] < params.isoLevel) cubeIndex |= 128;

    ushort edges = edgeTable[cubeIndex];
    if (edges == 0) {
        return;
    }
    
    // Compute gradients only if cell is active (optimization)
    cornerGrad[0] = getGradient(densities, params, uint3(v.x, v.y, v.z));
    cornerGrad[1] = getGradient(densities, params, uint3(v.x + 1, v.y, v.z));
    cornerGrad[2] = getGradient(densities, params, uint3(v.x + 1, v.y + 1, v.z));
    cornerGrad[3] = getGradient(densities, params, uint3(v.x, v.y + 1, v.z));
    cornerGrad[4] = getGradient(densities, params, uint3(v.x, v.y, v.z + 1));
    cornerGrad[5] = getGradient(densities, params, uint3(v.x + 1, v.y, v.z + 1));
    cornerGrad[6] = getGradient(densities, params, uint3(v.x + 1, v.y + 1, v.z + 1));
    cornerGrad[7] = getGradient(densities, params, uint3(v.x, v.y + 1, v.z + 1));

    float3 vertList[12];
    float3 normList[12];

    if (edges & 1)   { vertList[0]  = vertexInterp(params.isoLevel, cornerPos[0], cornerPos[1], cornerVal[0], cornerVal[1]); normList[0] = normalInterp(params.isoLevel, cornerGrad[0], cornerGrad[1], cornerVal[0], cornerVal[1]); }
    if (edges & 2)   { vertList[1]  = vertexInterp(params.isoLevel, cornerPos[1], cornerPos[2], cornerVal[1], cornerVal[2]); normList[1] = normalInterp(params.isoLevel, cornerGrad[1], cornerGrad[2], cornerVal[1], cornerVal[2]); }
    if (edges & 4)   { vertList[2]  = vertexInterp(params.isoLevel, cornerPos[2], cornerPos[3], cornerVal[2], cornerVal[3]); normList[2] = normalInterp(params.isoLevel, cornerGrad[2], cornerGrad[3], cornerVal[2], cornerVal[3]); }
    if (edges & 8)   { vertList[3]  = vertexInterp(params.isoLevel, cornerPos[3], cornerPos[0], cornerVal[3], cornerVal[0]); normList[3] = normalInterp(params.isoLevel, cornerGrad[3], cornerGrad[0], cornerVal[3], cornerVal[0]); }
    if (edges & 16)  { vertList[4]  = vertexInterp(params.isoLevel, cornerPos[4], cornerPos[5], cornerVal[4], cornerVal[5]); normList[4] = normalInterp(params.isoLevel, cornerGrad[4], cornerGrad[5], cornerVal[4], cornerVal[5]); }
    if (edges & 32)  { vertList[5]  = vertexInterp(params.isoLevel, cornerPos[5], cornerPos[6], cornerVal[5], cornerVal[6]); normList[5] = normalInterp(params.isoLevel, cornerGrad[5], cornerGrad[6], cornerVal[5], cornerVal[6]); }
    if (edges & 64)  { vertList[6]  = vertexInterp(params.isoLevel, cornerPos[6], cornerPos[7], cornerVal[6], cornerVal[7]); normList[6] = normalInterp(params.isoLevel, cornerGrad[6], cornerGrad[7], cornerVal[6], cornerVal[7]); }
    if (edges & 128) { vertList[7]  = vertexInterp(params.isoLevel, cornerPos[7], cornerPos[4], cornerVal[7], cornerVal[4]); normList[7] = normalInterp(params.isoLevel, cornerGrad[7], cornerGrad[4], cornerVal[7], cornerVal[4]); }
    if (edges & 256) { vertList[8]  = vertexInterp(params.isoLevel, cornerPos[0], cornerPos[4], cornerVal[0], cornerVal[4]); normList[8] = normalInterp(params.isoLevel, cornerGrad[0], cornerGrad[4], cornerVal[0], cornerVal[4]); }
    if (edges & 512) { vertList[9]  = vertexInterp(params.isoLevel, cornerPos[1], cornerPos[5], cornerVal[1], cornerVal[5]); normList[9] = normalInterp(params.isoLevel, cornerGrad[1], cornerGrad[5], cornerVal[1], cornerVal[5]); }
    if (edges & 1024){ vertList[10] = vertexInterp(params.isoLevel, cornerPos[2], cornerPos[6], cornerVal[2], cornerVal[6]); normList[10] = normalInterp(params.isoLevel, cornerGrad[2], cornerGrad[6], cornerVal[2], cornerVal[6]); }
    if (edges & 2048){ vertList[11] = vertexInterp(params.isoLevel, cornerPos[3], cornerPos[7], cornerVal[3], cornerVal[7]); normList[11] = normalInterp(params.isoLevel, cornerGrad[3], cornerGrad[7], cornerVal[3], cornerVal[7]); }

    for (uint i = 0; i < 16; i += 3) {
        short e0 = triTable[cubeIndex][i];
        if (e0 == -1) {
            break;
        }
        short e1 = triTable[cubeIndex][i + 1];
        short e2 = triTable[cubeIndex][i + 2];
        float3 a = vertList[(int)e0];
        float3 b = vertList[(int)e1];
        float3 c = vertList[(int)e2];
        
        // Use smooth normals directly from field
        // We invert the gradient because gradient points to higher density (inside)
        // Normal should point outside.
        float3 na = -normalize(normList[(int)e0]);
        float3 nb = -normalize(normList[(int)e1]);
        float3 nc = -normalize(normList[(int)e2]);

        uint writeIndex = atomic_fetch_add_explicit(counter, 3u, memory_order_relaxed);
        if (writeIndex + 2u >= params.maxVertexCount) {
            return;
        }

        outVertices[writeIndex + 0] = { a, na };
        outVertices[writeIndex + 1] = { b, nb };
        outVertices[writeIndex + 2] = { c, nc };
    }
}

kernel void dualContour(device const float *densities [[buffer(BufferIndexVoxelDensities)]],
                        constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                        device VoxelVertex *outVertices [[buffer(BufferIndexVoxelVertices)]],
                        device atomic_uint *counter [[buffer(BufferIndexVertexCounter)]],
                        uint3 gid [[thread_position_in_grid]]) {
    uint size = params.size;
    uint chunkLimit = params.chunkSize > 0 ? params.chunkSize - 1 : size - 1;
    if (gid.x >= chunkLimit || gid.y >= chunkLimit || gid.z >= chunkLimit) {
        return;
    }

    uint3 v = params.chunkOrigin + gid;
    if (v.x >= size - 1 || v.y >= size - 1 || v.z >= size - 1) {
        return;
    }

    uint base = voxelIndex(v.x, v.y, v.z, size);
    uint row = size;
    uint slice = size * size;
    float d000 = densities[base];
    float d100 = densities[base + 1];
    float d010 = densities[base + row];
    float d001 = densities[base + slice];

    if (v.y > 0 && v.z > 0 && hasSignChange(d000, d100, params.isoLevel)) {
        float3 p0, p1, p2, p3;
        float3 n0, n1, n2, n3;
        bool valid =
            computeDualContourVertex(densities, params, uint3(v.x, v.y - 1, v.z - 1), p0, n0) &&
            computeDualContourVertex(densities, params, uint3(v.x, v.y, v.z - 1), p1, n1) &&
            computeDualContourVertex(densities, params, uint3(v.x, v.y, v.z), p2, n2) &&
            computeDualContourVertex(densities, params, uint3(v.x, v.y - 1, v.z), p3, n3);
        if (valid) {
            writeDualContourQuad(outVertices, counter, params, p0, p1, p2, p3, n0, n1, n2, n3);
        }
    }

    if (v.x > 0 && v.z > 0 && hasSignChange(d000, d010, params.isoLevel)) {
        float3 p0, p1, p2, p3;
        float3 n0, n1, n2, n3;
        bool valid =
            computeDualContourVertex(densities, params, uint3(v.x - 1, v.y, v.z - 1), p0, n0) &&
            computeDualContourVertex(densities, params, uint3(v.x, v.y, v.z - 1), p1, n1) &&
            computeDualContourVertex(densities, params, uint3(v.x, v.y, v.z), p2, n2) &&
            computeDualContourVertex(densities, params, uint3(v.x - 1, v.y, v.z), p3, n3);
        if (valid) {
            writeDualContourQuad(outVertices, counter, params, p0, p1, p2, p3, n0, n1, n2, n3);
        }
    }

    if (v.x > 0 && v.y > 0 && hasSignChange(d000, d001, params.isoLevel)) {
        float3 p0, p1, p2, p3;
        float3 n0, n1, n2, n3;
        bool valid =
            computeDualContourVertex(densities, params, uint3(v.x - 1, v.y - 1, v.z), p0, n0) &&
            computeDualContourVertex(densities, params, uint3(v.x, v.y - 1, v.z), p1, n1) &&
            computeDualContourVertex(densities, params, uint3(v.x, v.y, v.z), p2, n2) &&
            computeDualContourVertex(densities, params, uint3(v.x - 1, v.y, v.z), p3, n3);
        if (valid) {
            writeDualContourQuad(outVertices, counter, params, p0, p1, p2, p3, n0, n1, n2, n3);
        }
    }
}

kernel void buildIndirectArgs(device atomic_uint *counter [[buffer(BufferIndexVertexCounter)]],
                              constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                              device MTLDrawPrimitivesIndirectArguments *args [[buffer(BufferIndexIndirectArgs)]],
                              uint3 gid [[thread_position_in_grid]]) {
    if (gid.x == 0 && gid.y == 0 && gid.z == 0) {
        uint count = atomic_load_explicit(counter, memory_order_relaxed);
        if (count > params.maxVertexCount) {
            count = params.maxVertexCount;
        }
        args->vertexCount = count;
        args->instanceCount = 1;
        args->vertexStart = 0;
        args->baseInstance = 0;
    }
}

struct ProjectileVertex {
    packed_float3 position;
    packed_float3 normal;
};

vertex VSOut projectileVertexShader(device const ProjectileVertex *vertices [[buffer(BufferIndexVoxelVertices)]],
                                    constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]],
                                    device const matrix_float4x4 *instances [[buffer(BufferIndexProjectileInstances)]],
                                    uint vid [[vertex_id]],
                                    uint instanceId [[instance_id]]) {
    VSOut out;
    float4 pos = float4(float3(vertices[vid].position), 1.0);
    matrix_float4x4 modelMatrix = instances[instanceId];
    matrix_float4x4 modelView = uniforms.viewMatrix * modelMatrix;
    float4 viewPos = modelView * pos;
    out.position = uniforms.projectionMatrix * viewPos;

    float3 normalObj = float3(vertices[vid].normal);
    float3 normalModel = (modelMatrix * float4(normalObj, 0.0)).xyz;
    float3 normalView = (modelView * float4(normalObj, 0.0)).xyz;

    out.normalModel = normalize(normalModel);
    out.normalView = normalize(normalView);
    out.viewPos = viewPos.xyz;
    out.modelPos = float3(vertices[vid].position);
    return out;
}

fragment float4 projectileFragmentShader(VSOut in [[stage_in]],
                                         constant Uniforms &uniforms [[buffer(BufferIndexUniforms)]],
                                         texture2d<float> rockColorTex [[texture(TextureIndexRockColor)]],
                                         sampler colorSampler [[sampler(0)]]) {
    float3 normalModel = normalize(in.normalModel);
    float triplanarScale = uniforms.materialParams.z * 2.0;
    float3 p = in.modelPos * triplanarScale;
    float3 absN = abs(normalModel);
    float3 weights = pow(absN, 4.0);
    weights /= (weights.x + weights.y + weights.z + 1e-5);

    float2 uvX = p.zy;
    float2 uvY = p.xz;
    float2 uvZ = p.xy;
    float3 rockColorX = rockColorTex.sample(colorSampler, uvX).rgb;
    float3 rockColorY = rockColorTex.sample(colorSampler, uvY).rgb;
    float3 rockColorZ = rockColorTex.sample(colorSampler, uvZ).rgb;
    float3 rockColor = rockColorX * weights.x + rockColorY * weights.y + rockColorZ * weights.z;

    float3 L = normalize(float3(0.4, 0.8, 0.6));
    float3 N = normalize(in.normalView);
    float d = max(dot(N, L), 0.2);
    return float4(rockColor * d, 1.0);
}

// ========== Connected Component Analysis ==========

// Initialize labels: solid voxels get their linear index, empty voxels get UINT_MAX
kernel void ccInitLabels(device const float *densities [[buffer(BufferIndexVoxelDensities)]],
                         device uint *labels [[buffer(BufferIndexCCLabels)]],
                         constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                         uint3 gid [[thread_position_in_grid]]) {
    uint size = params.size;
    if (gid.x >= size || gid.y >= size || gid.z >= size) return;
    
    uint idx = voxelIndex(gid.x, gid.y, gid.z, size);
    float density = densities[idx];
    
    // Solid if density >= isoLevel (inside the surface)
    if (density >= params.isoLevel) {
        labels[idx] = idx;  // Each solid voxel starts with its own label
    } else {
        labels[idx] = 0xFFFFFFFF;  // Empty voxel marker
    }
}

// Copy labels from src to dst
kernel void ccCopyLabels(device const uint *src [[buffer(BufferIndexCCLabels)]],
                         device uint *dst [[buffer(BufferIndexCCLabelsPrev)]],
                         constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                         uint3 gid [[thread_position_in_grid]]) {
    uint size = params.size;
    if (gid.x >= size || gid.y >= size || gid.z >= size) return;
    uint idx = voxelIndex(gid.x, gid.y, gid.z, size);
    dst[idx] = src[idx];
}

// Label propagation: each solid voxel adopts the minimum label of its 6-neighbors
kernel void ccPropagateLabels(device uint *labels [[buffer(BufferIndexCCLabels)]],
                              device const uint *prevLabels [[buffer(BufferIndexCCLabelsPrev)]],
                              device atomic_uint *changed [[buffer(BufferIndexCCChanged)]],
                              constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                              uint3 gid [[thread_position_in_grid]]) {
    uint size = params.size;
    if (gid.x >= size || gid.y >= size || gid.z >= size) return;
    
    uint idx = voxelIndex(gid.x, gid.y, gid.z, size);
    uint myLabel = prevLabels[idx];
    
    // Skip empty voxels
    if (myLabel == 0xFFFFFFFF) return;
    
    uint minLabel = myLabel;
    
    // Check 6-connected neighbors
    if (gid.x > 0) {
        uint nLabel = prevLabels[voxelIndex(gid.x - 1, gid.y, gid.z, size)];
        if (nLabel != 0xFFFFFFFF) minLabel = min(minLabel, nLabel);
    }
    if (gid.x < size - 1) {
        uint nLabel = prevLabels[voxelIndex(gid.x + 1, gid.y, gid.z, size)];
        if (nLabel != 0xFFFFFFFF) minLabel = min(minLabel, nLabel);
    }
    if (gid.y > 0) {
        uint nLabel = prevLabels[voxelIndex(gid.x, gid.y - 1, gid.z, size)];
        if (nLabel != 0xFFFFFFFF) minLabel = min(minLabel, nLabel);
    }
    if (gid.y < size - 1) {
        uint nLabel = prevLabels[voxelIndex(gid.x, gid.y + 1, gid.z, size)];
        if (nLabel != 0xFFFFFFFF) minLabel = min(minLabel, nLabel);
    }
    if (gid.z > 0) {
        uint nLabel = prevLabels[voxelIndex(gid.x, gid.y, gid.z - 1, size)];
        if (nLabel != 0xFFFFFFFF) minLabel = min(minLabel, nLabel);
    }
    if (gid.z < size - 1) {
        uint nLabel = prevLabels[voxelIndex(gid.x, gid.y, gid.z + 1, size)];
        if (nLabel != 0xFFFFFFFF) minLabel = min(minLabel, nLabel);
    }
    
    labels[idx] = minLabel;
    
    if (minLabel != myLabel) {
        atomic_fetch_add_explicit(changed, 1, memory_order_relaxed);
    }
}

// Clear the changed counter
kernel void ccClearChanged(device atomic_uint *changed [[buffer(BufferIndexCCChanged)]],
                           uint3 gid [[thread_position_in_grid]]) {
    if (gid.x == 0 && gid.y == 0 && gid.z == 0) {
        atomic_store_explicit(changed, 0, memory_order_relaxed);
    }
}

// Structure to hold component info (stored in CCResult buffer)
// CCResult layout: [numComponents, label0, count0, label1, count1, ...]
// We'll use a fixed max of 1024 unique components

// Count voxels per label using atomics
// CCCounts buffer: array of atomic counts indexed by label % MAX_COMPONENTS
// Since labels can be any index, we use label compression via atomic min

kernel void ccCountPerLabel(device const uint *labels [[buffer(BufferIndexCCLabels)]],
                            device atomic_uint *counts [[buffer(BufferIndexCCCounts)]],
                            constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                            uint3 gid [[thread_position_in_grid]]) {
    uint size = params.size;
    if (gid.x >= size || gid.y >= size || gid.z >= size) return;
    
    uint idx = voxelIndex(gid.x, gid.y, gid.z, size);
    uint label = labels[idx];
    
    if (label != 0xFFFFFFFF) {
        // Use label as index directly (labels are voxel indices, so bounded by voxelCount)
        atomic_fetch_add_explicit(&counts[label], 1, memory_order_relaxed);
    }
}

// Clear counts buffer
kernel void ccClearCounts(device atomic_uint *counts [[buffer(BufferIndexCCCounts)]],
                          constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                          uint gid [[thread_position_in_grid]]) {
    uint voxelCount = params.size * params.size * params.size;
    if (gid < voxelCount) {
        atomic_store_explicit(&counts[gid], 0, memory_order_relaxed);
    }
}

// Find smallest components (up to 16) and store result
// CCResult layout:
// [label0, count0, label1, count1, ..., label15, count15, numFound, totalComponents]
kernel void ccFindSmallest(device const uint *labels [[buffer(BufferIndexCCLabels)]],
                           device const uint *counts [[buffer(BufferIndexCCCounts)]],
                           device uint *result [[buffer(BufferIndexCCResult)]],
                           constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                           uint gid [[thread_position_in_grid]]) {
    // This kernel runs with a single thread
    if (gid != 0) return;
    
    uint size = params.size;
    uint voxelCount = size * size * size;
    
    // Track up to CC_MAX_REMOVAL_COUNT smallest components
    uint candidateLabels[CC_MAX_REMOVAL_COUNT];
    uint candidateCounts[CC_MAX_REMOVAL_COUNT];
    
    for (int i = 0; i < CC_MAX_REMOVAL_COUNT; i++) {
        candidateLabels[i] = 0xFFFFFFFF;
        candidateCounts[i] = 0xFFFFFFFF;
    }
    
    uint numComponents = 0;
    uint largestLabel = 0xFFFFFFFF;
    uint largestCount = 0;
    
    // First pass: find the largest component (to exclude it)
    for (uint i = 0; i < voxelCount; i++) {
        uint count = counts[i];
        if (count > 0) {
            numComponents++;
            if (count > largestCount) {
                largestCount = count;
                largestLabel = i;
            }
        }
    }
    
    // Second pass: find smallest components (excluding largest and those exceeding volume threshold)
    for (uint i = 0; i < voxelCount; i++) {
        uint count = counts[i];
        
        // Skip if:
        // 1. Count is 0 (not a root label)
        // 2. It is the largest component (main world)
        // 3. It is too big to be considered debris (preserve floating islands)
        if (count > 0 && i != largestLabel && count <= params.maxVolumeToRemove) {
            
            // Insert into sorted list (ascending count)
            if (count < candidateCounts[CC_MAX_REMOVAL_COUNT - 1]) {
                // Find position
                int insertPos = -1;
                for (int k = 0; k < CC_MAX_REMOVAL_COUNT; k++) {
                    if (count < candidateCounts[k]) {
                        insertPos = k;
                        break;
                    }
                }
                
                if (insertPos != -1) {
                    // Shift elements
                    for (int k = CC_MAX_REMOVAL_COUNT - 1; k > insertPos; k--) {
                        candidateLabels[k] = candidateLabels[k - 1];
                        candidateCounts[k] = candidateCounts[k - 1];
                    }
                    candidateLabels[insertPos] = i;
                    candidateCounts[insertPos] = count;
                }
            }
        }
    }
    
    // Count valid candidates
    uint numFound = 0;
    for (int i = 0; i < CC_MAX_REMOVAL_COUNT; i++) {
        if (candidateLabels[i] != 0xFFFFFFFF) {
            numFound++;
        }
    }
    
    // Swap the biggest of the smalls (candidateLabels[numFound-1]) 
    // to the first position (candidateLabels[0]) to make it the "Hero".
    if (numFound > 1) {
        uint tempLabel = candidateLabels[0];
        uint tempCount = candidateCounts[0];
        
        candidateLabels[0] = candidateLabels[numFound - 1];
        candidateCounts[0] = candidateCounts[numFound - 1];
        
        candidateLabels[numFound - 1] = tempLabel;
        candidateCounts[numFound - 1] = tempCount;
    }
    
    // Write results
    for (int i = 0; i < CC_MAX_REMOVAL_COUNT; i++) {
        if (i < numFound) {
            result[i * 2] = candidateLabels[i];
            result[i * 2 + 1] = candidateCounts[i];
        } else {
            result[i * 2] = 0xFFFFFFFF;
            result[i * 2 + 1] = 0;
        }
    }
    
    result[CC_MAX_REMOVAL_COUNT * 2] = numFound;
    result[CC_MAX_REMOVAL_COUNT * 2 + 1] = numComponents;
}

// Remove voxels belonging to the smallest components
kernel void ccRemoveComponent(device float *densities [[buffer(BufferIndexVoxelDensities)]],
                              device const uint *labels [[buffer(BufferIndexCCLabels)]],
                              device const uint *result [[buffer(BufferIndexCCResult)]],
                              constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                              uint3 gid [[thread_position_in_grid]]) {
    uint size = params.size;
    if (gid.x >= size || gid.y >= size || gid.z >= size) return;
    
    uint numFound = result[CC_MAX_REMOVAL_COUNT * 2];
    if (numFound == 0) return;
    
    uint idx = voxelIndex(gid.x, gid.y, gid.z, size);
    uint label = labels[idx];
    
    // Check if label matches any of the targets
    bool shouldRemove = false;
    for (uint i = 0; i < numFound; i++) {
        if (label == result[i * 2]) {
            shouldRemove = true;
            break;
        }
    }
    
    if (shouldRemove) {
        // Set density to negative (outside surface) to remove this voxel
        densities[idx] = -1.0;
    }
}

// ========== Floating Fragment Extraction ==========

// Extract component to a separate density buffer (downsampled)
// FragmentParams layout: [targetLabel, srcSize, dstSize, downsampleFactor, minX, minY, minZ, maxX, maxY, maxZ, centerX, centerY, centerZ]
kernel void ccExtractComponent(device const float *srcDensities [[buffer(BufferIndexVoxelDensities)]],
                               device const uint *labels [[buffer(BufferIndexCCLabels)]],
                               device float *dstDensities [[buffer(BufferIndexFragmentDensities)]],
                               device const uint *result [[buffer(BufferIndexCCResult)]],
                               constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                               constant uint *fragmentParams [[buffer(BufferIndexFragmentParams)]],
                               uint3 gid [[thread_position_in_grid]]) {
    uint srcSize = params.size;
    uint dstSize = fragmentParams[0];  // destination grid size (downsampled)
    uint downsample = fragmentParams[1];  // downsample factor
    
    if (gid.x >= dstSize || gid.y >= dstSize || gid.z >= dstSize) return;
    
    uint targetLabel = result[0];
    if (targetLabel == 0xFFFFFFFF) {
        // No extraction needed, set empty
        uint dstIdx = gid.x + gid.y * dstSize + gid.z * dstSize * dstSize;
        dstDensities[dstIdx] = -1.0;
        return;
    }
    
    // Map destination coord to source coord (center of downsample region)
    uint srcX = gid.x * downsample + downsample / 2;
    uint srcY = gid.y * downsample + downsample / 2;
    uint srcZ = gid.z * downsample + downsample / 2;
    
    if (srcX >= srcSize || srcY >= srcSize || srcZ >= srcSize) {
        uint dstIdx = gid.x + gid.y * dstSize + gid.z * dstSize * dstSize;
        dstDensities[dstIdx] = -1.0;
        return;
    }
    
    uint srcIdx = voxelIndex(srcX, srcY, srcZ, srcSize);
    uint label = labels[srcIdx];
    float density = srcDensities[srcIdx];
    
    uint dstIdx = gid.x + gid.y * dstSize + gid.z * dstSize * dstSize;
    
    if (label == targetLabel && density >= params.isoLevel) {
        // Copy density, scaled for the new voxel size
        dstDensities[dstIdx] = density;
    } else {
        dstDensities[dstIdx] = -1.0;
    }
}

// Compute bounding box of the target component (single-threaded)
// Result stored in fragmentParams: [dstSize, downsample, minX, minY, minZ, maxX, maxY, maxZ, centerX, centerY, centerZ]
kernel void ccComputeBounds(device const uint *labels [[buffer(BufferIndexCCLabels)]],
                            device const float *densities [[buffer(BufferIndexVoxelDensities)]],
                            device const uint *result [[buffer(BufferIndexCCResult)]],
                            device uint *fragmentParams [[buffer(BufferIndexFragmentParams)]],
                            constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    
    uint targetLabel = result[0];
    if (targetLabel == 0xFFFFFFFF) {
        fragmentParams[0] = 0;  // No extraction
        return;
    }
    
    uint size = params.size;
    uint minX = size, minY = size, minZ = size;
    uint maxX = 0, maxY = 0, maxZ = 0;
    float sumX = 0, sumY = 0, sumZ = 0;
    uint count = 0;
    
    for (uint z = 0; z < size; z++) {
        for (uint y = 0; y < size; y++) {
            for (uint x = 0; x < size; x++) {
                uint idx = voxelIndex(x, y, z, size);
                if (labels[idx] == targetLabel && densities[idx] >= params.isoLevel) {
                    minX = min(minX, x);
                    minY = min(minY, y);
                    minZ = min(minZ, z);
                    maxX = max(maxX, x);
                    maxY = max(maxY, y);
                    maxZ = max(maxZ, z);
                    sumX += float(x);
                    sumY += float(y);
                    sumZ += float(z);
                    count++;
                }
            }
        }
    }
    
    if (count == 0) {
        fragmentParams[0] = 0;
        return;
    }
    
    // Add padding
    uint padding = 2;
    minX = (minX > padding) ? minX - padding : 0;
    minY = (minY > padding) ? minY - padding : 0;
    minZ = (minZ > padding) ? minZ - padding : 0;
    maxX = min(maxX + padding, size - 1);
    maxY = min(maxY + padding, size - 1);
    maxZ = min(maxZ + padding, size - 1);
    
    uint extentX = maxX - minX + 1;
    uint extentY = maxY - minY + 1;
    uint extentZ = maxZ - minZ + 1;
    uint maxExtent = max(max(extentX, extentY), extentZ);
    
    // Target a small grid size for the fragment (max 16x16x16)
    uint targetSize = 16;
    uint downsample = max(1u, (maxExtent + targetSize - 1) / targetSize);
    uint dstSize = (maxExtent + downsample - 1) / downsample;
    dstSize = min(dstSize, targetSize);
    
    // Center of mass in grid coords
    float centerX = sumX / float(count);
    float centerY = sumY / float(count);
    float centerZ = sumZ / float(count);
    
    fragmentParams[0] = dstSize;
    fragmentParams[1] = downsample;
    fragmentParams[2] = minX;
    fragmentParams[3] = minY;
    fragmentParams[4] = minZ;
    fragmentParams[5] = maxX;
    fragmentParams[6] = maxY;
    fragmentParams[7] = maxZ;
    // Store center as float bits
    fragmentParams[8] = as_type<uint>(centerX);
    fragmentParams[9] = as_type<uint>(centerY);
    fragmentParams[10] = as_type<uint>(centerZ);
}

// Extract with bounding box offset (more accurate extraction)
kernel void ccExtractWithBounds(device const float *srcDensities [[buffer(BufferIndexVoxelDensities)]],
                                device const uint *labels [[buffer(BufferIndexCCLabels)]],
                                device float *dstDensities [[buffer(BufferIndexFragmentDensities)]],
                                device const uint *result [[buffer(BufferIndexCCResult)]],
                                constant VoxelParams &params [[buffer(BufferIndexVoxelParams)]],
                                device const uint *fragmentParams [[buffer(BufferIndexFragmentParams)]],
                                uint3 gid [[thread_position_in_grid]]) {
    uint dstSize = fragmentParams[0];
    uint downsample = fragmentParams[1];
    uint minX = fragmentParams[2];
    uint minY = fragmentParams[3];
    uint minZ = fragmentParams[4];
    
    if (dstSize == 0 || gid.x >= dstSize || gid.y >= dstSize || gid.z >= dstSize) {
        if (gid.x < 16 && gid.y < 16 && gid.z < 16) {
            uint dstIdx = gid.x + gid.y * 16 + gid.z * 16 * 16;
            dstDensities[dstIdx] = -1.0;
        }
        return;
    }
    
    uint targetLabel = result[0];
    uint srcSize = params.size;
    
    // Map destination coord to source coord
    uint srcX = minX + gid.x * downsample;
    uint srcY = minY + gid.y * downsample;
    uint srcZ = minZ + gid.z * downsample;
    
    uint dstIdx = gid.x + gid.y * dstSize + gid.z * dstSize * dstSize;
    
    if (srcX >= srcSize || srcY >= srcSize || srcZ >= srcSize) {
        dstDensities[dstIdx] = -1.0;
        return;
    }
    
    // Sample the region and take max density of matching labels
    float maxDensity = -1.0;
    for (uint dz = 0; dz < downsample && srcZ + dz < srcSize; dz++) {
        for (uint dy = 0; dy < downsample && srcY + dy < srcSize; dy++) {
            for (uint dx = 0; dx < downsample && srcX + dx < srcSize; dx++) {
                uint idx = voxelIndex(srcX + dx, srcY + dy, srcZ + dz, srcSize);
                if (labels[idx] == targetLabel) {
                    maxDensity = max(maxDensity, srcDensities[idx]);
                }
            }
        }
    }
    
    dstDensities[dstIdx] = maxDensity;
}
