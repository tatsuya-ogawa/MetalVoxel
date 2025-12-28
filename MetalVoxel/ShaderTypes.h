//
//  ShaderTypes.h
//  MetalVoxel
//
//  Created by Tatsuya Ogawa on 2025/12/25.
//

//
//  Header containing types and enum constants shared between Metal shaders and Swift/ObjC source
//
#ifndef ShaderTypes_h
#define ShaderTypes_h

#ifdef __METAL_VERSION__
#define NS_ENUM(_type, _name) enum _name : _type _name; enum _name : _type
typedef metal::int32_t EnumBackingType;
#else
#import <Foundation/Foundation.h>
typedef NSInteger EnumBackingType;
#endif

#include <simd/simd.h>

enum {
    CC_MAX_REMOVAL_COUNT = 16
};

typedef NS_ENUM(EnumBackingType, BufferIndex)
{
    BufferIndexVoxelVertices = 0,
    BufferIndexUniforms      = 1,
    BufferIndexVoxelParams   = 2,
    BufferIndexVoxelEdit     = 3,
    BufferIndexVoxelDensities = 4,
    BufferIndexVertexCounter = 5,
    BufferIndexIndirectArgs  = 6,
    BufferIndexCCLabels      = 7,
    BufferIndexCCLabelsPrev  = 8,
    BufferIndexCCChanged     = 9,
    BufferIndexCCCounts      = 10,
    BufferIndexCCResult      = 11,
    // Fragment buffers reuse slots 5,6 (VertexCounter/IndirectArgs not needed during CC)
    BufferIndexFragmentDensities = 5,
    BufferIndexFragmentParams = 6,
    BufferIndexProjectileInstances = 20
};

typedef NS_ENUM(EnumBackingType, VertexAttribute)
{
    VertexAttributePosition  = 0,
    VertexAttributeNormal    = 1,
};

typedef NS_ENUM(EnumBackingType, TextureIndex)
{
    TextureIndexColor    = 0,
    TextureIndexNormal   = 1,
    TextureIndexSpecular = 2,
    TextureIndexLavaColor = 3,
    TextureIndexLavaNormal = 4,
    TextureIndexLavaEmission = 5,
    TextureIndexRockColor = 6,
    TextureIndexRockNormal = 7,
    TextureIndexRockRoughness = 8,
    TextureIndexCloud = 9,
};

typedef struct
{
    matrix_float4x4 projectionMatrix;
    matrix_float4x4 modelViewMatrix;
    matrix_float4x4 viewMatrix;
    vector_float4 materialParams; // x: baseRadius, y: carveBlend, z: triplanarScale
    vector_float4 renderFlags;    // x: cloudsEnabled
} Uniforms;

typedef struct
{
    vector_float3 position;
    vector_float3 normal;
} VoxelVertex;

typedef struct
{
    uint32_t size;
    uint32_t maxVertexCount;
    uint32_t chunkSize;
    uint32_t chunkStride;
    vector_uint3 chunkOrigin;
    uint32_t maxVolumeToRemove;
    float voxelSize;
    float isoLevel;
    vector_float3 origin;
    float padding;
} VoxelParams;

typedef struct
{
    int32_t type; // 0 = sphere, 1 = box
    int32_t active;
    float radius;
    float padding0;
    vector_float3 center;
    float padding1;
    vector_float3 halfSize;
    float padding2;
    vector_float3 rayOrigin;
    float padding3;
    vector_float3 rayDirection;
    int32_t useRaycast;
    int32_t performCarve;
} VoxelEdit;

#endif /* ShaderTypes_h */
