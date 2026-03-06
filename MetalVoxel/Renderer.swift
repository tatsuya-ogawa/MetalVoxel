//
//  Renderer.swift
//  MetalVoxel
//
//  Created by Tatsuya Ogawa on 2025/12/25.
//

// Our platform independent renderer class

@preconcurrency import Metal
import MetalKit
import UIKit
import simd

struct VoxelVertex {
    var position: SIMD3<Float>
    var normal: SIMD3<Float>
}

struct VoxelParams {
    var size: UInt32
    var maxVertexCount: UInt32
    var chunkSize: UInt32
    var chunkStride: UInt32
    var chunkOrigin: SIMD3<UInt32>
    var maxVolumeToRemove: UInt32
    var voxelSize: Float
    var isoLevel: Float
    var origin: SIMD3<Float>
    var padding: Float = 0
}
enum GeometryTyoe: UInt32 {
    case sphere
    case cube
}
struct VoxelEdit {
    var type: GeometryTyoe
    var active: Int32
    var radius: Float
    var padding0: Float
    var center: SIMD3<Float>
    var padding1: Float
    var halfSize: SIMD3<Float>
    var padding2: Float
    var rayOrigin: SIMD3<Float>
    var padding3: Float
    var rayDirection: SIMD3<Float>
    var useRaycast: Int32
    var performCarve: Int32
}

enum InteractionType {
    case direct
    case projectile
}

enum MeshExtractionMode: Int {
    case marchingCubes
    case dualContour
}

struct Projectile {
    var position: SIMD3<Float> // Current World Position
    var targetModel: SIMD3<Float> // Target in Model Space
    var start: SIMD3<Float> // Start in World Space
    var progress: Float
    var active: Bool
}

// Floating fragment - a piece of voxel mesh flying off screen
struct FloatingFragment {
    var position: SIMD3<Float>      // Center position in world space
    var velocity: SIMD3<Float>      // Velocity
    var rotation: SIMD3<Float>      // Current rotation angles
    var angularVelocity: SIMD3<Float> // Rotation speed
    var scale: Float                // Scale factor
    var lifetime: Float             // Remaining time
    var maxLifetime: Float          // Total lifetime
    var vertexBuffer: MTLBuffer
    var counterBuffer: MTLBuffer
    var indirectArgsBuffer: MTLBuffer
    var vertexCount: UInt32
    var gridSize: UInt32            // Fragment grid size (e.g., 16)
    var voxelSize: Float            // Voxel size for this fragment
}

// The 256 byte aligned size of our uniform structure
let alignedUniformsSize = (MemoryLayout<Uniforms>.size + 0xFF) & -0x100

let maxBuffersInFlight = 3

class Renderer: NSObject, MTKViewDelegate {
    
    public let device: MTLDevice
    
    var interactionType: InteractionType = .direct
    var projectiles: [Projectile] = []
    var projectileMesh: MTKMesh?
    var projectilePipeline: MTLRenderPipelineState?
    let startTime = CFAbsoluteTimeGetCurrent()
    var cloudsEnabled = false
    var meshExtractionMode: MeshExtractionMode = .marchingCubes
    
    // Floating fragments
    var floatingFragments: [FloatingFragment] = []
    var fragmentDensitiesBuffer: MTLBuffer?
    var fragmentParamsBuffer: MTLBuffer?
    var fragmentVertexBuffer: MTLBuffer?
    var fragmentCounterBuffer: MTLBuffer?
    var fragmentIndirectArgsBuffer: MTLBuffer?
    var fragmentVoxelParamsBuffer: MTLBuffer?
    let fragmentGridSize: UInt32 = 16  // Max 16x16x16 for fragments
    
    var projectileInstancesBuffer: MTLBuffer!
    
#if !targetEnvironment(simulator)
    var projectileTable: MTL4ArgumentTable!
    var probeTable: MTL4ArgumentTable!
    var fragmentTable: MTL4ArgumentTable!
    let commandQueue: MTL4CommandQueue
    let legacyCommandQueue: MTLCommandQueue  // For probeRaycast
    let commandBuffer: MTL4CommandBuffer
    let commandAllocators: [MTL4CommandAllocator]
    var commandQueueResidencySet: MTLResidencySet
    let computeGlobalTable: MTL4ArgumentTable
    let computeToRenderFence: MTLFence
#endif
    
    let endFrameEvent: MTLSharedEvent
    var frameIndex = 0
    
    var dynamicUniformBuffer: MTLBuffer
    var pipelineState: MTLRenderPipelineState
    var depthState: MTLDepthStencilState

    var earthTexture: MTLTexture?
    var earthNormalTexture: MTLTexture?
    var earthSpecularTexture: MTLTexture?
    var lavaColorTexture: MTLTexture?
    var lavaNormalTexture: MTLTexture?
    var lavaEmissionTexture: MTLTexture?
    var rockColorTexture: MTLTexture?
    var rockNormalTexture: MTLTexture?
    var rockRoughnessTexture: MTLTexture?
    var cloudTexture: MTLTexture?
    var earthSampler: MTLSamplerState?

    var voxelParamsBuffer: MTLBuffer
    var voxelDensitiesBuffer: MTLBuffer
    var editBuffer: MTLBuffer

    struct Chunk {
        var coord: SIMD3<UInt32>
        var origin: SIMD3<UInt32>
        var center: SIMD3<Float>
        var slotIndex: Int?
        var dirty: Bool
        var lastUsedFrame: Int
    }

#if !targetEnvironment(simulator)
    struct MeshSlot {
        var vertexBuffer: MTLBuffer
        var counterBuffer: MTLBuffer
        var indirectArgsBuffer: MTLBuffer
        var paramsBuffer: MTLBuffer
        var computeTable: MTL4ArgumentTable
        var renderTable: MTL4ArgumentTable
        var chunkIndex: Int?
        var lastUsedFrame: Int
    }
#endif

    var chunks: [Chunk] = []
#if !targetEnvironment(simulator)
    var meshSlots: [MeshSlot] = []
#endif

    var initVoxelsPipeline: MTLComputePipelineState
    var applyEditPipeline: MTLComputePipelineState
    var raycastPipeline: MTLComputePipelineState
    var clearCounterPipeline: MTLComputePipelineState
    var marchingCubesPipeline: MTLComputePipelineState
    var dualContourPipeline: MTLComputePipelineState
    var buildIndirectArgsPipeline: MTLComputePipelineState
    
    // Connected Component Analysis pipelines
    var ccInitLabelsPipeline: MTLComputePipelineState
    var ccCopyLabelsPipeline: MTLComputePipelineState
    var ccPropagateLabelsPipeline: MTLComputePipelineState
    var ccClearChangedPipeline: MTLComputePipelineState
    var ccCountPerLabelPipeline: MTLComputePipelineState
    var ccClearCountsPipeline: MTLComputePipelineState
    var ccFindSmallestPipeline: MTLComputePipelineState
    var ccRemoveComponentPipeline: MTLComputePipelineState
    var ccComputeBoundsPipeline: MTLComputePipelineState
    var ccExtractWithBoundsPipeline: MTLComputePipelineState
    
    // Connected Component buffers
    var ccLabelsBuffer: MTLBuffer?
    var ccLabelsPrevBuffer: MTLBuffer?
    var ccChangedBuffer: MTLBuffer?
    var ccCountsBuffer: MTLBuffer?
    var ccResultBuffer: MTLBuffer?
#if !targetEnvironment(simulator)
    var ccTable: MTL4ArgumentTable?
    var fragmentComputeTable: MTL4ArgumentTable?
    var fragmentRenderTable: MTL4ArgumentTable?
#endif
    var pendingRemoveSmallComponent = false
    var shouldGenerateFragmentMesh = false
    var pendingFragmentExtraction = false  // Fragment extracted, wait for next frame to generate mesh
    var pendingFragmentVertexCountRead = false
    
    // Auto CC Mode
    var isAutoCCEnabled = false

    var uniformBufferOffset = 0
    
    var uniformBufferIndex = 0
    
    var uniforms: UnsafeMutablePointer<Uniforms>
    
    var projectionMatrix: matrix_float4x4 = matrix_float4x4()
    var viewMatrix: matrix_float4x4 = matrix_float4x4()
    var inverseViewProjection: matrix_float4x4 = matrix_float4x4()
    var modelMatrix: matrix_float4x4 = matrix_float4x4()
    var inverseModelMatrix: matrix_float4x4 = matrix_float4x4()
    
    // Orbit Control Properties
    var cameraAzimuth: Float = 0.0
    var cameraElevation: Float = 0.0
    var cameraDistance: Float = 8.0
    var cameraTarget: SIMD3<Float> = SIMD3<Float>(0, 0, 0)
    var modelAutoRotate = true
    var modelRotation: Float = 0.0
    
    var needsVoxelInit = true
    var pendingEdit: VoxelEdit?
    var lastEditCenter: SIMD3<Float>?

    let chunkSize: UInt32 = 64
    let meshBudgetBytes: UInt64 = 512 * 1024 * 1024
    let meshSlotCount: Int = 64

    var voxelsPerAxis: UInt32 = 32
    var voxelSize: Float = 0.15
    var volumeExtent: Float = 0
    var volumeOrigin: SIMD3<Float> = SIMD3<Float>(0, 0, 0)
    var pendingVoxelResolution: UInt32?
    var meshSlotVertexCapacity: UInt32 = 0
    var chunkCounts: SIMD3<UInt32> = SIMD3<UInt32>(0, 0, 0)
    var cameraPosition = SIMD3<Float>(0, 0, 8)
    
    @MainActor
    init?(metalKitView: MTKView) {
#if targetEnvironment(simulator)
        return nil
#else
        let device = metalKitView.device!
        self.device = device
        
        self.commandQueue = device.makeMTL4CommandQueue()!
        self.legacyCommandQueue = device.makeCommandQueue()!
        self.commandBuffer = device.makeCommandBuffer()!
        self.commandAllocators = (0...maxBuffersInFlight).map { _ in device.makeCommandAllocator()! }
        self.computeToRenderFence = device.makeFence()!

        let computeArgTableDesc = MTL4ArgumentTableDescriptor()
        computeArgTableDesc.maxBufferBindCount = 7
        self.computeGlobalTable = try! device.makeArgumentTable(descriptor: computeArgTableDesc)
        self.probeTable = try! device.makeArgumentTable(descriptor: computeArgTableDesc)

        let renderArgTableDesc = MTL4ArgumentTableDescriptor()
        renderArgTableDesc.maxBufferBindCount = 21 // Enough for BufferIndexProjectileInstances (20)
        renderArgTableDesc.maxTextureBindCount = 10
        renderArgTableDesc.maxSamplerStateBindCount = 1
        self.projectileTable = try! device.makeArgumentTable(descriptor: renderArgTableDesc)
        self.fragmentTable = try! device.makeArgumentTable(descriptor: renderArgTableDesc)
        
        self.projectileInstancesBuffer = device.makeBuffer(length: MemoryLayout<matrix_float4x4>.stride * 100, options: .storageModeShared)

        self.endFrameEvent = device.makeSharedEvent()!
        frameIndex = maxBuffersInFlight
        self.endFrameEvent.signaledValue = UInt64(frameIndex - 1)
        
        let uniformBufferSize = alignedUniformsSize * maxBuffersInFlight
        
        guard let buffer = self.device.makeBuffer(length:uniformBufferSize, options:[MTLResourceOptions.storageModeShared]) else { return nil }
        dynamicUniformBuffer = buffer
        
        self.dynamicUniformBuffer.label = "UniformBuffer"
        
        uniforms = UnsafeMutableRawPointer(dynamicUniformBuffer.contents()).bindMemory(to:Uniforms.self, capacity:1)
        
        metalKitView.depthStencilPixelFormat = MTLPixelFormat.depth32Float_stencil8
        metalKitView.colorPixelFormat = MTLPixelFormat.bgra8Unorm_srgb
        metalKitView.sampleCount = 1
        
        
        let mtlVertexDescriptor = Renderer.buildMetalVertexDescriptor()
        
        let mdlMesh = MDLMesh(sphereWithExtent: SIMD3<Float>(0.2, 0.2, 0.2),
                              segments: SIMD2<UInt32>(16, 16),
                              inwardNormals: false,
                              geometryType: .triangles,
                              allocator: MTKMeshBufferAllocator(device: device))
        let mdlVertexDescriptor = MTKModelIOVertexDescriptorFromMetal(Renderer.buildProjectileVertexDescriptor())
        mdlVertexDescriptor.attributes[0] = MDLVertexAttribute(name: MDLVertexAttributePosition, format: .float3, offset: 0, bufferIndex: 0)
        mdlVertexDescriptor.attributes[1] = MDLVertexAttribute(name: MDLVertexAttributeNormal, format: .float3, offset: 12, bufferIndex: 0)
        mdlMesh.vertexDescriptor = mdlVertexDescriptor
        projectileMesh = try? MTKMesh(mesh: mdlMesh, device: device)
        
        do {
            pipelineState = try Renderer.buildRenderPipelineWithDevice(device: device,
                                                                       metalKitView: metalKitView,
                                                                       mtlVertexDescriptor: mtlVertexDescriptor)
            projectilePipeline = try Renderer.buildProjectilePipeline(device: device, metalKitView: metalKitView)
        } catch {
            print("Unable to compile render pipeline state.  Error info: \(error)")
            return nil
        }
        
        let depthStateDescriptor = MTLDepthStencilDescriptor()
        depthStateDescriptor.depthCompareFunction = MTLCompareFunction.less
        depthStateDescriptor.isDepthWriteEnabled = true
        guard let state = device.makeDepthStencilState(descriptor:depthStateDescriptor) else { return nil }
        depthState = state
        
        let textureLoader = MTKTextureLoader(device: device)
        let colorOptions: [MTKTextureLoader.Option: Any] = [
            .SRGB: true,
            .generateMipmaps: true
        ]
        let linearOptions: [MTKTextureLoader.Option: Any] = [
            .SRGB: false,
            .generateMipmaps: true
        ]
        if let texture = try? textureLoader.newTexture(name: "EarthEquirect",
                                                       scaleFactor: 1.0,
                                                       bundle: .main,
                                                       options: colorOptions) {
            earthTexture = texture
        } else if let url = Bundle.main.url(forResource: "2k_earth_daymap", withExtension: "jpg"),
                  let texture = try? textureLoader.newTexture(URL: url, options: colorOptions) {
            earthTexture = texture
        } else {
            earthTexture = Renderer.makeSolidColorTexture(device: device,
                                                          color: SIMD4<UInt8>(217, 204, 178, 255),
                                                          pixelFormat: .rgba8Unorm_srgb)
        }
        if let texture = try? textureLoader.newTexture(name: "EarthNormal",
                                                       scaleFactor: 1.0,
                                                       bundle: .main,
                                                       options: linearOptions) {
            earthNormalTexture = texture
        } else if let url = Bundle.main.url(forResource: "2k_earth_normal_map", withExtension: "tif"),
                  let texture = try? textureLoader.newTexture(URL: url, options: linearOptions) {
            earthNormalTexture = texture
        } else {
            earthNormalTexture = Renderer.makeSolidColorTexture(device: device,
                                                                color: SIMD4<UInt8>(128, 128, 255, 255),
                                                                pixelFormat: .rgba8Unorm)
        }
        if let texture = try? textureLoader.newTexture(name: "EarthSpecular",
                                                       scaleFactor: 1.0,
                                                       bundle: .main,
                                                       options: linearOptions) {
            earthSpecularTexture = texture
        } else if let url = Bundle.main.url(forResource: "2k_earth_specular_map", withExtension: "tif"),
                  let texture = try? textureLoader.newTexture(URL: url, options: linearOptions) {
            earthSpecularTexture = texture
        } else {
            earthSpecularTexture = Renderer.makeSolidColorTexture(device: device,
                                                                  color: SIMD4<UInt8>(0, 0, 0, 255),
                                                                  pixelFormat: .rgba8Unorm)
        }
        if let texture = try? textureLoader.newTexture(name: "LavaColor",
                                                       scaleFactor: 1.0,
                                                       bundle: .main,
                                                       options: colorOptions) {
            lavaColorTexture = texture
        } else if let url = Bundle.main.url(forResource: "Lava004_1K-PNG_Color", withExtension: "png"),
                  let texture = try? textureLoader.newTexture(URL: url, options: colorOptions) {
            lavaColorTexture = texture
        } else {
            lavaColorTexture = Renderer.makeSolidColorTexture(device: device,
                                                              color: SIMD4<UInt8>(40, 10, 5, 255),
                                                              pixelFormat: .rgba8Unorm_srgb)
        }
        if let texture = try? textureLoader.newTexture(name: "LavaNormal",
                                                       scaleFactor: 1.0,
                                                       bundle: .main,
                                                       options: linearOptions) {
            lavaNormalTexture = texture
        } else if let url = Bundle.main.url(forResource: "Lava004_1K-PNG_NormalDX", withExtension: "png"),
                  let texture = try? textureLoader.newTexture(URL: url, options: linearOptions) {
            lavaNormalTexture = texture
        } else {
            lavaNormalTexture = Renderer.makeSolidColorTexture(device: device,
                                                               color: SIMD4<UInt8>(128, 128, 255, 255),
                                                               pixelFormat: .rgba8Unorm)
        }
        if let texture = try? textureLoader.newTexture(name: "LavaEmission",
                                                       scaleFactor: 1.0,
                                                       bundle: .main,
                                                       options: colorOptions) {
            lavaEmissionTexture = texture
        } else if let url = Bundle.main.url(forResource: "Lava004_1K-PNG_Emission", withExtension: "png"),
                  let texture = try? textureLoader.newTexture(URL: url, options: colorOptions) {
            lavaEmissionTexture = texture
        } else {
            lavaEmissionTexture = Renderer.makeSolidColorTexture(device: device,
                                                                 color: SIMD4<UInt8>(0, 0, 0, 255),
                                                                 pixelFormat: .rgba8Unorm_srgb)
        }
        if let texture = try? textureLoader.newTexture(name: "RockColor",
                                                       scaleFactor: 1.0,
                                                       bundle: .main,
                                                       options: colorOptions) {
            rockColorTexture = texture
        } else if let url = Bundle.main.url(forResource: "Rock035_1K-JPG_Color", withExtension: "jpg"),
                  let texture = try? textureLoader.newTexture(URL: url, options: colorOptions) {
            rockColorTexture = texture
        } else {
            rockColorTexture = Renderer.makeSolidColorTexture(device: device,
                                                              color: SIMD4<UInt8>(110, 110, 110, 255),
                                                              pixelFormat: .rgba8Unorm_srgb)
        }
        if let texture = try? textureLoader.newTexture(name: "RockNormal",
                                                       scaleFactor: 1.0,
                                                       bundle: .main,
                                                       options: linearOptions) {
            rockNormalTexture = texture
        } else if let url = Bundle.main.url(forResource: "Rock035_1K-JPG_NormalDX", withExtension: "jpg"),
                  let texture = try? textureLoader.newTexture(URL: url, options: linearOptions) {
            rockNormalTexture = texture
        } else {
            rockNormalTexture = Renderer.makeSolidColorTexture(device: device,
                                                               color: SIMD4<UInt8>(128, 128, 255, 255),
                                                               pixelFormat: .rgba8Unorm)
        }
        if let texture = try? textureLoader.newTexture(name: "RockRoughness",
                                                       scaleFactor: 1.0,
                                                       bundle: .main,
                                                       options: linearOptions) {
            rockRoughnessTexture = texture
        } else if let url = Bundle.main.url(forResource: "Rock035_1K-JPG_Roughness", withExtension: "jpg"),
                  let texture = try? textureLoader.newTexture(URL: url, options: linearOptions) {
            rockRoughnessTexture = texture
        } else {
            rockRoughnessTexture = Renderer.makeSolidColorTexture(device: device,
                                                                  color: SIMD4<UInt8>(200, 200, 200, 255),
                                                                  pixelFormat: .rgba8Unorm)
        }
        if let texture = try? textureLoader.newTexture(name: "EarthClouds",
                                                       scaleFactor: 1.0,
                                                       bundle: .main,
                                                       options: colorOptions) {
            cloudTexture = texture
        } else if let url = Bundle.main.url(forResource: "2k_earth_clouds", withExtension: "jpg"),
                  let texture = try? textureLoader.newTexture(URL: url, options: colorOptions) {
            cloudTexture = texture
        } else {
            cloudTexture = Renderer.makeSolidColorTexture(device: device,
                                                          color: SIMD4<UInt8>(0, 0, 0, 255),
                                                          pixelFormat: .rgba8Unorm_srgb)
        }
        
        let samplerDesc = MTLSamplerDescriptor()
        samplerDesc.minFilter = .linear
        samplerDesc.magFilter = .linear
        samplerDesc.mipFilter = .linear
        samplerDesc.sAddressMode = .repeat
        samplerDesc.tAddressMode = .repeat
        earthSampler = device.makeSamplerState(descriptor: samplerDesc)

        volumeExtent = Float(voxelsPerAxis - 1) * voxelSize

        let voxelCount = Int(voxelsPerAxis * voxelsPerAxis * voxelsPerAxis)
        let slotBytes = max(1 * 1024 * 1024, Int(meshBudgetBytes / UInt64(meshSlotCount)))
        meshSlotVertexCapacity = UInt32(slotBytes / MemoryLayout<VoxelVertex>.stride)

        guard let paramsBuffer = device.makeBuffer(length: MemoryLayout<VoxelParams>.stride, options: [.storageModeShared]),
              let densitiesBuffer = device.makeBuffer(length: voxelCount * MemoryLayout<Float>.stride, options: [.storageModePrivate]),
              let editBuffer = device.makeBuffer(length: MemoryLayout<VoxelEdit>.stride, options: [.storageModeShared]) else {
            return nil
        }

        let slotVertexBytes = Int(meshSlotVertexCapacity) * MemoryLayout<VoxelVertex>.stride
        let slotRenderTableDesc = MTL4ArgumentTableDescriptor()
        slotRenderTableDesc.maxBufferBindCount = 2
        let slotComputeTableDesc = MTL4ArgumentTableDescriptor()
        slotComputeTableDesc.maxBufferBindCount = 7
        var slots: [MeshSlot] = []
        slots.reserveCapacity(meshSlotCount)
        for _ in 0..<meshSlotCount {
            guard let vtxBuffer = device.makeBuffer(length: slotVertexBytes, options: [.storageModePrivate]),
                  let counterBuffer = device.makeBuffer(length: MemoryLayout<UInt32>.stride, options: [.storageModePrivate]),
                  let argsBuffer = device.makeBuffer(length: MemoryLayout<MTLDrawPrimitivesIndirectArguments>.stride, options: [.storageModePrivate]),
                  let paramsBuffer = device.makeBuffer(length: MemoryLayout<VoxelParams>.stride, options: [.storageModeShared]) else {
                return nil
            }

            let computeTable = try! device.makeArgumentTable(descriptor: slotComputeTableDesc)
            computeTable.setAddress(densitiesBuffer.gpuAddress, index: BufferIndex.voxelDensities.rawValue)
            computeTable.setAddress(paramsBuffer.gpuAddress, index: BufferIndex.voxelParams.rawValue)
            computeTable.setAddress(vtxBuffer.gpuAddress, index: BufferIndex.voxelVertices.rawValue)
            computeTable.setAddress(counterBuffer.gpuAddress, index: BufferIndex.vertexCounter.rawValue)
            computeTable.setAddress(argsBuffer.gpuAddress, index: BufferIndex.indirectArgs.rawValue)

            let renderTable = try! device.makeArgumentTable(descriptor: slotRenderTableDesc)
            renderTable.setAddress(vtxBuffer.gpuAddress, index: BufferIndex.voxelVertices.rawValue)

            slots.append(MeshSlot(vertexBuffer: vtxBuffer,
                                  counterBuffer: counterBuffer,
                                  indirectArgsBuffer: argsBuffer,
                                  paramsBuffer: paramsBuffer,
                                  computeTable: computeTable,
                                  renderTable: renderTable,
                                  chunkIndex: nil,
                                  lastUsedFrame: -1))
        }

        voxelParamsBuffer = paramsBuffer
        voxelDensitiesBuffer = densitiesBuffer
        meshSlots = slots
        self.editBuffer = editBuffer

        self.computeGlobalTable.setAddress(voxelDensitiesBuffer.gpuAddress, index: BufferIndex.voxelDensities.rawValue)
        self.computeGlobalTable.setAddress(voxelParamsBuffer.gpuAddress, index: BufferIndex.voxelParams.rawValue)
        self.computeGlobalTable.setAddress(self.editBuffer.gpuAddress, index: BufferIndex.voxelEdit.rawValue)

        let extent = Float(voxelsPerAxis - 1) * voxelSize
        let origin = SIMD3<Float>(-extent * 0.5, -extent * 0.5, -extent * 0.5)
        volumeOrigin = origin
        
        // Scale max removal volume by resolution (base 32 -> 1024)
        let scaleFactor = Float(voxelsPerAxis) / 32.0
        let maxVolume = UInt32(1024.0 * scaleFactor * scaleFactor * scaleFactor)
        
        var params = VoxelParams(size: voxelsPerAxis,
                                 maxVertexCount: meshSlotVertexCapacity,
                                 chunkSize: chunkSize,
                                 chunkStride: chunkSize - 1,
                                 chunkOrigin: SIMD3<UInt32>(0, 0, 0),
                                 maxVolumeToRemove: maxVolume,
                                 voxelSize: voxelSize,
                                 isoLevel: 0.0,
                                 origin: origin,
                                 padding: 0)
        memcpy(voxelParamsBuffer.contents(), &params, MemoryLayout<VoxelParams>.stride)

        var edit = VoxelEdit(type: .sphere,
                             active: 0,
                             radius: 0,
                             padding0: 0,
                             center: SIMD3<Float>(0, 0, 0),
                             padding1: 0,
                             halfSize: SIMD3<Float>(0, 0, 0),
                             padding2: 0,
                             rayOrigin: SIMD3<Float>(0, 0, 0),
                             padding3: 0,
                             rayDirection: SIMD3<Float>(0, 0, 0),
                             useRaycast: 0,
                             performCarve: 0)
        memcpy(self.editBuffer.contents(), &edit, MemoryLayout<VoxelEdit>.stride)

        // Removed buildChunks() and markAllChunksDirty() here per instructions

        do {
            let library = device.makeDefaultLibrary()!
            initVoxelsPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "initVoxels")!)
            applyEditPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "applyEdit")!)
            raycastPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "raycastKernel")!)
            clearCounterPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "clearVertexCounter")!)
            marchingCubesPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "marchingCubes")!)
            dualContourPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "dualContour")!)
            buildIndirectArgsPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "buildIndirectArgs")!)
            
            // Connected Component Analysis pipelines
            ccInitLabelsPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "ccInitLabels")!)
            ccCopyLabelsPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "ccCopyLabels")!)
            ccPropagateLabelsPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "ccPropagateLabels")!)
            ccClearChangedPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "ccClearChanged")!)
            ccCountPerLabelPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "ccCountPerLabel")!)
            ccClearCountsPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "ccClearCounts")!)
            ccFindSmallestPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "ccFindSmallest")!)
            ccRemoveComponentPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "ccRemoveComponent")!)
            ccComputeBoundsPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "ccComputeBounds")!)
            ccExtractWithBoundsPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "ccExtractWithBounds")!)
        } catch {
            print("Unable to build compute pipeline. Error info: \(error)")
            return nil
        }
        
        // Create Connected Component buffers
        let ccVoxelCount = Int(voxelsPerAxis * voxelsPerAxis * voxelsPerAxis)
        ccLabelsBuffer = device.makeBuffer(length: ccVoxelCount * MemoryLayout<UInt32>.stride, options: .storageModeShared)
        ccLabelsPrevBuffer = device.makeBuffer(length: ccVoxelCount * MemoryLayout<UInt32>.stride, options: .storageModeShared)
        ccChangedBuffer = device.makeBuffer(length: MemoryLayout<UInt32>.stride, options: .storageModeShared)
        ccCountsBuffer = device.makeBuffer(length: ccVoxelCount * MemoryLayout<UInt32>.stride, options: .storageModeShared)
        let ccResultLength = (Int(CC_MAX_REMOVAL_COUNT) * 2 + 2) * MemoryLayout<UInt32>.stride
        ccResultBuffer = device.makeBuffer(length: ccResultLength, options: .storageModeShared)
        
        // Create fragment extraction buffers
        let fragVoxelCount = Int(fragmentGridSize * fragmentGridSize * fragmentGridSize)
        fragmentDensitiesBuffer = device.makeBuffer(length: fragVoxelCount * MemoryLayout<Float>.stride, options: .storageModeShared)
        fragmentParamsBuffer = device.makeBuffer(length: 16 * MemoryLayout<UInt32>.stride, options: .storageModeShared)
        fragmentVoxelParamsBuffer = device.makeBuffer(length: MemoryLayout<VoxelParams>.stride, options: .storageModeShared)
        // Dual contour can emit up to 3 quads (18 vertices) per active cell.
        let fragMaxVertices = 18 * fragVoxelCount
        fragmentVertexBuffer = device.makeBuffer(length: fragMaxVertices * MemoryLayout<VoxelVertex>.stride, options: .storageModeShared)
        fragmentCounterBuffer = device.makeBuffer(length: MemoryLayout<UInt32>.stride, options: .storageModeShared)
        fragmentIndirectArgsBuffer = device.makeBuffer(length: MemoryLayout<MTLDrawPrimitivesIndirectArguments>.stride, options: .storageModeShared)
        
        // Create CC Argument Table (12 buffer bindings max)
        let ccArgTableDesc = MTL4ArgumentTableDescriptor()
        ccArgTableDesc.maxBufferBindCount = 12
        ccTable = try! device.makeArgumentTable(descriptor: ccArgTableDesc)
        if let ccTable = ccTable {
            ccTable.setAddress(voxelParamsBuffer.gpuAddress, index: BufferIndex.voxelParams.rawValue)
            ccTable.setAddress(voxelDensitiesBuffer.gpuAddress, index: BufferIndex.voxelDensities.rawValue)
            if let labelsBuffer = ccLabelsBuffer {
                ccTable.setAddress(labelsBuffer.gpuAddress, index: BufferIndex.ccLabels.rawValue)
            }
            if let labelsPrevBuffer = ccLabelsPrevBuffer {
                ccTable.setAddress(labelsPrevBuffer.gpuAddress, index: BufferIndex.ccLabelsPrev.rawValue)
            }
            if let changedBuffer = ccChangedBuffer {
                ccTable.setAddress(changedBuffer.gpuAddress, index: BufferIndex.ccChanged.rawValue)
            }
            if let countsBuffer = ccCountsBuffer {
                ccTable.setAddress(countsBuffer.gpuAddress, index: BufferIndex.ccCounts.rawValue)
            }
            if let resultBuffer = ccResultBuffer {
                ccTable.setAddress(resultBuffer.gpuAddress, index: BufferIndex.ccResult.rawValue)
            }
            // Fragment buffers (index 5,6) set dynamically before ccComputeBounds
        }
        
        // Create fragment compute/render tables
        let fragComputeTableDesc = MTL4ArgumentTableDescriptor()
        fragComputeTableDesc.maxBufferBindCount = 7
        fragmentComputeTable = try! device.makeArgumentTable(descriptor: fragComputeTableDesc)
        if let table = fragmentComputeTable,
           let densities = fragmentDensitiesBuffer,
           let params = fragmentVoxelParamsBuffer,
           let vertices = fragmentVertexBuffer,
           let counter = fragmentCounterBuffer,
           let args = fragmentIndirectArgsBuffer {
            table.setAddress(densities.gpuAddress, index: BufferIndex.voxelDensities.rawValue)
            table.setAddress(params.gpuAddress, index: BufferIndex.voxelParams.rawValue)
            table.setAddress(vertices.gpuAddress, index: BufferIndex.voxelVertices.rawValue)
            table.setAddress(counter.gpuAddress, index: BufferIndex.vertexCounter.rawValue)
            table.setAddress(args.gpuAddress, index: BufferIndex.indirectArgs.rawValue)
        }
        
        let fragRenderTableDesc = MTL4ArgumentTableDescriptor()
        fragRenderTableDesc.maxBufferBindCount = 21  // uniforms(1), projectileInstances(20), voxelVertices(0)
        fragmentRenderTable = try! device.makeArgumentTable(descriptor: fragRenderTableDesc)
        if let table = fragmentRenderTable, let vertices = fragmentVertexBuffer {
            table.setAddress(vertices.gpuAddress, index: BufferIndex.voxelVertices.rawValue)
        }

        let residencySetDesc = MTLResidencySetDescriptor()
        residencySetDesc.initialCapacity = 16
        let residencySet = try! self.device.makeResidencySet(descriptor: residencySetDesc)
        var allocations: [any MTLAllocation] = [
            dynamicUniformBuffer,
            voxelParamsBuffer,
            voxelDensitiesBuffer,
            self.editBuffer
        ]
        for slot in meshSlots {
            allocations.append(slot.vertexBuffer)
            allocations.append(slot.counterBuffer)
            allocations.append(slot.indirectArgsBuffer)
            allocations.append(slot.paramsBuffer)
        }
        if let earthTexture {
            allocations.append(earthTexture)
        }
        if let earthNormalTexture {
            allocations.append(earthNormalTexture)
        }
        if let earthSpecularTexture {
            allocations.append(earthSpecularTexture)
        }
        if let lavaColorTexture {
            allocations.append(lavaColorTexture)
        }
        if let lavaNormalTexture {
            allocations.append(lavaNormalTexture)
        }
        if let lavaEmissionTexture {
            allocations.append(lavaEmissionTexture)
        }
        if let rockColorTexture {
            allocations.append(rockColorTexture)
        }
        if let rockNormalTexture {
            allocations.append(rockNormalTexture)
        }
        if let rockRoughnessTexture {
            allocations.append(rockRoughnessTexture)
        }
        if let cloudTexture {
            allocations.append(cloudTexture)
        }
        // Add CC buffers to residency set
        if let ccLabelsBuffer { allocations.append(ccLabelsBuffer) }
        if let ccLabelsPrevBuffer { allocations.append(ccLabelsPrevBuffer) }
        if let ccChangedBuffer { allocations.append(ccChangedBuffer) }
        if let ccCountsBuffer { allocations.append(ccCountsBuffer) }
        if let ccResultBuffer { allocations.append(ccResultBuffer) }
        // Add fragment buffers to residency set
        if let fragmentDensitiesBuffer { allocations.append(fragmentDensitiesBuffer) }
        if let fragmentParamsBuffer { allocations.append(fragmentParamsBuffer) }
        if let fragmentVertexBuffer { allocations.append(fragmentVertexBuffer) }
        if let fragmentCounterBuffer { allocations.append(fragmentCounterBuffer) }
        if let fragmentIndirectArgsBuffer { allocations.append(fragmentIndirectArgsBuffer) }
        if let fragmentVoxelParamsBuffer { allocations.append(fragmentVoxelParamsBuffer) }
        residencySet.addAllocations(allocations)
        residencySet.commit()
        commandQueue.addResidencySet(residencySet)
        commandQueueResidencySet = residencySet
        
        super.init()
        buildChunks()
        markAllChunksDirty()
#endif
    }
    
    class func buildMetalVertexDescriptor() -> MTLVertexDescriptor {
        // Create a Metal vertex descriptor specifying how vertices will by laid out for input into our render
        //   pipeline and how we'll layout our Model IO vertices
        
        let mtlVertexDescriptor = MTLVertexDescriptor()
        
        mtlVertexDescriptor.attributes[VertexAttribute.position.rawValue].format = MTLVertexFormat.float3
        mtlVertexDescriptor.attributes[VertexAttribute.position.rawValue].offset = 0
        mtlVertexDescriptor.attributes[VertexAttribute.position.rawValue].bufferIndex = BufferIndex.voxelVertices.rawValue
        
        mtlVertexDescriptor.attributes[VertexAttribute.normal.rawValue].format = MTLVertexFormat.float3
        mtlVertexDescriptor.attributes[VertexAttribute.normal.rawValue].offset = 16
        mtlVertexDescriptor.attributes[VertexAttribute.normal.rawValue].bufferIndex = BufferIndex.voxelVertices.rawValue
        
        mtlVertexDescriptor.layouts[BufferIndex.voxelVertices.rawValue].stride = MemoryLayout<VoxelVertex>.stride
        mtlVertexDescriptor.layouts[BufferIndex.voxelVertices.rawValue].stepRate = 1
        mtlVertexDescriptor.layouts[BufferIndex.voxelVertices.rawValue].stepFunction = MTLVertexStepFunction.perVertex
        
        return mtlVertexDescriptor
    }
    
    class func buildProjectileVertexDescriptor() -> MTLVertexDescriptor {
        let mtlVertexDescriptor = MTLVertexDescriptor()
        
        // Position
        mtlVertexDescriptor.attributes[0].format = .float3
        mtlVertexDescriptor.attributes[0].offset = 0
        mtlVertexDescriptor.attributes[0].bufferIndex = 0
        
        // Normal
        mtlVertexDescriptor.attributes[1].format = .float3
        mtlVertexDescriptor.attributes[1].offset = 12
        mtlVertexDescriptor.attributes[1].bufferIndex = 0
        
        // Packed layout (12 + 12 = 24 bytes)
        mtlVertexDescriptor.layouts[0].stride = 24
        mtlVertexDescriptor.layouts[0].stepRate = 1
        mtlVertexDescriptor.layouts[0].stepFunction = .perVertex
        
        return mtlVertexDescriptor
    }
    
#if !targetEnvironment(simulator)
    
    @MainActor
    class func buildRenderPipelineWithDevice(device: MTLDevice,
                                             metalKitView: MTKView,
                                             mtlVertexDescriptor: MTLVertexDescriptor) throws -> MTLRenderPipelineState {
        /// Build a render state pipeline object
        
        let library = device.makeDefaultLibrary()
        let compiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
        
        let vertexFunctionDescriptor = MTL4LibraryFunctionDescriptor()
        vertexFunctionDescriptor.library = library
        vertexFunctionDescriptor.name = "voxelVertexShader"
        let fragmentFunctionDescriptor = MTL4LibraryFunctionDescriptor()
        fragmentFunctionDescriptor.library = library
        fragmentFunctionDescriptor.name = "voxelFragmentShader"
        
        let pipelineDescriptor = MTL4RenderPipelineDescriptor()
        pipelineDescriptor.label = "RenderPipeline"
        pipelineDescriptor.rasterSampleCount = metalKitView.sampleCount
        pipelineDescriptor.vertexFunctionDescriptor = vertexFunctionDescriptor
        pipelineDescriptor.fragmentFunctionDescriptor = fragmentFunctionDescriptor
        pipelineDescriptor.vertexDescriptor = mtlVertexDescriptor
        
        pipelineDescriptor.colorAttachments[0].pixelFormat = metalKitView.colorPixelFormat

        return try compiler.makeRenderPipelineState(descriptor: pipelineDescriptor)
    }
    
    @MainActor
    class func buildProjectilePipeline(device: MTLDevice, metalKitView: MTKView) throws -> MTLRenderPipelineState {
        let library = device.makeDefaultLibrary()
        let compiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
        
        let vertexFunctionDescriptor = MTL4LibraryFunctionDescriptor()
        vertexFunctionDescriptor.library = library
        vertexFunctionDescriptor.name = "projectileVertexShader"
        
        let fragmentFunctionDescriptor = MTL4LibraryFunctionDescriptor()
        fragmentFunctionDescriptor.library = library
        fragmentFunctionDescriptor.name = "projectileFragmentShader"
        
        let pipelineDescriptor = MTL4RenderPipelineDescriptor()
        pipelineDescriptor.label = "ProjectilePipeline"
        pipelineDescriptor.rasterSampleCount = metalKitView.sampleCount
        pipelineDescriptor.vertexFunctionDescriptor = vertexFunctionDescriptor
        pipelineDescriptor.fragmentFunctionDescriptor = fragmentFunctionDescriptor
        
        pipelineDescriptor.vertexDescriptor = Renderer.buildProjectileVertexDescriptor()
        pipelineDescriptor.colorAttachments[0].pixelFormat = metalKitView.colorPixelFormat
        
        return try compiler.makeRenderPipelineState(descriptor: pipelineDescriptor)
    }
    
#endif

    private func updateDynamicBufferState() {
        /// Update the state of our uniform buffers before rendering
        
        uniformBufferIndex = (uniformBufferIndex + 1) % maxBuffersInFlight
        
        uniformBufferOffset = alignedUniformsSize * uniformBufferIndex
        
        uniforms = UnsafeMutableRawPointer(dynamicUniformBuffer.contents() + uniformBufferOffset).bindMemory(to:Uniforms.self, capacity:1)
    }

    private static func makeSolidColorTexture(device: MTLDevice,
                                              color: SIMD4<UInt8>,
                                              pixelFormat: MTLPixelFormat) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: pixelFormat,
                                                            width: 1,
                                                            height: 1,
                                                            mipmapped: false)
        guard let texture = device.makeTexture(descriptor: desc) else { return nil }
        var pixel = color
        texture.replace(region: MTLRegionMake2D(0, 0, 1, 1),
                        mipmapLevel: 0,
                        withBytes: &pixel,
                        bytesPerRow: MemoryLayout<SIMD4<UInt8>>.stride)
        return texture
    }
    
    private func updateGameState() {
        /// Update any game state before rendering
        
        uniforms[0].projectionMatrix = projectionMatrix
        
        if modelAutoRotate {
            modelRotation += 0.005
        }
        
        // Model Rotation (Spinning)
        let rotationAxis = SIMD3<Float>(0, 1, 0)
        modelMatrix = matrix4x4_rotation(radians: modelRotation, axis: rotationAxis)
        inverseModelMatrix = simd_inverse(modelMatrix)
        
        // Orbit Camera Calculation
        // Azimuth: Rotation around Y axis
        // Elevation: Rotation up/down
        let y = sin(cameraElevation) * cameraDistance
        let horizontalDistance = cos(cameraElevation) * cameraDistance
        let x = sin(cameraAzimuth) * horizontalDistance
        let z = cos(cameraAzimuth) * horizontalDistance
        
        cameraPosition = cameraTarget + SIMD3<Float>(x, y, z)
        
        viewMatrix = matrix_look_at(eye: cameraPosition, center: cameraTarget, up: SIMD3<Float>(0, 1, 0))
        
        uniforms[0].modelViewMatrix = simd_mul(viewMatrix, modelMatrix)
        uniforms[0].viewMatrix = viewMatrix
        inverseViewProjection = simd_inverse(simd_mul(projectionMatrix, viewMatrix))

        let baseRadius = volumeExtent * 0.45
        let carveBlend = max(voxelSize * 2.0, 0.0001)
        let triplanarScale = 3.0 / max(volumeExtent, 0.001)
        let time = Float(CFAbsoluteTimeGetCurrent() - startTime)
        uniforms[0].materialParams = SIMD4<Float>(baseRadius, carveBlend, triplanarScale, time)
        uniforms[0].renderFlags = SIMD4<Float>(cloudsEnabled ? 1.0 : 0.0, 0, 0, 0)
    }
    
#if !targetEnvironment(simulator)
    private func updateProjectiles() {
        for i in projectiles.indices.reversed() {
            projectiles[i].progress += 0.05 // Speed
            
            // Transform target from Model to World
            let targetModel4 = SIMD4<Float>(projectiles[i].targetModel, 1.0)
            let targetWorld4 = simd_mul(modelMatrix, targetModel4)
            let targetWorld = SIMD3<Float>(targetWorld4.x, targetWorld4.y, targetWorld4.z)
            
            if projectiles[i].progress >= 1.0 {
                // Hit!
                let hitPointModel = projectiles[i].targetModel
                projectiles.remove(at: i)
                
                // Trigger edit
                let radius = voxelSize * 4.0 // Bigger explosion
                let halfSize = SIMD3<Float>(repeating: radius)
                pendingEdit = VoxelEdit(type: .sphere,
                                        active: 1,
                                        radius: radius,
                                        padding0: 0,
                                        center: hitPointModel,
                                        padding1: 0,
                                        halfSize: halfSize,
                                        padding2: 0,
                                        rayOrigin: SIMD3<Float>(0, 0, 0),
                                        padding3: 0,
                                        rayDirection: SIMD3<Float>(0, 0, 0),
                                        useRaycast: 0,
                                        performCarve: 1)
                markDirtyChunks(center: hitPointModel, radius: radius, halfSize: halfSize, type: .sphere)
            } else {
                projectiles[i].position = simd_mix(projectiles[i].start, targetWorld, SIMD3<Float>(repeating: projectiles[i].progress))
            }
        }
        
        // Update floating fragments
        let dt: Float = 1.0 / 60.0
        for i in floatingFragments.indices.reversed() {
            floatingFragments[i].lifetime -= dt
            if floatingFragments[i].lifetime <= 0 {
                floatingFragments.remove(at: i)
                continue
            }
            
            // Physics update
            floatingFragments[i].velocity.y -= 0.5 * dt  // Gravity
            floatingFragments[i].position += floatingFragments[i].velocity * dt
            floatingFragments[i].rotation += floatingFragments[i].angularVelocity * dt
            
            // Fade out scale
            let lifeRatio = floatingFragments[i].lifetime / floatingFragments[i].maxLifetime
            floatingFragments[i].scale = lifeRatio
        }
    }
#endif

#if !targetEnvironment(simulator)
    private func drawProjectiles(in renderEncoder: MTL4RenderCommandEncoder) {
        guard let mesh = projectileMesh, let pipeline = projectilePipeline, !projectiles.isEmpty else { return }
        guard let rockColorTexture, let earthSampler else { return }
        
        renderEncoder.pushDebugGroup("Draw Projectiles")
        renderEncoder.setRenderPipelineState(pipeline)
        
        // Update instance buffer
        let instanceCount = projectiles.count
        if projectileInstancesBuffer.length < instanceCount * MemoryLayout<matrix_float4x4>.stride {
            projectileInstancesBuffer = device.makeBuffer(length: instanceCount * MemoryLayout<matrix_float4x4>.stride * 2, options: .storageModeShared)
        }
        
        let ptr = projectileInstancesBuffer.contents().bindMemory(to: matrix_float4x4.self, capacity: instanceCount)
        for (i, p) in projectiles.enumerated() {
            ptr[i] = matrix4x4_translation(p.position.x, p.position.y, p.position.z)
        }
        
        // Update argument table with uniforms, vertex buffer, and instances
        let uniformAddress = dynamicUniformBuffer.gpuAddress + UInt64(uniformBufferOffset)
        projectileTable.setAddress(uniformAddress, index: BufferIndex.uniforms.rawValue)
        projectileTable.setAddress(projectileInstancesBuffer.gpuAddress, index: BufferIndex.projectileInstances.rawValue)
        
        // Set vertex buffer in argument table (shader uses buffer binding at BufferIndexVoxelVertices = 0)
        let vertexBuffer = mesh.vertexBuffers[0]
        let vertexBufferAddress = vertexBuffer.buffer.gpuAddress + UInt64(vertexBuffer.offset)
        projectileTable.setAddress(vertexBufferAddress, index: BufferIndex.voxelVertices.rawValue)
        
        renderEncoder.setArgumentTable(projectileTable, stages: [.vertex])
        
        fragmentTable.setAddress(uniformAddress, index: BufferIndex.uniforms.rawValue)
        fragmentTable.setTexture(rockColorTexture.gpuResourceID, index: TextureIndex.rockColor.rawValue)
        fragmentTable.setSamplerState(earthSampler.gpuResourceID, index: 0)
        renderEncoder.setArgumentTable(fragmentTable, stages: [.fragment])
        
        for submesh in mesh.submeshes {
            let indexBuffer = submesh.indexBuffer.buffer
            let indexBufferAddress = indexBuffer.gpuAddress + UInt64(submesh.indexBuffer.offset)
            renderEncoder.drawIndexedPrimitives(primitiveType: submesh.primitiveType,
                                                indexCount: submesh.indexCount,
                                                indexType: submesh.indexType,
                                                indexBuffer: indexBufferAddress,
                                                indexBufferLength: indexBuffer.length - submesh.indexBuffer.offset,
                                                instanceCount: instanceCount)
        }
        renderEncoder.popDebugGroup()
    }
    
    private func drawFloatingFragments(in renderEncoder: MTL4RenderCommandEncoder) {
        guard let pipeline = projectilePipeline, !floatingFragments.isEmpty else { return }
        guard let rockColorTexture, let earthSampler, let fragRenderTable = fragmentRenderTable else { return }
        
        renderEncoder.pushDebugGroup("Draw Floating Fragments")
        renderEncoder.setRenderPipelineState(pipeline)
        
        let uniformAddress = dynamicUniformBuffer.gpuAddress + UInt64(uniformBufferOffset)
        
        for frag in floatingFragments {
            guard frag.vertexCount > 0 else { continue }
            
            // Build transform matrix: translate, rotate, scale
            var modelMatrix = matrix4x4_translation(frag.position.x, frag.position.y, frag.position.z)
            modelMatrix = modelMatrix * matrix4x4_rotation(radians: frag.rotation.x, axis: SIMD3<Float>(1, 0, 0))
            modelMatrix = modelMatrix * matrix4x4_rotation(radians: frag.rotation.y, axis: SIMD3<Float>(0, 1, 0))
            modelMatrix = modelMatrix * matrix4x4_rotation(radians: frag.rotation.z, axis: SIMD3<Float>(0, 0, 1))
            modelMatrix = modelMatrix * matrix4x4_scale(frag.scale, frag.scale, frag.scale)
            
            // Update instance buffer with single instance
            if projectileInstancesBuffer.length >= MemoryLayout<matrix_float4x4>.stride {
                let ptr = projectileInstancesBuffer.contents().bindMemory(to: matrix_float4x4.self, capacity: 1)
                ptr[0] = modelMatrix
            }
            
            // Setup argument tables
            fragRenderTable.setAddress(uniformAddress, index: BufferIndex.uniforms.rawValue)
            fragRenderTable.setAddress(projectileInstancesBuffer.gpuAddress, index: BufferIndex.projectileInstances.rawValue)
            fragRenderTable.setAddress(frag.vertexBuffer.gpuAddress, index: BufferIndex.voxelVertices.rawValue)
            renderEncoder.setArgumentTable(fragRenderTable, stages: [.vertex])
            
            fragmentTable.setAddress(uniformAddress, index: BufferIndex.uniforms.rawValue)
            fragmentTable.setTexture(rockColorTexture.gpuResourceID, index: TextureIndex.rockColor.rawValue)
            fragmentTable.setSamplerState(earthSampler.gpuResourceID, index: 0)
            renderEncoder.setArgumentTable(fragmentTable, stages: [.fragment])
            
            // Draw as triangles
            renderEncoder.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: Int(frag.vertexCount))
        }
        
        renderEncoder.popDebugGroup()
    }
#endif
    
    func draw(in view: MTKView) {
        /// Per frame updates hare
        
#if !targetEnvironment(simulator)

        guard let drawable = view.currentDrawable else { return }
        
        /// Delay getting the currentRenderPassDescriptor until we absolutely need it to avoid
        ///   holding onto the drawable and blocking the display pipeline any longer than necessary
        guard let renderPassDescriptor = view.currentMTL4RenderPassDescriptor else { return }
                    
        let previousValueToWaitFor = self.frameIndex - maxBuffersInFlight
        self.endFrameEvent.wait(untilSignaledValue: UInt64(previousValueToWaitFor), timeoutMS: 10)
        
        // Read vertex count for pending fragments (GPU has finished by now)
        if pendingFragmentVertexCountRead {
            pendingFragmentVertexCountRead = false
            for i in floatingFragments.indices {
                if floatingFragments[i].vertexCount == 0 {
                    let counterPtr = floatingFragments[i].counterBuffer.contents().bindMemory(to: UInt32.self, capacity: 1)
                    let vertCount = counterPtr[0]
                    floatingFragments[i].vertexCount = vertCount
                    print("Fragment vertex count: \(vertCount)")
                }
            }
        }
        
        // Process pending fragment extraction (GPU finished, can now read params)
        if pendingFragmentExtraction {
            pendingFragmentExtraction = false
            shouldGenerateFragmentMesh = true
            markAllChunksDirty()
        }

        if let pendingResolution = pendingVoxelResolution {
            self.endFrameEvent.wait(untilSignaledValue: UInt64(self.frameIndex - 1), timeoutMS: 1000)
            rebuildVoxelResources(resolution: pendingResolution)
            pendingVoxelResolution = nil
        }
        
        self.updateDynamicBufferState()
        
        let commandAllocator = self.commandAllocators[uniformBufferIndex]
        commandAllocator.reset()
        commandBuffer.beginCommandBuffer(allocator: commandAllocator)
        
        self.updateGameState()
        self.updateProjectiles()
        
        let gridSize = Int(voxelsPerAxis)
        let threadsPerGroup = MTLSize(width: 4, height: 4, depth: 4)

        var edit = pendingEdit ?? VoxelEdit(type: .sphere,
                                            active: 0,
                                            radius: 0,
                                            padding0: 0,
                                            center: SIMD3<Float>(0, 0, 0),
                                            padding1: 0,
                                            halfSize: SIMD3<Float>(0, 0, 0),
                                            padding2: 0,
                                            rayOrigin: SIMD3<Float>(0, 0, 0),
                                            padding3: 0,
                                            rayDirection: SIMD3<Float>(0, 0, 0),
                                            useRaycast: 0,
                                            performCarve: 0)
        memcpy(editBuffer.contents(), &edit, MemoryLayout<VoxelEdit>.stride)
        pendingEdit = nil

        if needsVoxelInit {
            markAllChunksDirty()
        }

        let activeChunks = selectActiveChunks()
        var regenJobs: [(chunkIndex: Int, slotIndex: Int, chunkVoxelSize: UInt32)] = []

        for chunkIndex in activeChunks {
            let slotIndex = acquireSlot(for: chunkIndex)
            chunks[chunkIndex].lastUsedFrame = frameIndex
            meshSlots[slotIndex].lastUsedFrame = frameIndex
            if chunks[chunkIndex].dirty {
                let chunkVoxelSize = chunkVoxelSizeForChunk(at: chunkIndex)
                if chunkVoxelSize > 1 {
                    regenJobs.append((chunkIndex, slotIndex, chunkVoxelSize))
                }
            }
        }

        // Single compute encoder for all compute passes
        if let computeEncoder = self.commandBuffer.makeComputeCommandEncoder() {
            computeEncoder.label = "Compute Pass"

            // Init voxels (only first frame)
            if needsVoxelInit {
                computeEncoder.setArgumentTable(self.computeGlobalTable)
                computeEncoder.setComputePipelineState(initVoxelsPipeline)
                let grid = MTLSize(width: gridSize, height: gridSize, depth: gridSize)
                computeEncoder.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: threadsPerGroup)
                needsVoxelInit = false
            }

            // Apply edit if active
            if edit.active != 0 {
                if edit.useRaycast != 0 {
                    computeEncoder.setArgumentTable(self.computeGlobalTable)
                    computeEncoder.setComputePipelineState(raycastPipeline)
                    computeEncoder.dispatchThreads(threadsPerGrid: MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                    computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                }
                
                computeEncoder.setArgumentTable(self.computeGlobalTable)
                computeEncoder.setComputePipelineState(applyEditPipeline)
                let grid = MTLSize(width: gridSize, height: gridSize, depth: gridSize)
                computeEncoder.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: threadsPerGroup)
                
                // If auto CC is enabled and we just carved, trigger analysis immediately
                if isAutoCCEnabled && edit.performCarve != 0 {
                    pendingRemoveSmallComponent = true
                }
                
                // Barrier to ensure edit is visible to subsequent CC analysis
                computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
            }
            
            // Connected Component Analysis - remove smallest component and create floating fragment
            if pendingRemoveSmallComponent, let ccTable = ccTable {
                
                pendingRemoveSmallComponent = false
                let grid = MTLSize(width: gridSize, height: gridSize, depth: gridSize)
                let ccVoxelCount = Int(voxelsPerAxis * voxelsPerAxis * voxelsPerAxis)
                
                // Step 1: Initialize labels
                computeEncoder.setArgumentTable(ccTable)
                computeEncoder.setComputePipelineState(ccInitLabelsPipeline)
                computeEncoder.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: threadsPerGroup)
                computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                
                // Step 2: Label propagation (iterate until convergence)
                let maxIterations = Int(voxelsPerAxis) * 2  // Should be enough for most cases
                for _ in 0..<maxIterations {
                    // Copy labels to prev
                    computeEncoder.setArgumentTable(ccTable)
                    computeEncoder.setComputePipelineState(ccCopyLabelsPipeline)
                    computeEncoder.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: threadsPerGroup)
                    computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                    
                    // Clear changed counter
                    computeEncoder.setArgumentTable(ccTable)
                    computeEncoder.setComputePipelineState(ccClearChangedPipeline)
                    computeEncoder.dispatchThreads(threadsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                                   threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                    computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                    
                    // Propagate labels
                    computeEncoder.setArgumentTable(ccTable)
                    computeEncoder.setComputePipelineState(ccPropagateLabelsPipeline)
                    computeEncoder.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: threadsPerGroup)
                    computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                }
                
                // Step 3: Clear counts
                computeEncoder.setArgumentTable(ccTable)
                computeEncoder.setComputePipelineState(ccClearCountsPipeline)
                computeEncoder.dispatchThreads(threadsPerGrid: MTLSize(width: ccVoxelCount, height: 1, depth: 1),
                                               threadsPerThreadgroup: MTLSize(width: min(256, ccVoxelCount), height: 1, depth: 1))
                computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                
                // Step 4: Count voxels per label
                computeEncoder.setArgumentTable(ccTable)
                computeEncoder.setComputePipelineState(ccCountPerLabelPipeline)
                computeEncoder.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: threadsPerGroup)
                computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                
                // Step 5: Find smallest component
                computeEncoder.setArgumentTable(ccTable)
                computeEncoder.setComputePipelineState(ccFindSmallestPipeline)
                computeEncoder.dispatchThreads(threadsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                               threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                
                // Step 6: Compute bounding box of the target component
                // Override slots 5,6 with fragment buffers for ccComputeBounds/ccExtract
                if let fragDensities = fragmentDensitiesBuffer,
                   let fragParams = fragmentParamsBuffer {
                    ccTable.setAddress(fragDensities.gpuAddress, index: BufferIndex.fragmentDensities.rawValue)
                    ccTable.setAddress(fragParams.gpuAddress, index: BufferIndex.fragmentParams.rawValue)
                }
                computeEncoder.setArgumentTable(ccTable)
                computeEncoder.setComputePipelineState(ccComputeBoundsPipeline)
                computeEncoder.dispatchThreads(threadsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                               threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                
                // Step 7: Extract component to fragment density buffer
                let fragGrid = MTLSize(width: Int(fragmentGridSize), height: Int(fragmentGridSize), depth: Int(fragmentGridSize))
                computeEncoder.setArgumentTable(ccTable)
                computeEncoder.setComputePipelineState(ccExtractWithBoundsPipeline)
                computeEncoder.dispatchThreads(threadsPerGrid: fragGrid, threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
                computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                
                // Flag to generate fragment mesh NEXT frame (need GPU to complete extraction first)
                pendingFragmentExtraction = true
            }

            // Generate fragment mesh if needed
            if shouldGenerateFragmentMesh, let fragTable = fragmentComputeTable {
                shouldGenerateFragmentMesh = false
                
                // Read fragment params to get actual size
                // NOTE: fragmentParams was written by GPU in ccComputeBounds, need barrier
                if let fragParams = fragmentParamsBuffer {
                    let paramsPtr = fragParams.contents().bindMemory(to: UInt32.self, capacity: 16)
                    let dstSize = paramsPtr[0]
                    let downsample = paramsPtr[1]
                    let minX = paramsPtr[2]
                    let minY = paramsPtr[3]
                    let minZ = paramsPtr[4]
                    let centerXBits = paramsPtr[8]
                    let centerYBits = paramsPtr[9]
                    let centerZBits = paramsPtr[10]
                    
                    print("Fragment params: dstSize=\(dstSize), downsample=\(downsample), min=(\(minX),\(minY),\(minZ))")
                    
                    if dstSize > 0 {
                        // Calculate center position in world space
                        let centerX = Float(bitPattern: centerXBits)
                        let centerY = Float(bitPattern: centerYBits)
                        let centerZ = Float(bitPattern: centerZBits)
                        let worldCenter = volumeOrigin + SIMD3<Float>(centerX, centerY, centerZ) * voxelSize
                        
                        // Fragment voxel size (scaled by downsample)
                        let fragVoxelSize = voxelSize * Float(downsample)
                        let fragExtent = Float(dstSize) * fragVoxelSize
                        let fragOrigin = volumeOrigin + SIMD3<Float>(Float(minX), Float(minY), Float(minZ)) * voxelSize
                        
                        // Update fragment voxel params
                        if let fragVoxelParams = fragmentVoxelParamsBuffer {
                            var params = VoxelParams(
                                size: dstSize,
                                maxVertexCount: 18 * dstSize * dstSize * dstSize,
                                chunkSize: dstSize,
                                chunkStride: dstSize - 1,
                                chunkOrigin: SIMD3<UInt32>(0, 0, 0),
                                maxVolumeToRemove: 0,
                                voxelSize: fragVoxelSize,
                                isoLevel: 0.0,
                                origin: fragOrigin,
                                padding: 0
                            )
                            memcpy(fragVoxelParams.contents(), &params, MemoryLayout<VoxelParams>.stride)
                        }
                        
                        // Clear counter
                        computeEncoder.setArgumentTable(fragTable)
                        computeEncoder.setComputePipelineState(clearCounterPipeline)
                        computeEncoder.dispatchThreads(threadsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                                       threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                        computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                        
                        // Extract fragment mesh with the active surface mode.
                        computeEncoder.setComputePipelineState(activeMeshExtractionPipeline())
                        let fragCellCount = Int(dstSize - 1)
                        if fragCellCount > 0 {
                            let fragMcGrid = MTLSize(width: fragCellCount, height: fragCellCount, depth: fragCellCount)
                            computeEncoder.dispatchThreads(threadsPerGrid: fragMcGrid, threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
                            computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                        }
                        
                        // Build indirect args
                        computeEncoder.setComputePipelineState(buildIndirectArgsPipeline)
                        computeEncoder.dispatchThreads(threadsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                                       threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                        computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                        
                        // Create floating fragment
                        if let vtxBuffer = fragmentVertexBuffer,
                           let counterBuffer = fragmentCounterBuffer,
                           let argsBuffer = fragmentIndirectArgsBuffer {
                            // Random direction - fly away from center
                            let flyDir = normalize(worldCenter - SIMD3<Float>(0, 0, 0))
                            let randomAngle = Float.random(in: 0...Float.pi * 2)
                            let perpX = SIMD3<Float>(cos(randomAngle), 0, sin(randomAngle))
                            let velocity = flyDir * 2.0 + perpX * 0.5 + SIMD3<Float>(0, 1, 0) * 0.3
                            
                            let fragment = FloatingFragment(
                                position: worldCenter,
                                velocity: velocity,
                                rotation: SIMD3<Float>(0, 0, 0),
                                angularVelocity: SIMD3<Float>(
                                    Float.random(in: -2...2),
                                    Float.random(in: -2...2),
                                    Float.random(in: -2...2)
                                ),
                                scale: 1.0,
                                lifetime: 3.0,
                                maxLifetime: 3.0,
                                vertexBuffer: vtxBuffer,
                                counterBuffer: counterBuffer,
                                indirectArgsBuffer: argsBuffer,
                                vertexCount: 0,  // Will be read next frame
                                gridSize: dstSize,
                                voxelSize: fragVoxelSize
                            )
                            floatingFragments.append(fragment)
                            pendingFragmentVertexCountRead = true
                        }
                        
                        // Step 8: Remove the component from main density buffer (Moved from previous frame)
                        if let ccTable = ccTable {
                            computeEncoder.setArgumentTable(ccTable)
                            computeEncoder.setComputePipelineState(ccRemoveComponentPipeline)
                            let grid = MTLSize(width: gridSize, height: gridSize, depth: gridSize)
                            computeEncoder.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: threadsPerGroup)
                            computeEncoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
                        }
                    }
                }
            }

            for job in regenJobs {
                updateSlotParams(slotIndex: job.slotIndex, chunkIndex: job.chunkIndex, chunkVoxelSize: job.chunkVoxelSize)
                let slot = meshSlots[job.slotIndex]

                computeEncoder.setArgumentTable(slot.computeTable)
                computeEncoder.setComputePipelineState(clearCounterPipeline)
                computeEncoder.dispatchThreads(threadsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                               threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

                computeEncoder.barrier(afterEncoderStages: MTLStages.dispatch, beforeEncoderStages: MTLStages.dispatch, visibilityOptions: .device)

                computeEncoder.setComputePipelineState(activeMeshExtractionPipeline())
                let cellCount = Int(job.chunkVoxelSize - 1)
                let mcGrid = MTLSize(width: cellCount, height: cellCount, depth: cellCount)
                computeEncoder.dispatchThreads(threadsPerGrid: mcGrid, threadsPerThreadgroup: threadsPerGroup)

                computeEncoder.barrier(afterEncoderStages: MTLStages.dispatch, beforeEncoderStages: MTLStages.dispatch, visibilityOptions: .device)

                computeEncoder.setComputePipelineState(buildIndirectArgsPipeline)
                computeEncoder.dispatchThreads(threadsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
                                               threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

                chunks[job.chunkIndex].dirty = false
            }

            computeEncoder.updateFence(computeToRenderFence, afterEncoderStages: .dispatch)
            computeEncoder.endEncoding()
        }

        guard let renderEncoder = self.commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
            fatalError("Failed to create render command encoder")
        }

        renderEncoder.waitForFence(computeToRenderFence, beforeEncoderStages: .vertex)
        renderEncoder.label = "Primary Render Encoder"
        renderEncoder.pushDebugGroup("Draw Voxels")
        renderEncoder.setCullMode(.back)
        renderEncoder.setFrontFacing(.counterClockwise)
        renderEncoder.setRenderPipelineState(pipelineState)
        renderEncoder.setDepthStencilState(depthState)
        let uniformAddress = dynamicUniformBuffer.gpuAddress + UInt64(uniformBufferOffset)
        if let earthTexture,
           let earthNormalTexture,
           let earthSpecularTexture,
           let lavaColorTexture,
           let lavaNormalTexture,
           let lavaEmissionTexture,
           let rockColorTexture,
           let rockNormalTexture,
           let rockRoughnessTexture,
           let cloudTexture,
           let earthSampler {
            fragmentTable.setAddress(uniformAddress, index: BufferIndex.uniforms.rawValue)
            fragmentTable.setTexture(earthTexture.gpuResourceID, index: TextureIndex.color.rawValue)
            fragmentTable.setTexture(earthNormalTexture.gpuResourceID, index: TextureIndex.normal.rawValue)
            fragmentTable.setTexture(earthSpecularTexture.gpuResourceID, index: TextureIndex.specular.rawValue)
            fragmentTable.setTexture(lavaColorTexture.gpuResourceID, index: TextureIndex.lavaColor.rawValue)
            fragmentTable.setTexture(lavaNormalTexture.gpuResourceID, index: TextureIndex.lavaNormal.rawValue)
            fragmentTable.setTexture(lavaEmissionTexture.gpuResourceID, index: TextureIndex.lavaEmission.rawValue)
            fragmentTable.setTexture(rockColorTexture.gpuResourceID, index: TextureIndex.rockColor.rawValue)
            fragmentTable.setTexture(rockNormalTexture.gpuResourceID, index: TextureIndex.rockNormal.rawValue)
            fragmentTable.setTexture(rockRoughnessTexture.gpuResourceID, index: TextureIndex.rockRoughness.rawValue)
            fragmentTable.setTexture(cloudTexture.gpuResourceID, index: TextureIndex.cloud.rawValue)
            fragmentTable.setSamplerState(earthSampler.gpuResourceID, index: 0)
            renderEncoder.setArgumentTable(fragmentTable, stages: [.fragment])
        }

        for chunkIndex in activeChunks {
            guard let slotIndex = chunks[chunkIndex].slotIndex else { continue }
            let slot = meshSlots[slotIndex]
            slot.renderTable.setAddress(uniformAddress, index: BufferIndex.uniforms.rawValue)
            renderEncoder.setArgumentTable(slot.renderTable, stages: [.vertex])
            renderEncoder.drawPrimitives(primitiveType: .triangle, indirectBuffer: slot.indirectArgsBuffer.gpuAddress)
        }
        
        drawProjectiles(in: renderEncoder)
        drawFloatingFragments(in: renderEncoder)

        renderEncoder.popDebugGroup()
        renderEncoder.endEncoding()
        
        commandBuffer.useResidencySet((view.layer as! CAMetalLayer).residencySet);
        commandBuffer.endCommandBuffer()
        
        commandQueue.waitForDrawable(drawable);
        commandQueue.commit([commandBuffer])
        commandQueue.signalDrawable(drawable);
        commandQueue.signalEvent(self.endFrameEvent, value: UInt64(self.frameIndex))
        self.frameIndex += 1
        drawable.present();
#endif
    }
    
    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        /// Respond to drawable size or orientation changes here
        
        let aspect = Float(size.width) / Float(size.height)
        projectionMatrix = matrix_perspective_right_hand(fovyRadians: radians_from_degrees(65), aspectRatio:aspect, nearZ: 0.1, farZ: 100.0)
    }

    @MainActor
    func enqueueEdit(at point: CGPoint, in view: MTKView, type: GeometryTyoe) {
#if !targetEnvironment(simulator)
        let ray = screenPointToRay(point, view: view)
        let rayModel = transformRayToModelSpace(ray)
        
        if interactionType == .projectile {
            probeRaycast(rayModel: rayModel, rayWorld: ray)
            return
        }
        
        let radius = voxelSize * 2.2
        let halfSize = SIMD3<Float>(repeating: voxelSize * 2.0)
        pendingEdit = VoxelEdit(type: type,
                                active: 1,
                                radius: radius,
                                padding0: 0,
                                center: SIMD3<Float>(0, 0, 0),
                                padding1: 0,
                                halfSize: halfSize,
                                padding2: 0,
                                rayOrigin: rayModel.origin,
                                padding3: 0,
                                rayDirection: rayModel.direction,
                                useRaycast: 1,
                                performCarve: 1)
        markAllChunksDirty()
#endif
    }

#if !targetEnvironment(simulator)
    @MainActor
    private func probeRaycast(rayModel: (origin: SIMD3<Float>, direction: SIMD3<Float>), rayWorld: (origin: SIMD3<Float>, direction: SIMD3<Float>)) {
        guard let probeBuffer = device.makeBuffer(length: MemoryLayout<VoxelEdit>.stride, options: .storageModeShared),
              let commandBuffer = legacyCommandQueue.makeCommandBuffer(),
              let computeEncoder = commandBuffer.makeComputeCommandEncoder() else { return }
        
        var edit = VoxelEdit(type: .sphere,
                             active: 1,
                             radius: 0,
                             padding0: 0,
                             center: SIMD3<Float>(0, 0, 0),
                             padding1: 0,
                             halfSize: SIMD3<Float>(0, 0, 0),
                             padding2: 0,
                             rayOrigin: rayModel.origin,
                             padding3: 0,
                             rayDirection: rayModel.direction,
                             useRaycast: 1,
                             performCarve: 0)
        memcpy(probeBuffer.contents(), &edit, MemoryLayout<VoxelEdit>.stride)
        
        probeTable.setAddress(voxelDensitiesBuffer.gpuAddress, index: BufferIndex.voxelDensities.rawValue)
        probeTable.setAddress(voxelParamsBuffer.gpuAddress, index: BufferIndex.voxelParams.rawValue)
        probeTable.setAddress(probeBuffer.gpuAddress, index: BufferIndex.voxelEdit.rawValue)
        
        // Use standard Metal API for compute encoder
        computeEncoder.setBuffer(voxelDensitiesBuffer, offset: 0, index: BufferIndex.voxelDensities.rawValue)
        computeEncoder.setBuffer(voxelParamsBuffer, offset: 0, index: BufferIndex.voxelParams.rawValue)
        computeEncoder.setBuffer(probeBuffer, offset: 0, index: BufferIndex.voxelEdit.rawValue)
        computeEncoder.setComputePipelineState(raycastPipeline)
        computeEncoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        computeEncoder.endEncoding()
        
        commandBuffer.addCompletedHandler { [weak self] (buffer: MTLCommandBuffer) in
            guard let self = self else { return }
            let result = probeBuffer.contents().bindMemory(to: VoxelEdit.self, capacity: 1).pointee
            if result.active != 0 {
                DispatchQueue.main.async {
                    self.spawnProjectile(fromWorld: rayWorld.origin, toModel: result.center)
                }
            }
        }
        commandBuffer.commit()
    }
#endif
    
    private func spawnProjectile(fromWorld: SIMD3<Float>, toModel: SIMD3<Float>) {
        let p = Projectile(position: fromWorld, targetModel: toModel, start: fromWorld, progress: 0.0, active: true)
        projectiles.append(p)
    }
    
    @MainActor
    func removeSmallestComponent() {
#if !targetEnvironment(simulator)
        pendingRemoveSmallComponent = true
#endif
    }

    @MainActor
    func requestVoxelResolution(_ resolution: UInt32) {
#if !targetEnvironment(simulator)
        let maxAllowed = maximumResolutionForBudget()
        let clamped = max(16, min(maxAllowed, resolution))
        if clamped != resolution {
            print("Requested resolution \(resolution) is too large; clamped to \(clamped).")
        }
        if clamped == voxelsPerAxis {
            return
        }
        pendingVoxelResolution = clamped
        needsVoxelInit = true
#endif
    }

    @MainActor
    func requestMeshExtractionMode(_ mode: MeshExtractionMode) {
#if !targetEnvironment(simulator)
        if meshExtractionMode == mode {
            return
        }
        meshExtractionMode = mode
        markAllChunksDirty()
#endif
    }

    private func hitPointInVolume(screenPoint: CGPoint, view: MTKView) -> SIMD3<Float>? {
        let ray = screenPointToRay(screenPoint, view: view)
        let rayModel = transformRayToModelSpace(ray)
        let extent = Float(voxelsPerAxis - 1) * voxelSize
        let minBounds = SIMD3<Float>(-extent * 0.5, -extent * 0.5, -extent * 0.5)
        let maxBounds = minBounds + SIMD3<Float>(repeating: extent)
        guard let t = intersectRayAABB(origin: rayModel.origin, direction: rayModel.direction, minBounds: minBounds, maxBounds: maxBounds) else {
            return nil
        }
        let hitModel = rayModel.origin + rayModel.direction * t
        return hitModel
    }

    private func screenPointToRay(_ point: CGPoint, view: MTKView) -> (origin: SIMD3<Float>, direction: SIMD3<Float>) {
        let scale = Float(view.contentScaleFactor)
        let width = Float(view.drawableSize.width)
        let height = Float(view.drawableSize.height)
        let px = Float(point.x) * scale
        let py = Float(point.y) * scale
        let x = (2.0 * px / width) - 1.0
        let y = 1.0 - (2.0 * py / height)
        let near = SIMD4<Float>(x, y, 0.0, 1.0)
        let far = SIMD4<Float>(x, y, 1.0, 1.0)
        var nearWorld = simd_mul(inverseViewProjection, near)
        var farWorld = simd_mul(inverseViewProjection, far)
        nearWorld /= nearWorld.w
        farWorld /= farWorld.w
        let origin = SIMD3<Float>(nearWorld.x, nearWorld.y, nearWorld.z)
        let direction = normalize(SIMD3<Float>(farWorld.x - nearWorld.x, farWorld.y - nearWorld.y, farWorld.z - nearWorld.z))
        return (origin, direction)
    }

    private func transformRayToModelSpace(_ ray: (origin: SIMD3<Float>, direction: SIMD3<Float>)) -> (origin: SIMD3<Float>, direction: SIMD3<Float>) {
        let origin4 = SIMD4<Float>(ray.origin, 1.0)
        let dir4 = SIMD4<Float>(ray.direction, 0.0)
        let originModel4 = simd_mul(inverseModelMatrix, origin4)
        let dirModel4 = simd_mul(inverseModelMatrix, dir4)
        let origin = SIMD3<Float>(originModel4.x, originModel4.y, originModel4.z)
        let direction = normalize(SIMD3<Float>(dirModel4.x, dirModel4.y, dirModel4.z))
        return (origin, direction)
    }

    private func transformPointToModelSpace(_ point: SIMD3<Float>) -> SIMD3<Float> {
        let point4 = SIMD4<Float>(point, 1.0)
        let model4 = simd_mul(inverseModelMatrix, point4)
        return SIMD3<Float>(model4.x, model4.y, model4.z)
    }

    private func intersectRayAABB(origin: SIMD3<Float>, direction: SIMD3<Float>, minBounds: SIMD3<Float>, maxBounds: SIMD3<Float>) -> Float? {
        let invDir = SIMD3<Float>(1.0 / direction.x, 1.0 / direction.y, 1.0 / direction.z)
        let t0 = (minBounds - origin) * invDir
        let t1 = (maxBounds - origin) * invDir
        let tMin = simd.min(t0, t1)
        let tMax = simd.max(t0, t1)
        let tEnter = max(max(tMin.x, tMin.y), tMin.z)
        let tExit = min(min(tMax.x, tMax.y), tMax.z)
        if tExit < max(tEnter, 0.0) {
            return nil
        }
        return tEnter > 0 ? tEnter : tExit
    }

    private func buildChunks() {
        let stride = Int(chunkSize - 1)
        let cellCount = max(1, Int(voxelsPerAxis - 1))
        let count = max(1, (cellCount + stride - 1) / stride)
        chunkCounts = SIMD3<UInt32>(UInt32(count), UInt32(count), UInt32(count))

        chunks.removeAll(keepingCapacity: true)
        chunks.reserveCapacity(count * count * count)

        for z in 0..<count {
            for y in 0..<count {
                for x in 0..<count {
                    let origin = SIMD3<UInt32>(UInt32(x * stride),
                                               UInt32(y * stride),
                                               UInt32(z * stride))
                    let sizeX = max(1, min(Int(chunkSize), Int(voxelsPerAxis) - Int(origin.x)))
                    let sizeY = max(1, min(Int(chunkSize), Int(voxelsPerAxis) - Int(origin.y)))
                    let sizeZ = max(1, min(Int(chunkSize), Int(voxelsPerAxis) - Int(origin.z)))
                    let center = SIMD3<Float>(Float(origin.x) + Float(sizeX - 1) * 0.5,
                                              Float(origin.y) + Float(sizeY - 1) * 0.5,
                                              Float(origin.z) + Float(sizeZ - 1) * 0.5)
                    let centerWorld = volumeOrigin + center * voxelSize
                    chunks.append(Chunk(coord: SIMD3<UInt32>(UInt32(x), UInt32(y), UInt32(z)),
                                        origin: origin,
                                        center: centerWorld,
                                        slotIndex: nil,
                                        dirty: true,
                                        lastUsedFrame: -1))
                }
            }
        }
    }

#if !targetEnvironment(simulator)
    private func markAllChunksDirty() {
        for index in chunks.indices {
            chunks[index].dirty = true
            chunks[index].slotIndex = nil
        }
        for index in meshSlots.indices {
            meshSlots[index].chunkIndex = nil
            meshSlots[index].lastUsedFrame = -1
        }
    }

    private func markDirtyChunks(center: SIMD3<Float>, radius: Float, halfSize: SIMD3<Float>, type: GeometryTyoe) {
        let minWorld: SIMD3<Float>
        let maxWorld: SIMD3<Float>
        if type == .sphere {
            let r = SIMD3<Float>(repeating: radius)
            minWorld = center - r
            maxWorld = center + r
        } else {
            minWorld = center - halfSize
            maxWorld = center + halfSize
        }

        let minVoxel = floor((minWorld - volumeOrigin) / voxelSize)
        let maxVoxel = floor((maxWorld - volumeOrigin) / voxelSize)

        let minClamped = SIMD3<Int>(max(0, Int(minVoxel.x)),
                                    max(0, Int(minVoxel.y)),
                                    max(0, Int(minVoxel.z)))
        let maxClamped = SIMD3<Int>(min(Int(voxelsPerAxis - 1), Int(maxVoxel.x)),
                                    min(Int(voxelsPerAxis - 1), Int(maxVoxel.y)),
                                    min(Int(voxelsPerAxis - 1), Int(maxVoxel.z)))

        let stride = Int(chunkSize - 1)
        let minChunk = SIMD3<Int>(minClamped.x / stride,
                                  minClamped.y / stride,
                                  minClamped.z / stride)
        let maxChunk = SIMD3<Int>(maxClamped.x / stride,
                                  maxClamped.y / stride,
                                  maxClamped.z / stride)

        if minChunk.x > maxChunk.x || minChunk.y > maxChunk.y || minChunk.z > maxChunk.z {
            return
        }

        for cz in minChunk.z...maxChunk.z {
            for cy in minChunk.y...maxChunk.y {
                for cx in minChunk.x...maxChunk.x {
                    let coord = SIMD3<UInt32>(UInt32(cx), UInt32(cy), UInt32(cz))
                    if let index = chunkIndex(for: coord) {
                        chunks[index].dirty = true
                    }
                }
            }
        }
    }

    private func chunkIndex(for coord: SIMD3<UInt32>) -> Int? {
        if coord.x >= chunkCounts.x || coord.y >= chunkCounts.y || coord.z >= chunkCounts.z {
            return nil
        }
        return Int((coord.z * chunkCounts.y + coord.y) * chunkCounts.x + coord.x)
    }

    private func selectActiveChunks() -> [Int] {
        if chunks.isEmpty {
            return []
        }
        let focus = lastEditCenter ?? transformPointToModelSpace(cameraPosition)
        let maxCount = min(meshSlotCount, chunks.count)
        let sorted = chunks.enumerated().sorted { lhs, rhs in
            let dl = simd_length_squared(lhs.element.center - focus)
            let dr = simd_length_squared(rhs.element.center - focus)
            if dl == dr {
                return lhs.offset < rhs.offset
            }
            return dl < dr
        }
        return sorted.prefix(maxCount).map { $0.offset }
    }

    private func acquireSlot(for chunkIndex: Int) -> Int {
        if let slotIndex = chunks[chunkIndex].slotIndex {
            return slotIndex
        }
        if let freeIndex = meshSlots.firstIndex(where: { $0.chunkIndex == nil }) {
            meshSlots[freeIndex].chunkIndex = chunkIndex
            chunks[chunkIndex].slotIndex = freeIndex
            chunks[chunkIndex].dirty = true
            return freeIndex
        }
        let lruIndex = meshSlots.indices.min { meshSlots[$0].lastUsedFrame < meshSlots[$1].lastUsedFrame } ?? 0
        if let oldChunk = meshSlots[lruIndex].chunkIndex {
            chunks[oldChunk].slotIndex = nil
        }
        meshSlots[lruIndex].chunkIndex = chunkIndex
        chunks[chunkIndex].slotIndex = lruIndex
        chunks[chunkIndex].dirty = true
        return lruIndex
    }

    private func chunkVoxelSizeForChunk(at index: Int) -> UInt32 {
        _ = index
        if voxelsPerAxis < chunkSize {
            return voxelsPerAxis
        }
        return chunkSize
    }

    private func activeMeshExtractionPipeline() -> MTLComputePipelineState {
        meshExtractionMode == .dualContour ? dualContourPipeline : marchingCubesPipeline
    }

    private func updateSlotParams(slotIndex: Int, chunkIndex: Int, chunkVoxelSize: UInt32) {
        let origin = chunks[chunkIndex].origin
        let stride = max(UInt32(1), chunkVoxelSize - 1)
        
        // Scale max removal volume by resolution (base 32 -> 1024)
        let scaleFactor = Float(voxelsPerAxis) / 32.0
        let maxVolume = UInt32(1024.0 * scaleFactor * scaleFactor * scaleFactor)
        
        var params = VoxelParams(size: voxelsPerAxis,
                                 maxVertexCount: meshSlotVertexCapacity,
                                 chunkSize: chunkVoxelSize,
                                 chunkStride: stride,
                                 chunkOrigin: origin,
                                 maxVolumeToRemove: maxVolume,
                                 voxelSize: voxelSize,
                                 isoLevel: 0.0,
                                 origin: volumeOrigin,
                                 padding: 0)
        memcpy(meshSlots[slotIndex].paramsBuffer.contents(), &params, MemoryLayout<VoxelParams>.stride)
    }

    private func maximumResolutionForBudget() -> UInt32 {
        let recommended = device.recommendedMaxWorkingSetSize
        let densityBudget = max(UInt64(256 * 1024 * 1024),
                                recommended > meshBudgetBytes ? (recommended - meshBudgetBytes) : (recommended / 2))
        let maxVoxels = Double(densityBudget / UInt64(MemoryLayout<Float>.stride))
        let maxRes = UInt32(pow(maxVoxels, 1.0 / 3.0))
        return max(16, min(maxRes, 2048))
    }

    private func rebuildVoxelResources(resolution: UInt32) {
        let newVoxelSize = volumeExtent / max(1.0, Float(resolution - 1))
        let voxelCount = Int(resolution * resolution * resolution)
        guard let densitiesBuffer = device.makeBuffer(length: voxelCount * MemoryLayout<Float>.stride, options: [.storageModePrivate]) else {
            return
        }

        let slotBytes = max(1 * 1024 * 1024, Int(meshBudgetBytes / UInt64(meshSlotCount)))
        meshSlotVertexCapacity = UInt32(slotBytes / MemoryLayout<VoxelVertex>.stride)
        let slotVertexBytes = Int(meshSlotVertexCapacity) * MemoryLayout<VoxelVertex>.stride

        let slotRenderTableDesc = MTL4ArgumentTableDescriptor()
        slotRenderTableDesc.maxBufferBindCount = 2
        let slotComputeTableDesc = MTL4ArgumentTableDescriptor()
        slotComputeTableDesc.maxBufferBindCount = 7

        var slots: [MeshSlot] = []
        slots.reserveCapacity(meshSlotCount)
        for _ in 0..<meshSlotCount {
            guard let vtxBuffer = device.makeBuffer(length: slotVertexBytes, options: [.storageModePrivate]),
                  let counterBuffer = device.makeBuffer(length: MemoryLayout<UInt32>.stride, options: [.storageModePrivate]),
                  let argsBuffer = device.makeBuffer(length: MemoryLayout<MTLDrawPrimitivesIndirectArguments>.stride, options: [.storageModePrivate]),
                  let paramsBuffer = device.makeBuffer(length: MemoryLayout<VoxelParams>.stride, options: [.storageModeShared]) else {
                return
            }

            let computeTable = try! device.makeArgumentTable(descriptor: slotComputeTableDesc)
            computeTable.setAddress(densitiesBuffer.gpuAddress, index: BufferIndex.voxelDensities.rawValue)
            computeTable.setAddress(paramsBuffer.gpuAddress, index: BufferIndex.voxelParams.rawValue)
            computeTable.setAddress(vtxBuffer.gpuAddress, index: BufferIndex.voxelVertices.rawValue)
            computeTable.setAddress(counterBuffer.gpuAddress, index: BufferIndex.vertexCounter.rawValue)
            computeTable.setAddress(argsBuffer.gpuAddress, index: BufferIndex.indirectArgs.rawValue)

            let renderTable = try! device.makeArgumentTable(descriptor: slotRenderTableDesc)
            renderTable.setAddress(vtxBuffer.gpuAddress, index: BufferIndex.voxelVertices.rawValue)

            slots.append(MeshSlot(vertexBuffer: vtxBuffer,
                                  counterBuffer: counterBuffer,
                                  indirectArgsBuffer: argsBuffer,
                                  paramsBuffer: paramsBuffer,
                                  computeTable: computeTable,
                                  renderTable: renderTable,
                                  chunkIndex: nil,
                                  lastUsedFrame: -1))
        }

        voxelsPerAxis = resolution
        voxelSize = newVoxelSize
        voxelDensitiesBuffer = densitiesBuffer
        meshSlots = slots

        let extent = Float(resolution - 1) * voxelSize
        let origin = SIMD3<Float>(-extent * 0.5, -extent * 0.5, -extent * 0.5)
        volumeOrigin = origin

        // Scale max removal volume by resolution (base 32 -> 1024)
        let scaleFactor = Float(resolution) / 32.0
        let maxVolume = UInt32(1024.0 * scaleFactor * scaleFactor * scaleFactor)

        var params = VoxelParams(size: resolution,
                                 maxVertexCount: meshSlotVertexCapacity,
                                 chunkSize: chunkSize,
                                 chunkStride: chunkSize - 1,
                                 chunkOrigin: SIMD3<UInt32>(0, 0, 0),
                                 maxVolumeToRemove: maxVolume,
                                 voxelSize: voxelSize,
                                 isoLevel: 0.0,
                                 origin: origin,
                                 padding: 0)
        memcpy(voxelParamsBuffer.contents(), &params, MemoryLayout<VoxelParams>.stride)

        var edit = VoxelEdit(type: .sphere,
                             active: 0,
                             radius: 0,
                             padding0: 0,
                             center: SIMD3<Float>(0, 0, 0),
                             padding1: 0,
                             halfSize: SIMD3<Float>(0, 0, 0),
                             padding2: 0,
                             rayOrigin: SIMD3<Float>(0, 0, 0),
                             padding3: 0,
                             rayDirection: SIMD3<Float>(0, 0, 0),
                             useRaycast: 0,
                             performCarve: 0)
        memcpy(self.editBuffer.contents(), &edit, MemoryLayout<VoxelEdit>.stride)

        computeGlobalTable.setAddress(voxelDensitiesBuffer.gpuAddress, index: BufferIndex.voxelDensities.rawValue)
        computeGlobalTable.setAddress(voxelParamsBuffer.gpuAddress, index: BufferIndex.voxelParams.rawValue)
        computeGlobalTable.setAddress(self.editBuffer.gpuAddress, index: BufferIndex.voxelEdit.rawValue)
        
        // Rebuild CC buffers for new resolution
        ccLabelsBuffer = device.makeBuffer(length: voxelCount * MemoryLayout<UInt32>.stride, options: .storageModeShared)
        ccLabelsPrevBuffer = device.makeBuffer(length: voxelCount * MemoryLayout<UInt32>.stride, options: .storageModeShared)
        ccChangedBuffer = device.makeBuffer(length: MemoryLayout<UInt32>.stride, options: .storageModeShared)
        ccCountsBuffer = device.makeBuffer(length: voxelCount * MemoryLayout<UInt32>.stride, options: .storageModeShared)
        let ccResultLength = (Int(CC_MAX_REMOVAL_COUNT) * 2 + 2) * MemoryLayout<UInt32>.stride
        ccResultBuffer = device.makeBuffer(length: ccResultLength, options: .storageModeShared)
        
        // Rebuild CC Argument Table
        let ccArgTableDesc = MTL4ArgumentTableDescriptor()
        ccArgTableDesc.maxBufferBindCount = 12
        ccTable = try! device.makeArgumentTable(descriptor: ccArgTableDesc)
        if let ccTable = ccTable {
            ccTable.setAddress(voxelParamsBuffer.gpuAddress, index: BufferIndex.voxelParams.rawValue)
            ccTable.setAddress(voxelDensitiesBuffer.gpuAddress, index: BufferIndex.voxelDensities.rawValue)
            if let labelsBuffer = ccLabelsBuffer {
                ccTable.setAddress(labelsBuffer.gpuAddress, index: BufferIndex.ccLabels.rawValue)
            }
            if let labelsPrevBuffer = ccLabelsPrevBuffer {
                ccTable.setAddress(labelsPrevBuffer.gpuAddress, index: BufferIndex.ccLabelsPrev.rawValue)
            }
            if let changedBuffer = ccChangedBuffer {
                ccTable.setAddress(changedBuffer.gpuAddress, index: BufferIndex.ccChanged.rawValue)
            }
            if let countsBuffer = ccCountsBuffer {
                ccTable.setAddress(countsBuffer.gpuAddress, index: BufferIndex.ccCounts.rawValue)
            }
            if let resultBuffer = ccResultBuffer {
                ccTable.setAddress(resultBuffer.gpuAddress, index: BufferIndex.ccResult.rawValue)
            }
        }

        buildChunks()
        markAllChunksDirty()

        let residencySetDesc = MTLResidencySetDescriptor()
        residencySetDesc.initialCapacity = 16
        let residencySet = try! self.device.makeResidencySet(descriptor: residencySetDesc)
        var allocations: [any MTLAllocation] = [
            dynamicUniformBuffer,
            voxelParamsBuffer,
            voxelDensitiesBuffer,
            self.editBuffer
        ]
        for slot in meshSlots {
            allocations.append(slot.vertexBuffer)
            allocations.append(slot.counterBuffer)
            allocations.append(slot.indirectArgsBuffer)
            allocations.append(slot.paramsBuffer)
        }
        if let earthTexture {
            allocations.append(earthTexture)
        }
        if let earthNormalTexture {
            allocations.append(earthNormalTexture)
        }
        if let earthSpecularTexture {
            allocations.append(earthSpecularTexture)
        }
        if let lavaColorTexture {
            allocations.append(lavaColorTexture)
        }
        if let lavaNormalTexture {
            allocations.append(lavaNormalTexture)
        }
        if let lavaEmissionTexture {
            allocations.append(lavaEmissionTexture)
        }
        if let rockColorTexture {
            allocations.append(rockColorTexture)
        }
        if let rockNormalTexture {
            allocations.append(rockNormalTexture)
        }
        if let rockRoughnessTexture {
            allocations.append(rockRoughnessTexture)
        }
        if let cloudTexture {
            allocations.append(cloudTexture)
        }
        // Add CC buffers to residency set
        if let ccLabelsBuffer { allocations.append(ccLabelsBuffer) }
        if let ccLabelsPrevBuffer { allocations.append(ccLabelsPrevBuffer) }
        if let ccChangedBuffer { allocations.append(ccChangedBuffer) }
        if let ccCountsBuffer { allocations.append(ccCountsBuffer) }
        if let ccResultBuffer { allocations.append(ccResultBuffer) }
        residencySet.addAllocations(allocations)
        residencySet.commit()
        commandQueue.addResidencySet(residencySet)
        commandQueueResidencySet = residencySet
    }
#endif
}

// Generic matrix math utility functions
func matrix4x4_rotation(radians: Float, axis: SIMD3<Float>) -> matrix_float4x4 {
    let unitAxis = normalize(axis)
    let ct = cosf(radians)
    let st = sinf(radians)
    let ci = 1 - ct
    let x = unitAxis.x, y = unitAxis.y, z = unitAxis.z
    return matrix_float4x4.init(columns:(vector_float4(    ct + x * x * ci, y * x * ci + z * st, z * x * ci - y * st, 0),
                                         vector_float4(x * y * ci - z * st,     ct + y * y * ci, z * y * ci + x * st, 0),
                                         vector_float4(x * z * ci + y * st, y * z * ci - x * st,     ct + z * z * ci, 0),
                                         vector_float4(                  0,                   0,                   0, 1)))
}

func matrix4x4_translation(_ translationX: Float, _ translationY: Float, _ translationZ: Float) -> matrix_float4x4 {
    return matrix_float4x4.init(columns:(vector_float4(1, 0, 0, 0),
                                         vector_float4(0, 1, 0, 0),
                                         vector_float4(0, 0, 1, 0),
                                         vector_float4(translationX, translationY, translationZ, 1)))
}

func matrix4x4_scale(_ sx: Float, _ sy: Float, _ sz: Float) -> matrix_float4x4 {
    return matrix_float4x4.init(columns:(vector_float4(sx, 0, 0, 0),
                                         vector_float4(0, sy, 0, 0),
                                         vector_float4(0, 0, sz, 0),
                                         vector_float4(0, 0, 0, 1)))
}

func matrix_look_at(eye: SIMD3<Float>, center: SIMD3<Float>, up: SIMD3<Float>) -> matrix_float4x4 {
    let z = normalize(eye - center)
    let x = normalize(cross(up, z))
    let y = cross(z, x)
    let translate = SIMD3<Float>(-dot(x, eye), -dot(y, eye), -dot(z, eye))
    return matrix_float4x4(columns: (
        SIMD4<Float>(x.x, y.x, z.x, 0),
        SIMD4<Float>(x.y, y.y, z.y, 0),
        SIMD4<Float>(x.z, y.z, z.z, 0),
        SIMD4<Float>(translate.x, translate.y, translate.z, 1)
    ))
}

func matrix_perspective_right_hand(fovyRadians fovy: Float, aspectRatio: Float, nearZ: Float, farZ: Float) -> matrix_float4x4 {
    let ys = 1 / tanf(fovy * 0.5)
    let xs = ys / aspectRatio
    let zs = farZ / (nearZ - farZ)
    return matrix_float4x4.init(columns:(vector_float4(xs,  0, 0,   0),
                                         vector_float4( 0, ys, 0,   0),
                                         vector_float4( 0,  0, zs, -1),
                                         vector_float4( 0,  0, zs * nearZ, 0)))
}

func radians_from_degrees(_ degrees: Float) -> Float {
    return (degrees / 180) * .pi
}
