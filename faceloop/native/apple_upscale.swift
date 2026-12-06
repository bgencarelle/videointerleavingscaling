// Apple's own upscalers for faceloop, as a helper process (faceloop/apple.py):
//
//   vt-fast   VideoToolbox low-latency super resolution (macOS 26): Apple's
//             real-time ML upscaler, VTLowLatencySuperResolutionScaler
//   vt-best   VideoToolbox super resolution (macOS 26), for still images:
//             VTSuperResolutionScaler; macOS may download its model first
//   metalfx   MetalFX spatial upscaling (macOS 13), on the GPU: an
//             edge-adaptive upscaler made for games, not AI
//
// faceloop-apple METHOD IN_W IN_H OUT_W OUT_H
// Prints "ok <details>" or "error <reason>" on its first line, then reads
// frames from stdin (IN_W*IN_H*4 bytes, 8-bit BGRA, rows packed) and writes
// each upscaled frame to stdout (OUT_W*OUT_H*4 bytes, BGRA) until stdin
// closes. Progress (a model download) goes to stderr.
import CoreMedia
import CoreVideo
import Foundation
import Metal
import MetalFX
import VideoToolbox

func reply(_ line: String) {
    FileHandle.standardOutput.write((line + "\n").data(using: .utf8)!)
}

func fail(_ why: String) -> Never {
    reply("error " + why.replacingOccurrences(of: "\n", with: " "))
    exit(1)
}

func say(_ line: String) {
    FileHandle.standardError.write((line + "\n").data(using: .utf8)!)
}

/// Exactly n bytes from stdin, or nil at its end.
func readFrame(_ n: Int) -> Data? {
    var got = Data()
    while got.count < n {
        let part = FileHandle.standardInput.readData(ofLength: n - got.count)
        if part.isEmpty { return nil }
        got.append(part)
    }
    return got
}

func fourCC(_ f: OSType) -> String {
    let b = [24, 16, 8, 0].map { UInt8((f >> UInt32($0)) & 0xff) }
    return String(bytes: b, encoding: .ascii) ?? "\(f)"
}

let args = CommandLine.arguments
guard args.count == 6, let iw = Int(args[2]), let ih = Int(args[3]), let ow = Int(args[4]), let oh = Int(args[5]),
      iw > 0, ih > 0, ow >= iw, oh >= ih else {
    fail("usage: faceloop-apple vt-fast|vt-best|metalfx IN_W IN_H OUT_W OUT_H (output no smaller than input)")
}
let method = args[1]

// ------------------------------------------------------------ VideoToolbox

func bgraBuffer(_ w: Int, _ h: Int) -> CVPixelBuffer {
    var pb: CVPixelBuffer?
    let attrs: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
                                kCVPixelBufferMetalCompatibilityKey as String: true]
    let r = CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb)
    guard r == kCVReturnSuccess, let b = pb else { fail("couldn't make a \(w)x\(h) pixel buffer (\(r))") }
    return b
}

func pooled(_ attrs: [String: Any], _ what: String) -> CVPixelBuffer {
    var pool: CVPixelBufferPool?
    guard CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, attrs as CFDictionary, &pool) == kCVReturnSuccess,
          let p = pool else { fail("couldn't make the \(what) buffers VideoToolbox asks for") }
    var pb: CVPixelBuffer?
    guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, p, &pb) == kCVReturnSuccess, let b = pb else {
        fail("couldn't make a \(what) buffer")
    }
    return b
}

func fill(_ pb: CVPixelBuffer, _ data: Data, _ w: Int, _ h: Int) {
    CVPixelBufferLockBaseAddress(pb, [])
    let dst = CVPixelBufferGetBaseAddress(pb)!
    let stride = CVPixelBufferGetBytesPerRow(pb)
    data.withUnsafeBytes { src in
        for y in 0..<h {
            memcpy(dst + y * stride, src.baseAddress! + y * w * 4, w * 4)
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, [])
}

func bytes(_ pb: CVPixelBuffer, _ w: Int, _ h: Int) -> Data {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    let src = CVPixelBufferGetBaseAddress(pb)!
    let stride = CVPixelBufferGetBytesPerRow(pb)
    var d = Data(count: w * h * 4)
    d.withUnsafeMutableBytes { dst in
        for y in 0..<h {
            memcpy(dst.baseAddress! + y * w * 4, src + y * stride, w * 4)
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, .readOnly)
    return d
}

@available(macOS 26.0, *)
@MainActor
func runVideoToolbox() async {
    guard ow % iw == 0, oh % ih == 0, ow / iw == oh / ih else {
        fail("VideoToolbox scales by a whole factor: \(iw)x\(ih) can't become \(ow)x\(oh)")
    }
    let scale = ow / iw
    let processor = VTFrameProcessor()
    let source: CVPixelBuffer
    let dest: CVPixelBuffer
    if method == "vt-fast" {
        guard VTLowLatencySuperResolutionScalerConfiguration.isSupported else {
            fail("this Mac doesn't support VideoToolbox's low-latency super resolution")
        }
        let factors = VTLowLatencySuperResolutionScalerConfiguration.supportedScaleFactors(frameWidth: iw, frameHeight: ih)
        guard factors.contains(Float(scale)) else {
            fail("VideoToolbox's low-latency super resolution can't do x\(scale) from \(iw)x\(ih); it offers "
                 + (factors.isEmpty ? "nothing at that size" : factors.map { "x\($0)" }.joined(separator: ", ")))
        }
        let made: VTLowLatencySuperResolutionScalerConfiguration? =
            VTLowLatencySuperResolutionScalerConfiguration(frameWidth: iw, frameHeight: ih, scaleFactor: Float(scale))
        guard let cfg = made else { fail("VideoToolbox refused \(iw)x\(ih) at x\(scale)") }
        do { try processor.startSession(configuration: cfg) } catch { fail("VideoToolbox couldn't start: \(error)") }
        source = pooled(cfg.sourcePixelBufferAttributes, "source")
        dest = pooled(cfg.destinationPixelBufferAttributes, "output")
    } else {
        guard VTSuperResolutionScalerConfiguration.isSupported else {
            fail("this Mac doesn't support VideoToolbox's super resolution")
        }
        let factors = VTSuperResolutionScalerConfiguration.supportedScaleFactors
        guard factors.contains(scale) else {
            fail("VideoToolbox's super resolution can't do x\(scale); it offers "
                 + factors.map { "x\($0)" }.joined(separator: ", "))
        }
        let made: VTSuperResolutionScalerConfiguration? = VTSuperResolutionScalerConfiguration(
            frameWidth: iw, frameHeight: ih, scaleFactor: scale, inputType: .image, usePrecomputedFlow: false,
            qualityPrioritization: .normal, revision: VTSuperResolutionScalerConfiguration.defaultRevision)
        guard let cfg = made else { fail("VideoToolbox refused \(iw)x\(ih) at x\(scale) (images go up to 1920 high)") }
        if cfg.configurationModelStatus == .downloadRequired {
            say("VideoToolbox: downloading Apple's super-resolution model (once) …")
            let done = DispatchSemaphore(value: 0)
            var failed: (any Error)?
            cfg.downloadConfigurationModel { err in
                failed = err
                done.signal()
            }
            while done.wait(timeout: .now() + 5) == .timedOut {
                say("VideoToolbox: model \(Int(cfg.configurationModelPercentageAvailable * 100))% downloaded")
            }
            if let e = failed { fail("couldn't download Apple's super-resolution model: \(e)") }
        }
        guard cfg.configurationModelStatus == .ready else {
            fail("Apple's super-resolution model isn't ready (\(cfg.configurationModelStatus))")
        }
        do { try processor.startSession(configuration: cfg) } catch { fail("VideoToolbox couldn't start: \(error)") }
        source = pooled(cfg.sourcePixelBufferAttributes, "source")
        dest = pooled(cfg.destinationPixelBufferAttributes, "output")
    }
    var xfer: VTPixelTransferSession?
    guard VTPixelTransferSessionCreate(allocator: nil, pixelTransferSessionOut: &xfer) == noErr, let move = xfer else {
        fail("couldn't make a VideoToolbox pixel transfer")
    }
    let inBGRA = bgraBuffer(iw, ih)
    let outBGRA = bgraBuffer(ow, oh)
    reply("ok \(method) x\(scale), frames in \(fourCC(CVPixelBufferGetPixelFormatType(source)))")
    var n: Int64 = 0
    while let frame = readFrame(iw * ih * 4) {
        fill(inBGRA, frame, iw, ih)
        guard VTPixelTransferSessionTransferImage(move, from: inBGRA, to: source) == noErr else {
            fail("couldn't convert a frame for VideoToolbox")
        }
        let t = CMTime(value: n, timescale: 30)
        n += 1
        let src: VTFrameProcessorFrame? = VTFrameProcessorFrame(buffer: source, presentationTimeStamp: t)
        let dst: VTFrameProcessorFrame? = VTFrameProcessorFrame(buffer: dest, presentationTimeStamp: t)
        guard let s = src, let d = dst else { fail("couldn't wrap a frame for VideoToolbox") }
        do {
            if method == "vt-fast" {
                let p: VTLowLatencySuperResolutionScalerParameters? =
                    VTLowLatencySuperResolutionScalerParameters(sourceFrame: s, destinationFrame: d)
                guard let params = p else { fail("VideoToolbox refused the frame") }
                try await processor.process(parameters: params)
            } else {
                let p: VTSuperResolutionScalerParameters? = VTSuperResolutionScalerParameters(
                    sourceFrame: s, previousFrame: nil, previousOutputFrame: nil, opticalFlow: nil,
                    submissionMode: .random, destinationFrame: d)
                guard let params = p else { fail("VideoToolbox refused the frame") }
                try await processor.process(parameters: params)
            }
        } catch {
            fail("VideoToolbox failed on a frame: \(error)")
        }
        guard VTPixelTransferSessionTransferImage(move, from: dest, to: outBGRA) == noErr else {
            fail("couldn't convert VideoToolbox's output")
        }
        FileHandle.standardOutput.write(bytes(outBGRA, ow, oh))
    }
    processor.endSession()
}

// ------------------------------------------------------------ MetalFX

@available(macOS 13.0, *)
@MainActor
func runMetalFX() {
    guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fail("no Metal GPU") }
    guard MTLFXSpatialScalerDescriptor.supportsDevice(dev) else { fail("this GPU doesn't support MetalFX") }
    let desc = MTLFXSpatialScalerDescriptor()
    desc.inputWidth = iw
    desc.inputHeight = ih
    desc.outputWidth = ow
    desc.outputHeight = oh
    desc.colorTextureFormat = .bgra8Unorm   // the frames' own (gamma-encoded) values
    desc.outputTextureFormat = .bgra8Unorm
    desc.colorProcessingMode = .perceptual  // as they are: gamma-encoded
    guard let scaler = desc.makeSpatialScaler(device: dev) else { fail("MetalFX refused \(iw)x\(ih) to \(ow)x\(oh)") }
    func texture(_ w: Int, _ h: Int, _ usage: MTLTextureUsage, _ storage: MTLStorageMode) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
        d.usage = usage
        d.storageMode = storage
        guard let t = dev.makeTexture(descriptor: d) else { fail("couldn't make a \(w)x\(h) texture") }
        return t
    }
    let input = texture(iw, ih, scaler.colorTextureUsage, .shared)
    let output = texture(ow, oh, scaler.outputTextureUsage, .private)   // MetalFX writes to private textures
    let readback = texture(ow, oh, .shaderRead, .shared)
    reply("ok metalfx \(iw)x\(ih) to \(ow)x\(oh)")
    var result = Data(count: ow * oh * 4)
    while let frame = readFrame(iw * ih * 4) {
        frame.withUnsafeBytes { src in
            input.replace(region: MTLRegionMake2D(0, 0, iw, ih), mipmapLevel: 0, withBytes: src.baseAddress!,
                          bytesPerRow: iw * 4)
        }
        scaler.colorTexture = input
        scaler.inputContentWidth = iw
        scaler.inputContentHeight = ih
        scaler.outputTexture = output
        guard let cb = queue.makeCommandBuffer() else { fail("no Metal command buffer") }
        scaler.encode(commandBuffer: cb)
        guard let blit = cb.makeBlitCommandEncoder() else { fail("no Metal blit encoder") }
        blit.copy(from: output, to: readback)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { fail("MetalFX failed on a frame: \(e)") }
        result.withUnsafeMutableBytes { dst in
            readback.getBytes(dst.baseAddress!, bytesPerRow: ow * 4, from: MTLRegionMake2D(0, 0, ow, oh),
                              mipmapLevel: 0)
        }
        FileHandle.standardOutput.write(result)
    }
}

// ------------------------------------------------------------ main

switch method {
case "vt-fast", "vt-best":
    if #available(macOS 26.0, *) {
        await runVideoToolbox()
    } else {
        fail("VideoToolbox's super resolution needs macOS 26 or later")
    }
case "metalfx":
    if #available(macOS 13.0, *) {
        runMetalFX()
    } else {
        fail("MetalFX needs macOS 13 or later")
    }
default:
    fail("unknown method \(method): vt-fast, vt-best or metalfx")
}
