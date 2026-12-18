import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import simd
import MLX
import Hy3DMLX

/// Build DiT / VAE / DINOv2 from a checkpoint directory. Loads at fp32 by default (the parity
/// fixtures are fp32); the scale_factor audit fix flows through ShapeGenerator.
func loadShapeModels(_ wURL: URL, dtype: DType = .float32) throws -> (DiT, VAE, DINOv2) {
    let g = try ShapeGenerator(weightsURL: wURL, dtype: dtype)
    return (g.dit, g.vae, try g.dino())
}

// MARK: - hy3d shape

/// Exit codes (stable, for agents): 0 ok · 1 generation failed · 2 bad arguments ·
/// 3 weights missing · 4 input unreadable / sheet needs an order · 5 insufficient memory /
/// memory pressure · 130 cancelled (SIGINT/SIGTERM).
enum ExitCode: Int32 { case ok = 0, failed = 1, usage = 2, weights = 3, input = 4, memory = 5, cancelled = 130 }

struct ShapeCLIError: Error {
    let code: String
    let exit: ExitCode
    let message: String
}

/// Human or NDJSON (one JSON object per line on stdout) reporting.
struct Reporter {
    let json: Bool

    func emit(_ obj: [String: Any]) {
        guard json else { return }
        if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
           let s = String(data: data, encoding: .utf8) {
            print(s)
        } else {
            print(Self.minimalJSON(obj))
        }
    }
    /// Fallback for values JSONSerialization rejects (e.g. a non-finite stat): never drop an event.
    private static func minimalJSON(_ obj: [String: Any]) -> String {
        func esc(_ s: String) -> String {
            var out = ""
            for ch in s.unicodeScalars {
                switch ch {
                case "\"": out += "\\\""
                case "\\": out += "\\\\"
                case "\n": out += "\\n"
                case "\r": out += "\\r"
                case "\t": out += "\\t"
                default:
                    if ch.value < 0x20 { out += String(format: "\\u%04x", ch.value) }
                    else { out.unicodeScalars.append(ch) }
                }
            }
            return out
        }
        var fields: [String] = []
        let event = (obj["event"] as? String) ?? "info"
        fields.append("\"event\":\"\(esc(event))\"")
        for key in ["code", "message", "output", "format"] {
            if let s = obj[key] as? String { fields.append("\"\(key)\":\"\(esc(s))\"") }
        }
        for key in ["vertices", "faces"] {
            if let n = obj[key] as? Int { fields.append("\"\(key)\":\(n)") }
        }
        return "{" + fields.joined(separator: ",") + "}"
    }
    func info(_ message: String, _ extra: [String: Any] = [:]) {
        if json { emit(["event": "info", "message": message].merging(extra) { _, new in new }) }
        else { print(message) }
    }
    func progress(_ stage: String, _ fraction: Float) {
        if json { emit(["event": "progress", "stage": stage, "fraction": Double(fraction)]) }
        else { print(String(format: "  [%3.0f%%] %@", fraction * 100, stage)) }
    }
    func fail(_ e: ShapeCLIError) -> Never {
        if json { emit(["event": "error", "code": e.code, "message": e.message]) }
        FileHandle.standardError.write("error: \(e.message)\n".data(using: .utf8)!)
        exit(e.exit.rawValue)
    }
}

/// Cooperative cancel flag shared with SIGINT/SIGTERM and the memory-pressure watcher.
final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var _reason: String?
    private var signalHits = 0
    var reason: String? { lock.lock(); defer { lock.unlock() }; return _reason }
    var isSet: Bool { reason != nil }
    @discardableResult
    func set(_ r: String) -> Bool {
        lock.lock(); defer { lock.unlock() }
        if _reason != nil { return false }
        _reason = r
        return true
    }
    /// Returns true when this is the second signal and the process should exit immediately.
    func noteSignal(_ r: String) -> Bool {
        lock.lock(); defer { lock.unlock() }
        signalHits += 1
        if _reason == nil { _reason = r }
        return signalHits >= 2
    }
}

nonisolated(unsafe) private var signalSources: [DispatchSourceSignal] = []

func installCancelHandlers(_ flag: CancelFlag, json: Bool = false) {
    for sig in [SIGINT, SIGTERM] {
        signal(sig, SIG_IGN)
        let src = DispatchSource.makeSignalSource(signal: sig, queue: .global())
        src.setEventHandler {
            let reason = sig == SIGINT ? "interrupted" : "terminated"
            if flag.noteSignal(reason) {
                if json {
                    FileHandle.standardOutput.write("{\"event\":\"cancelled\",\"reason\":\"\(reason)\"}\n".data(using: .utf8)!)
                }
                FileHandle.standardError.write("cancelled (\(reason))\n".data(using: .utf8)!)
                exit(ExitCode.cancelled.rawValue)
            }
        }
        src.resume()
        signalSources.append(src)
    }
}

let shapeFlagNames: Set<String> = [
    "o", "output", "format", "weights", "model", "front", "left", "back", "right", "views",
    "sheet", "layout", "order", "save-views", "no-ocr", "steps", "guidance", "octree",
    "resolution", "quantize", "seed", "low-memory", "no-auto-low-memory", "json",
]
let splitSheetFlagNames: Set<String> = ["o", "output", "layout", "order", "no-ocr", "json"]
private let knownModelNames: Set<String> = [
    "small", "mini", "shape-small", "large", "turbo", "shape-large",
    "mv", "multiview", "multi-view", "mv-turbo", "shape-mv",
    "mv-fast", "shape-mv-fast", "mv-std", "mv-standard", "shape-mv-std",
]

func throwIfCancelled(_ cancel: CancelFlag, rep: Reporter) throws {
    guard let reason = cancel.reason else { return }
    if reason == "memory_pressure" {
        throw ShapeCLIError(code: "memory_pressure", exit: .memory,
                            message: "cancelled under critical memory pressure; retry with --low-memory or --quantize 8, or close other apps")
    }
    rep.emit(["event": "cancelled", "reason": reason])
    FileHandle.standardError.write("cancelled (\(reason))\n".data(using: .utf8)!)
    exit(ExitCode.cancelled.rawValue)
}

/// Report a CancellationError: memory pressure maps to its own error, otherwise cancelled + exit 130.
func failCancelled(_ cancel: CancelFlag, rep: Reporter) -> Never {
    do { try throwIfCancelled(cancel, rep: rep) }
    catch let e as ShapeCLIError { rep.fail(e) }
    catch { /* unreachable */ }
    rep.emit(["event": "cancelled", "reason": cancel.reason ?? "interrupted"])
    FileHandle.standardError.write("cancelled\n".data(using: .utf8)!)
    exit(ExitCode.cancelled.rawValue)
}

/// `--model small|large|mv` → installed Modelr slot directory. Search order: $HY3D_MODELS_DIR,
/// the Modelr development build's data dir, then the release app's.
func resolveModelSlot(_ name: String) -> (slug: String, dir: URL?) {
    let slug: String
    switch name.lowercased() {
    case "small", "mini", "shape-small": slug = "shape-small"
    case "large", "turbo", "shape-large": slug = "shape-large"
    case "mv", "multiview", "multi-view", "mv-turbo", "shape-mv": slug = "shape-mv"
    case "mv-fast", "shape-mv-fast": slug = "shape-mv-fast"
    case "mv-std", "mv-standard", "shape-mv-std": slug = "shape-mv-std"
    default: slug = name
    }
    var roots: [URL] = []
    if let env = ProcessInfo.processInfo.environment["HY3D_MODELS_DIR"] { roots.append(URL(fileURLWithPath: env)) }
    let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
    roots.append(support.appendingPathComponent("Modelr-Dev/models"))
    roots.append(support.appendingPathComponent("Modelr/models"))
    for r in roots {
        let d = r.appendingPathComponent(slug)
        if FileManager.default.fileExists(atPath: d.appendingPathComponent("model.fp16.safetensors").path) { return (slug, d) }
    }
    return (slug, nil)
}

struct ShapeInputs {
    var views: [ViewImage] = []
    var single: CGImage?
    var sheetInfo: [String: Any]?
}

/// Collect the conditioning input: one positional image, per-view flags, `--views a=..,b=..`,
/// or `--sheet` (split by layout + OCR or explicit `--order`).
func collectShapeInputs(_ args: Args, rep: Reporter, cancel: CancelFlag) throws -> ShapeInputs {
    var inputs = ShapeInputs()
    func load(_ path: String, _ what: String) throws -> CGImage {
        guard let cg = loadCGImage(path) else {
            throw ShapeCLIError(code: "image_unreadable", exit: .input, message: "cannot read \(what) image \(path)")
        }
        return cg
    }
    var pairs: [(ViewSlot, String)] = []
    for slot in ViewSlot.allCases { if let p = args.str(slot.name) { pairs.append((slot, p)) } }
    if let list = args.str("views") {
        for item in list.split(separator: ",") {
            let kv = item.split(separator: "=", maxSplits: 1).map(String.init)
            guard kv.count == 2, let slot = ViewSlot(name: kv[0]) else {
                throw ShapeCLIError(code: "invalid_arguments", exit: .usage,
                                    message: "--views expects view=path pairs, e.g. front=a.png,back=b.png")
            }
            pairs.append((slot, kv[1]))
        }
    }
    let slots = pairs.map(\.0)
    if Set(slots).count != slots.count {
        throw ShapeCLIError(code: "invalid_arguments", exit: .usage, message: "a view was given more than once")
    }
    for (slot, path) in pairs { inputs.views.append(ViewImage(slot: slot, image: try load(path, slot.name))) }

    if let sheetPath = args.str("sheet") {
        guard inputs.views.isEmpty else {
            throw ShapeCLIError(code: "invalid_arguments", exit: .usage, message: "use either --sheet or per-view images, not both")
        }
        let sheet = try load(sheetPath, "sheet")
        var layout: SheetLayout?
        if let l = args.str("layout"), l != "auto" {
            guard let parsed = SheetLayout(rawValue: l) else {
                throw ShapeCLIError(code: "invalid_arguments", exit: .usage, message: "--layout must be auto, 2x2, 1x4 or 4x1")
            }
            layout = parsed
        }
        var order: [ViewSlot?]?
        if let o = args.str("order"), o != "auto" {
            do { order = try ImageSheet.parseOrder(o) } catch {
                throw ShapeCLIError(code: "invalid_arguments", exit: .usage, message: error.localizedDescription)
            }
        }
        let split: SheetSplit
        do {
            split = try ImageSheet.split(image: sheet, layout: layout, order: order, ocr: !args.flag("no-ocr"),
                                         isCancelled: { cancel.isSet })
        } catch let e as SheetError {
            throw ShapeCLIError(code: { if case .orderNeeded = e { return "sheet_order_needed" }; return "sheet_split_failed" }(),
                                exit: .input, message: e.localizedDescription)
        }
        for w in split.warnings { rep.info(w) }
        inputs.views = split.views
        inputs.sheetInfo = [
            "layout": split.layout.rawValue,
            "cells": split.cells.map { c -> [String: Any] in
                ["index": c.index, "rect": [c.rect.minX, c.rect.minY, c.rect.width, c.rect.height],
                 "ocr": c.detectedSlot?.name ?? NSNull()]
            },
            "views": split.views.map(\.slot.name),
        ]
        if let dir = args.str("save-views") { try saveViews(split.views, to: dir, rep: rep) }
    } else if let dir = args.str("save-views"), !inputs.views.isEmpty {
        try saveViews(inputs.views, to: dir, rep: rep)
    }

    if let p = args.positional.first {
        let cg = try load(p, "input")
        if inputs.views.isEmpty { inputs.single = cg }
        else if !inputs.views.contains(where: { $0.slot == .front }) { inputs.views.append(ViewImage(slot: .front, image: cg)) }
        else { throw ShapeCLIError(code: "invalid_arguments", exit: .usage, message: "positional image and --front both given") }
    }
    if inputs.single == nil && inputs.views.isEmpty {
        throw ShapeCLIError(code: "invalid_arguments", exit: .usage,
                            message: "no input: pass <image>, --front/--left/--back/--right, --views, or --sheet")
    }
    return inputs
}

func saveViews(_ views: [ViewImage], to dir: String, rep: Reporter) throws {
    let d = URL(fileURLWithPath: dir, isDirectory: true)
    do { try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true) }
    catch {
        throw ShapeCLIError(code: "write_failed", exit: .failed,
                            message: "couldn't create \(dir): \(error.localizedDescription)")
    }
    for v in views {
        let url = d.appendingPathComponent("\(v.slot.name).png")
        guard let dst = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw ShapeCLIError(code: "write_failed", exit: .failed, message: "couldn't create \(url.path)")
        }
        CGImageDestinationAddImage(dst, v.image, nil)
        guard CGImageDestinationFinalize(dst) else {
            throw ShapeCLIError(code: "write_failed", exit: .failed, message: "couldn't write \(url.path)")
        }
        rep.info("saved \(v.slot.name) view", ["event": "view_saved", "view": v.slot.name, "path": url.path])
    }
}

func cmdShape(_ args: Args) throws {
    let rep = Reporter(json: args.flag("json"))
    let cancel = CancelFlag()
    installCancelHandlers(cancel, json: rep.json)
    do { try runShape(args, rep: rep, cancel: cancel) }
    catch let e as ShapeCLIError { rep.fail(e) }
    catch is CancellationError { failCancelled(cancel, rep: rep) }
    catch let e as ShapeCheckpointError {
        rep.fail(ShapeCLIError(code: "model_load_failed", exit: .weights, message: e.localizedDescription))
    }
    catch { rep.fail(ShapeCLIError(code: "generation_failed", exit: .failed, message: error.localizedDescription)) }
}

private func runShape(_ args: Args, rep: Reporter, cancel: CancelFlag) throws {
    try rejectUnknownFlags(args, allowed: shapeFlagNames)
    guard let out = args.str("o", "output") else {
        throw ShapeCLIError(code: "invalid_arguments", exit: .usage, message: "shape: missing -o <out.glb|obj|stl|ply>")
    }
    let outURL = URL(fileURLWithPath: out)
    let format = (args.str("format") ?? outURL.pathExtension).lowercased()
    guard ["glb", "obj", "stl", "ply"].contains(format) else {
        throw ShapeCLIError(code: "invalid_arguments", exit: .usage, message: "unsupported output format '\(format)' (glb, obj, stl, ply)")
    }
    if let l = args.str("layout"), l != "auto", SheetLayout(rawValue: l) == nil {
        throw usageError("--layout must be auto, 2x2, 1x4 or 4x1")
    }

    // Validate every numeric flag before doing any work.
    let seed = try args.validatedSeed()
    let stepsArg = try args.validatedSteps()
    let resolution = try args.validatedOctree()
    let guidance = try args.validatedGuidance()
    let quantize = try args.validatedQuantize()

    // weights: --weights <dir|file> or --model small|large|mv
    var wURL: URL?
    var modelName = "custom"
    let modelArg = args.str("model")?.lowercased()
    if let m = modelArg, m != "auto", !knownModelNames.contains(m) {
        throw usageError("unknown --model '\(args.str("model") ?? m)' (use small, large, mv, mv-fast, mv-std or auto)")
    }
    if let w = args.str("weights") {
        wURL = resolveShapeWeights(w)
        if wURL == nil { throw ShapeCLIError(code: "weights_missing", exit: .weights, message: "no .safetensors checkpoint under \(w)") }
    } else if let m = modelArg, m != "auto" {
        let (slug, dir) = resolveModelSlot(m)
        modelName = slug
        guard let dir else {
            throw ShapeCLIError(code: "weights_missing", exit: .weights,
                                message: "model '\(slug)' is not installed. Install it in Modelr (Settings → Models) or pass --weights <dir>")
        }
        wURL = dir.appendingPathComponent("model.fp16.safetensors")
    }

    let inputs = try collectShapeInputs(args, rep: rep, cancel: cancel)
    try throwIfCancelled(cancel, rep: rep)
    let multi = !inputs.views.isEmpty
    if wURL == nil {                                    // --model auto: mv for views, else large → small → mv
        let order = multi ? ["mv"] : ["large", "small", "mv"]
        for m in order { let (slug, dir) = resolveModelSlot(m); if let dir { wURL = dir.appendingPathComponent("model.fp16.safetensors"); modelName = slug; break } }
        guard wURL != nil else {
            throw ShapeCLIError(code: "weights_missing", exit: .weights,
                                message: multi ? "multi-view input needs the shape-mv model (Hunyuan3D-2mv turbo); install it in Modelr or pass --weights"
                                               : "no shape model installed; install one in Modelr or pass --weights")
        }
    }
    let weights = wURL!
    let isMV = ShapeGenerator.isMultiViewCheckpoint(weights)
    let cfg = ShapeGenerator.checkpointUsesCFG(weights)
    if multi && !isMV {
        throw ShapeCLIError(code: "model_incompatible", exit: .usage,
                            message: "\(weights.deletingLastPathComponent().lastPathComponent) is a single-view checkpoint; multi-view input needs --model mv")
    }

    let viewCount = multi ? inputs.views.count : 1
    let ckptBytes = (try? FileManager.default.attributesOfItem(atPath: weights.path)[.size] as? UInt64) ?? 5_000_000_000
    var lowMemory = args.flag("low-memory")
    let need = MemoryBudget.estimateShapeRunBytes(checkpointBytes: ckptBytes, quantize: quantize, views: viewCount, lowMemory: lowMemory, cfg: cfg, resolution: resolution)
    let avail = MemoryBudget.availableBytes()
    if !lowMemory && need > avail && !args.flag("no-auto-low-memory") {
        lowMemory = true
        rep.info("available memory \(MemoryBudget.gb(avail)) < estimated \(MemoryBudget.gb(need)); enabling low-memory mode",
                 ["event": "low_memory_enabled"])
    }
    let needLow = MemoryBudget.estimateShapeRunBytes(checkpointBytes: ckptBytes, quantize: quantize, views: viewCount, lowMemory: true, cfg: cfg, resolution: resolution)
    if needLow > MemoryBudget.physicalBytes {
        throw ShapeCLIError(code: "insufficient_memory", exit: .memory,
                            message: "this run needs ~\(MemoryBudget.gb(needLow)) but the Mac has \(MemoryBudget.gb(MemoryBudget.physicalBytes)); try --quantize 8")
    }

    let watcher = MemoryPressureWatcher(onCritical: { cancel.set("memory_pressure") })

    rep.info("loading \(weights.deletingLastPathComponent().lastPathComponent)",
             ["event": "loading", "model": modelName, "weights": weights.path, "multiview": isMV,
              "quantize": quantize, "low_memory": lowMemory])
    let tLoad = Date()
    let gen: ShapeGenerator
    do {
        gen = try ShapeGenerator(weightsURL: weights, quantize: quantize, lowMemory: lowMemory)
    } catch let e as ShapeCheckpointError {
        throw ShapeCLIError(code: "model_load_failed", exit: .weights, message: e.localizedDescription)
    } catch {
        throw ShapeCLIError(code: "model_load_failed", exit: .weights,
                            message: "couldn't load \(weights.path): \(error.localizedDescription)")
    }
    let loadSeconds = -tLoad.timeIntervalSinceNow
    let steps = stepsArg ?? gen.defaultSteps
    rep.info(String(format: "loaded in %.1fs  steps=%d guidance=%.1f octree=%d seed=%llu views=%@",
                    loadSeconds, steps, guidance, resolution, seed,
                    multi ? inputs.views.sorted { $0.slot < $1.slot }.map(\.slot.name).joined(separator: ",") : "single"),
             ["event": "loaded", "seconds": loadSeconds, "steps": steps,
              "views": multi ? inputs.views.map(\.slot.name) : ["single"]])

    let onProgress: (ShapeGenerator.Progress) -> Void = { p in rep.progress(p.stage, p.fraction) }
    let mesh: Mesh?
    do {
        if multi {
            mesh = try gen.generate(views: inputs.views, steps: steps, guidance: guidance, seed: seed,
                                    resolution: resolution, isCancelled: { cancel.isSet }, onProgress: onProgress)
        } else {
            mesh = gen.generate(image: inputs.single!, steps: steps, guidance: guidance, seed: seed,
                                resolution: resolution, isCancelled: { cancel.isSet }, onProgress: onProgress)
        }
    } catch is CancellationError {
        throw CancellationError()
    } catch {
        throw ShapeCLIError(code: "invalid_input", exit: .input, message: error.localizedDescription)
    }
    _ = watcher
    guard let mesh, !mesh.vertices.isEmpty, !mesh.faces.isEmpty else {
        // A cancel or memory-pressure event that arrives after the mesh exists is ignored: the
        // finished output is written and reported as success.
        try throwIfCancelled(cancel, rep: rep)
        throw ShapeCLIError(code: "generation_failed", exit: .failed, message: "the model produced an empty mesh (check the input images)")
    }
    do { try MeshFiles.write(mesh, to: outURL, format: format) } catch {
        throw ShapeCLIError(code: "write_failed", exit: .failed, message: "couldn't write \(out): \(error.localizedDescription)")
    }
    let st = gen.lastRunStats
    var result: [String: Any] = [
        "event": "result", "output": outURL.path, "format": format, "vertices": mesh.vertices.count,
        "faces": mesh.faces.count, "model": modelName, "multiview": isMV, "steps": steps, "seed": seed,
        "octree": resolution, "quantize": quantize, "low_memory": lowMemory,
        "views": multi ? inputs.views.map(\.slot.name).sorted { ViewSlot(name: $0)! < ViewSlot(name: $1)! } : ["single"],
        "stats": [
            "cond_tokens": st.condTokens, "conditioning_s": st.conditioningSeconds, "denoise_s": st.denoiseSeconds,
            "decode_s": st.decodeSeconds, "mesh_s": st.meshSeconds, "total_s": st.totalSeconds,
            "load_s": loadSeconds,
            "peak_mlx_bytes": st.peakMLXBytes, "footprint_bytes": MemoryBudget.footprintBytes(),
            "memory_pressure_warning": watcher.sawWarning,
        ] as [String: Any],
        "coordinate_system": "glTF Y-up (Blender's glTF importer converts to Z-up)",
    ]
    if let s = inputs.sheetInfo { result["sheet"] = s }
    if rep.json { rep.emit(result) } else {
        print(String(format: "shape: %d verts, %d faces in %.1fs (cond %.1fs, denoise %.1fs, decode %.1fs, mesh %.1fs) peak MLX %@ -> %@",
                     mesh.vertices.count, mesh.faces.count, st.totalSeconds, st.conditioningSeconds, st.denoiseSeconds,
                     st.decodeSeconds, st.meshSeconds, MemoryBudget.gb(st.peakMLXBytes), out))
    }
}

/// Mesh writers for the CLI (GLB via the engine; OBJ / binary STL / binary PLY here).
enum MeshFiles {
    static func write(_ mesh: Mesh, to url: URL, format: String) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        switch format {
        case "glb": try GLB.write(mesh, to: url)
        case "obj":
            var s = "# hy3d shape\n"
            s.reserveCapacity(mesh.vertices.count * 40 + mesh.faces.count * 30)
            for v in mesh.vertices { s += "v \(v.x) \(v.y) \(v.z)\n" }
            for f in mesh.faces { s += "f \(f.0 + 1) \(f.1 + 1) \(f.2 + 1)\n" }
            try s.write(to: url, atomically: true, encoding: .utf8)
        case "stl":
            var d = Data(count: 80)
            appendU32(&d, UInt32(mesh.faces.count))
            for f in mesh.faces {
                let a = mesh.vertices[Int(f.0)], b = mesh.vertices[Int(f.1)], c = mesh.vertices[Int(f.2)]
                var n = simd_cross(b - a, c - a); let l = simd_length(n); if l > 0 { n /= l }
                for v in [n, a, b, c] { appendF(&d, v.x); appendF(&d, v.y); appendF(&d, v.z) }
                d.append(contentsOf: [0, 0])
            }
            try d.write(to: url)
        case "ply":
            let header = [
                "ply", "format binary_little_endian 1.0",
                "element vertex \(mesh.vertices.count)",
                "property float x", "property float y", "property float z",
                "element face \(mesh.faces.count)",
                "property list uchar uint vertex_indices", "end_header", "",
            ].joined(separator: "\n")
            var d = Data(header.utf8)
            for v in mesh.vertices { appendF(&d, v.x); appendF(&d, v.y); appendF(&d, v.z) }
            for f in mesh.faces { d.append(3); appendU32(&d, f.0); appendU32(&d, f.1); appendU32(&d, f.2) }
            try d.write(to: url)
        default: throw CLIError("unsupported format \(format)")
        }
    }
    private static func appendF(_ d: inout Data, _ v: Float) { var x = v.bitPattern.littleEndian; withUnsafeBytes(of: &x) { d.append(contentsOf: $0) } }
    private static func appendU32(_ d: inout Data, _ v: UInt32) { var x = v.littleEndian; withUnsafeBytes(of: &x) { d.append(contentsOf: $0) } }
}

// MARK: - hy3d split-sheet (preview a sheet split without running the model)

func cmdSplitSheet(_ args: Args) throws {
    let rep = Reporter(json: args.flag("json"))
    let cancel = CancelFlag()
    installCancelHandlers(cancel, json: rep.json)
    do {
        try rejectUnknownFlags(args, allowed: splitSheetFlagNames)
        guard let path = args.positional.first, let img = loadCGImage(path) else {
            throw ShapeCLIError(code: "image_unreadable", exit: .input, message: "split-sheet: missing or unreadable <sheet.png>")
        }
        guard let out = args.str("o", "output") else {
            throw ShapeCLIError(code: "invalid_arguments", exit: .usage, message: "split-sheet: missing -o <dir>")
        }
        var layout: SheetLayout?
        if let l = args.str("layout"), l != "auto" {
            guard let parsed = SheetLayout(rawValue: l) else {
                throw ShapeCLIError(code: "invalid_arguments", exit: .usage, message: "--layout must be auto, 2x2, 1x4 or 4x1")
            }
            layout = parsed
        }
        var order: [ViewSlot?]?
        if let o = args.str("order"), o != "auto" {
            do { order = try ImageSheet.parseOrder(o) } catch {
                throw ShapeCLIError(code: "invalid_arguments", exit: .usage, message: error.localizedDescription)
            }
        }
        let split = try ImageSheet.split(image: img, layout: layout, order: order, ocr: !args.flag("no-ocr"),
                                         isCancelled: { cancel.isSet })
        try throwIfCancelled(cancel, rep: rep)
        try saveViews(split.views, to: out, rep: rep)
        let cells = split.cells.map { c -> [String: Any] in
            ["index": c.index, "rect": [c.rect.minX, c.rect.minY, c.rect.width, c.rect.height],
             "ocr": c.detectedSlot?.name ?? NSNull(), "ocr_text": c.detectedText ?? NSNull()]
        }
        if rep.json {
            rep.emit(["event": "result", "layout": split.layout.rawValue, "cells": cells,
                      "labels": split.labels.map { l -> [String: Any] in ["text": l.text, "view": l.slot?.name ?? NSNull()] },
                      "views": split.views.map(\.slot.name), "output": out])
        } else {
            print("layout \(split.layout.rawValue); views: \(split.views.map(\.slot.name).joined(separator: ", ")) -> \(out)")
            for l in split.labels { print("  ocr: \"\(l.text)\" -> \(l.slot?.name ?? "-")") }
        }
    } catch let e as ShapeCLIError {
        rep.fail(e)
    } catch is CancellationError {
        failCancelled(cancel, rep: rep)
    } catch let e as SheetError {
        let code: String = { if case .orderNeeded = e { return "sheet_order_needed" }; return "sheet_split_failed" }()
        rep.fail(ShapeCLIError(code: code, exit: .input, message: e.localizedDescription))
    } catch {
        rep.fail(ShapeCLIError(code: "sheet_split_failed", exit: .input, message: error.localizedDescription))
    }
}

// MARK: - hy3d parity-shape (print-panel; ported from the v1 hy3d-cli parity harness)

func cmdParityShape(_ args: Args) throws {
    let fx = FixtureStore(args)
    // Fixture filenames — see parity/README.md (shape fixtures are namespaced `shape_*` so shape
    // and paint fixtures can share one directory). The 2.0-turbo DiT fixture does not exist yet;
    // its expected name is documented and the panel handles it when present.
    let shapeFixtures = ["shape_dit_fixture.safetensors", "shape_dit_fixture_turbo.safetensors",
                         "shape_vae_fixture.safetensors", "shape_dino_fixture.safetensors"]
    guard fx.anyExists(shapeFixtures) else {
        print("no fixtures found at \(fx.dir)")
        return
    }
    guard let weightsDir = args.str("weights") else {
        throw CLIError("shape parity fixtures present at \(fx.dir), but --weights <checkpoint dir> is required to run the Swift forwards")
    }
    guard let wURL = resolveShapeWeights(weightsDir) else {
        throw CLIError("no .safetensors checkpoint under \(weightsDir)")
    }
    print("shape parity — fixtures: \(fx.dir)")
    let (dit, vae, dino) = try loadShapeModels(wURL)

    func line(_ name: String, _ got: MLXArray, _ exp: MLXArray, gate: String) {
        print(String(format: "  %-16@ cos %.7f  maxabs %.3e   [%@]",
                     name, Metric.cosine(got, exp), Metric.maxabs(got, exp), gate))
    }

    if fx.exists("shape_dit_fixture.safetensors") {
        let f = try fx.load("shape_dit_fixture.safetensors")
        line("DiT (mini)", dit(f["x"]!, f["t"]!, f["cond"]!), f["v"]!, gate: "cos >= 0.99999")
    }
    if fx.exists("shape_vae_fixture.safetensors") {
        let f = try fx.load("shape_vae_fixture.safetensors")
        line("VAE geo-grid", vae.geoDecoder(f["q"]!, vae.decode(f["lat"]!)), f["sdf"]!, gate: "cos >= 0.9999")
    }
    if fx.exists("shape_dino_fixture.safetensors") {
        let f = try fx.load("shape_dino_fixture.safetensors")
        line("DINOv2", dino(f["pixels"]!), f["out"]!, gate: "cos >= 0.9999")
    }
    if fx.exists("shape_dit_fixture_turbo.safetensors") {
        if let tw = args.str("weights-turbo"), let twURL = resolveShapeWeights(tw) {
            let (tdit, _, _) = try loadShapeModels(twURL)
            let f = try fx.load("shape_dit_fixture_turbo.safetensors")
            line("DiT (2.0-turbo)", tdit(f["x"]!, f["t"]!, f["cond"]!, guidance: f["guidance"]),
                 f["v"]!, gate: "cos >= 0.99999")
        } else {
            print("  DiT (2.0-turbo)   [skipped: pass --weights-turbo <turbo checkpoint dir>]")
        }
    }
    if fx.exists("shape_sigmas_fixture.safetensors") {
        let f = try fx.load("shape_sigmas_fixture.safetensors")
        let fm = Metric.maxabs(Sampler.flowMatchSigmas(f["flowmatch"]!.dim(0)), f["flowmatch"]!)
        let cs = Metric.maxabs(Sampler.consistencySigmas(f["consistency"]!.dim(0)), f["consistency"]!)
        print(String(format: "  %-16@ flow-match maxabs %.3e  consistency maxabs %.3e   [maxabs <= 1e-6]",
                     "Sigmas", fm, cs))
    }
    // ---- e2e mesh (fixed cond+noise -> denoise -> octree decode -> marching cubes) vs Python ----
    func e2e(_ name: String, runFixture: String, meshFixture: String, weights: URL, guidanceEmbed: Bool) throws {
        guard fx.exists(runFixture), fx.exists(meshFixture) else { return }
        let f = try fx.load(runFixture)
        let ref = try fx.load(meshFixture)
        let (d, v, _) = try loadShapeModels(weights)
        let pipe = Pipeline(dit: d, vae: v)
        let lat = pipe.denoise(cond: f["cond"]!, noise: f["noise"]!, sigmas: f["sigmas"]!,
                               guidance: f["guidance"]?.item(Float.self) ?? 5.0,
                               guidanceEmbed: guidanceEmbed)
        eval(lat)
        let grid = pipe.gridSDFOctree(latents: lat, resolution: 256); eval(grid)
        let mesh = MarchingCubes.extract(grid: grid, level: 0.0)
        let cd = chamferBBox(mesh.vertices.map { [$0.x, $0.y, $0.z] },
                             ref["V"]!.asType(.float32).asArray(Float.self))
        print(String(format: "  %-16@ %d verts  Chamfer/bbox %.5f   [<= 0.01]", name, mesh.vertices.count, cd))
    }
    try e2e("e2e mesh (mini)", runFixture: "shape_run_fixture.safetensors",
            meshFixture: "shape_mesh_python_mini.safetensors", weights: wURL, guidanceEmbed: false)
    if let tw = args.str("weights-turbo"), let twURL = resolveShapeWeights(tw) {
        try e2e("e2e mesh (turbo)", runFixture: "shape_run_fixture_turbo.safetensors",
                meshFixture: "shape_mesh_python_turbo.safetensors", weights: twURL, guidanceEmbed: true)
    }
}

/// Symmetric Chamfer distance / union-bbox diagonal (subsampled; mirrors the XCTest gate).
func chamferBBox(_ a: [[Float]], _ bFlat: [Float], sample: Int = 1500) -> Float {
    var b = [[Float]](); b.reserveCapacity(bFlat.count / 3)
    var i = 0
    while i + 2 < bFlat.count { b.append([bFlat[i], bFlat[i + 1], bFlat[i + 2]]); i += 3 }
    func stride(_ v: [[Float]]) -> [[Float]] {
        guard v.count > sample else { return v }
        let st = v.count / sample
        return (0 ..< sample).map { v[$0 * st] }
    }
    let sa = stride(a), sb = stride(b)
    func meanNN(_ from: [[Float]], _ to: [[Float]]) -> Float {
        var sum: Float = 0
        for p in from {
            var best = Float.greatestFiniteMagnitude
            for q in to {
                let dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2]
                let d = dx * dx + dy * dy + dz * dz
                if d < best { best = d }
            }
            sum += best.squareRoot()
        }
        return sum / Float(max(from.count, 1))
    }
    let cd = 0.5 * (meanNN(sa, sb) + meanNN(sb, sa))
    var lo: [Float] = [.greatestFiniteMagnitude, .greatestFiniteMagnitude, .greatestFiniteMagnitude]
    var hi: [Float] = [-.greatestFiniteMagnitude, -.greatestFiniteMagnitude, -.greatestFiniteMagnitude]
    for p in a + b {
        for k in 0 ..< 3 { lo[k] = min(lo[k], p[k]); hi[k] = max(hi[k], p[k]) }
    }
    let dx = hi[0] - lo[0], dy = hi[1] - lo[1], dz = hi[2] - lo[2]
    let diag = (dx * dx + dy * dy + dz * dz).squareRoot()
    return diag > 0 ? cd / diag : cd
}
