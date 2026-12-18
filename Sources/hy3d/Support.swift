import Foundation
import CoreGraphics
import ImageIO
import MLX
import Hy3DMLX
import HunyuanPaintMLX

// MARK: - Argument parsing (hand-rolled; no external deps)

/// Minimal `--key value` / `-k value` / `--bool-flag` parser. `bools` names the value-less flags;
/// any option not in `bools` consumes the following token as its value. Bare tokens are positional.
/// A value option followed by another flag is recorded in `missingValue` (see `rejectUnknownFlags`).
/// A token that starts with "-" is taken as a value when it is a number, or (when `known` is given)
/// when it is not a known flag name, so `--seed -1` and `--front -img.png` both reach their command.
struct Args {
    private(set) var positional: [String] = []
    private(set) var providedFlags: Set<String> = []
    private(set) var missingValue: [String] = []
    private var options: [String: String] = [:]
    private var boolFlags: Set<String> = []

    private static func looksLikeFlag(_ token: String) -> Bool {
        token.hasPrefix("-") && token != "-" && Double(token) == nil
    }

    init(_ argv: [String], bools: Set<String> = [], known: Set<String>? = nil) {
        func flagName(_ t: String) -> String { String(t.drop(while: { $0 == "-" })) }
        func isValue(_ t: String) -> Bool {
            if !Self.looksLikeFlag(t) { return true }
            if let known { return !known.contains(flagName(t)) }
            return false
        }
        var i = 0
        while i < argv.count {
            let a = argv[i]
            if Self.looksLikeFlag(a) {
                let name = flagName(a)
                providedFlags.insert(name)
                if bools.contains(name) {
                    boolFlags.insert(name); i += 1
                } else if i + 1 < argv.count, isValue(argv[i + 1]) {
                    options[name] = argv[i + 1]; i += 2
                } else {
                    missingValue.append(name); i += 1     // value option with no value
                }
            } else {
                positional.append(a); i += 1
            }
        }
    }

    func str(_ names: String...) -> String? { for n in names where options[n] != nil { return options[n] }; return nil }
    func int(_ names: String...) -> Int? { for n in names { if let v = options[n] { return Int(v) } }; return nil }
    func float(_ names: String...) -> Float? { for n in names { if let v = options[n] { return Float(v) } }; return nil }
    func flag(_ name: String) -> Bool { boolFlags.contains(name) }
}

// MARK: - Shared validation (usage errors, exit 2)

func usageError(_ message: String) -> ShapeCLIError {
    ShapeCLIError(code: "invalid_arguments", exit: .usage, message: message)
}

/// Rejects flags outside `allowed` and value options that were given without a value.
func rejectUnknownFlags(_ args: Args, allowed: Set<String>) throws {
    if let f = args.missingValue.first { throw usageError("--\(f) requires a value") }
    if let f = args.providedFlags.subtracting(allowed).sorted().first { throw usageError("unknown flag --\(f)") }
}

/// Run a subcommand body with uniform error reporting (JSON error line with --json, exit code per
/// `ExitCode`). Used by generate/paint so bad input never traps or falls through to a generic exit.
func runReported(_ args: Args, _ body: (Reporter) throws -> Void) {
    let rep = Reporter(json: args.flag("json"))
    do { try body(rep) }
    catch let e as ShapeCLIError { rep.fail(e) }
    catch let e as CLIError { rep.fail(ShapeCLIError(code: "failed", exit: .failed, message: e.message)) }
    catch is CancellationError {
        rep.emit(["event": "cancelled", "reason": "interrupted"])
        FileHandle.standardError.write("cancelled\n".data(using: .utf8)!)
        exit(ExitCode.cancelled.rawValue)
    }
    catch { rep.fail(ShapeCLIError(code: "generation_failed", exit: .failed, message: "\(error)")) }
}

extension Args {
    /// `--seed`: integer in the full UInt64 range (negatives rejected).
    func validatedSeed() throws -> UInt64 {
        guard let raw = str("seed") else { return 0 }
        guard let v = UInt64(raw) else { throw usageError("--seed must be an integer >= 0, got '\(raw)'") }
        return v
    }
    /// An integer option restricted to `range`; nil when absent.
    func validatedInt(_ names: [String], in range: ClosedRange<Int>) throws -> Int? {
        for n in names {
            guard let raw = str(n) else { continue }
            guard let v = Int(raw), range.contains(v) else {
                throw usageError("--\(names[0]) must be an integer in \(range.lowerBound)...\(range.upperBound), got '\(raw)'")
            }
            return v
        }
        return nil
    }
    func validatedSteps() throws -> Int? { try validatedInt(["steps"], in: 1...200) }
    func validatedOctree() throws -> Int { try validatedInt(["octree", "resolution"], in: 64...1024) ?? 256 }
    func validatedGuidance() throws -> Float {
        guard let raw = str("guidance") else { return 5.0 }
        guard let v = Float(raw), v.isFinite, v > 0 else { throw usageError("--guidance must be a number > 0, got '\(raw)'") }
        return v
    }
    func validatedQuantize() throws -> Int {
        guard let raw = str("quantize") else { return 0 }
        guard let v = Int(raw), [0, 4, 8].contains(v) else { throw usageError("--quantize must be 0, 4 or 8, got '\(raw)'") }
        return v
    }
}

/// CLI error with a clean message (no stack trace) for the top-level catch.
struct CLIError: Error, CustomStringConvertible {
    let message: String
    init(_ m: String) { message = m }
    var description: String { message }
}

func die(_ message: String) -> Never {
    FileHandle.standardError.write("error: \(message)\n".data(using: .utf8)!)
    exit(1)
}

// MARK: - Parity metrics (shared by the CLI print-panels)

enum Metric {
    static func cosine(_ got: MLXArray, _ exp: MLXArray) -> Float {
        let a = got.asType(.float32).reshaped([-1]), b = exp.asType(.float32).reshaped([-1])
        let cos = (a * b).sum() / (sqrt((a * a).sum()) * sqrt((b * b).sum()))
        eval(cos); return cos.item(Float.self)
    }
    static func maxabs(_ got: MLXArray, _ exp: MLXArray) -> Float {
        let m = abs(got.asType(.float32) - exp.asType(.float32)).max()
        eval(m); return m.item(Float.self)
    }
    static func psnr(_ got: MLXArray, _ exp: MLXArray) -> Float {
        let a = got.asType(.float32).reshaped([-1]), b = exp.asType(.float32).reshaped([-1])
        let mse = ((a - b) * (a - b)).mean(), rng = b.max() - b.min()
        eval(mse, rng)
        return 10 * log10f((rng.item(Float.self) * rng.item(Float.self)) / mse.item(Float.self))
    }
}

// MARK: - Fixture directory (--fixtures <dir> or env HY3D_FIXTURES, default ./fixtures)

struct FixtureStore {
    let dir: String
    init(_ args: Args) {
        dir = args.str("fixtures")
            ?? ProcessInfo.processInfo.environment["HY3D_FIXTURES"]
            ?? "./fixtures"
    }
    func path(_ name: String) -> String { (dir as NSString).appendingPathComponent(name) }
    func exists(_ name: String) -> Bool { FileManager.default.fileExists(atPath: path(name)) }
    func anyExists(_ names: [String]) -> Bool { names.contains { exists($0) } }
    func load(_ name: String) throws -> [String: MLXArray] {
        try loadArrays(url: URL(fileURLWithPath: path(name)))
    }
}

// MARK: - Image / mesh helpers

func loadCGImage(_ path: String) -> CGImage? {
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
    return img
}

/// Resolve a shape checkpoint file from a `--weights <dir>`: prefer `model.fp16.safetensors`,
/// else the first `*.safetensors` in the directory, else the path itself if it is a `.safetensors`.
func resolveShapeWeights(_ dir: String) -> URL? {
    let fm = FileManager.default
    if dir.hasSuffix(".safetensors"), fm.fileExists(atPath: dir) { return URL(fileURLWithPath: dir) }
    let base = URL(fileURLWithPath: dir, isDirectory: true)
    let preferred = base.appendingPathComponent("model.fp16.safetensors")
    if fm.fileExists(atPath: preferred.path) { return preferred }
    if let items = try? fm.contentsOfDirectory(at: base, includingPropertiesForKeys: nil),
       let st = items.first(where: { $0.pathExtension == "safetensors" }) { return st }
    return nil
}

/// Flatten a shape `Mesh` (SIMD3 verts + tuple faces) into the paint `LoadedMesh` layout.
func flatten(_ m: Mesh) -> LoadedMesh {
    var v = [Float](); v.reserveCapacity(m.vertices.count * 3)
    for p in m.vertices { v.append(p.x); v.append(p.y); v.append(p.z) }
    var f = [UInt32](); f.reserveCapacity(m.faces.count * 3)
    for t in m.faces { f.append(t.0); f.append(t.1); f.append(t.2) }
    return LoadedMesh(vertices: v, faces: f)
}

// MARK: - Usage

func printUsage() {
    print("""
    hy3d — Hunyuan3D shape + paint, native MLX-Swift.

    USAGE:
      hy3d shape    [<image.png>] -o <out.glb|obj|stl|ply> (--weights <dir> | --model small|large|mv|mv-fast|mv-std|auto)
                    [--front P] [--left P] [--back P] [--right P] [--views front=P,back=P,...]
                    [--sheet P [--layout auto|2x2|1x4|4x1] [--order auto|front,left,back,right] [--no-ocr]]
                    [--save-views <dir>] [--steps N] [--guidance F] [--octree N] [--quantize 0|4|8]
                    [--seed N] [--low-memory | --no-auto-low-memory] [--format glb|obj|stl|ply] [--json]

      hy3d split-sheet <sheet.png> -o <dir> [--layout ...] [--order ...] [--no-ocr] [--json]

      hy3d paint    <mesh.glb|obj> <image.png> -o <out.glb> --weights <dir>
                    [--model rgb|pbr] [--res N] [--steps N] [--tex N] [--no-superres] [--seed N] [--json]

      hy3d generate <image.png> -o <out.glb> --shape-weights <dir> --paint-weights <dir>
                    [--paint-model rgb|pbr] [--steps N] [--guidance F] [--octree N]
                    [--quantize 0|4|8] [--paint-steps N] [--res N] [--tex N] [--no-superres] [--seed N] [--json]

      hy3d parity-shape [--fixtures <dir>] [--weights <dir>] [--weights-turbo <dir>]
      hy3d parity-paint [--fixtures <dir>]
      hy3d parity-mv    --weights <mv dir> [--fixtures <dir>]

    Fixture directory for the parity panels resolves from --fixtures, else $HY3D_FIXTURES,
    else ./fixtures.

    Notes:
      • Multi-view (Hunyuan3D-2mv): views are front, left, back, right. "left" is the view in which
        the object's front points to the LEFT of the image (front rotated 90° clockwise, seen from
        above); "right" is the opposite. Any 1-4 views. A positional image with views = the front.
      • Multi-view models: mv (= mv-turbo, 5 steps), mv-fast (guidance-distilled, 30 steps),
        mv-std (classifier-free guidance, 30 steps, slowest, highest fidelity).
      • Shape-only output; --octree defaults to 256 (conservative). Steps default to the
        checkpoint's scheduler: 5 for mv-turbo, 8 for 2.0-turbo, 30 for flow-match models.
      • --json prints one JSON object per line (events: info, loading, loaded, progress, result,
        error, cancelled). Exit codes: 0 ok, 1 failed, 2 usage, 3 weights missing, 4 bad input /
        sheet needs --order, 5 memory, 130 cancelled.
      • --model resolves installed Modelr slots ($HY3D_MODELS_DIR, then Modelr-Dev, then Modelr).
      • shape --weights points at a checkpoint directory (model.fp16.safetensors + config.yaml).
      • paint --weights points at a weights root containing hunyuan3d-paint-v2-0/,
        hunyuan3d-paintpbr-v2-1/, dinov2-giant/, realesrgan/.
      • --octree N is the SDF grid resolution (octree decode). Default 256.
      • Ranges: --seed >= 0 (integer), --steps 1-200, --octree 64-1024, --guidance > 0,
        --quantize 0|4|8. Out-of-range values and unknown flags are usage errors (exit 2).
      • paint --seed is accepted for interface parity; the paint pipeline currently re-seeds its
        RNG to 0 internally, so it has no effect there yet. shape/generate honor --seed.
    """)
}
