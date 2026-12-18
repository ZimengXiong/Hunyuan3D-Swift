import Foundation
import MLX
import Hy3DMLX

// MARK: - hy3d parity-mv (multi-view conditioning + DiT vs the official PyTorch reference)

/// Replays `shape_mv_fixture.safetensors` (parity/dump_mv_fixture.py, official PyTorch code):
///   1. view embedding rows vs `DinoImageEncoderMV.view_embed`
///   2. Swift DINOv2 + view embedding on the official DINO pixels vs the official cond
///   3. Swift DiT forward on the official cond vs the official velocity
///   4. Swift preprocessing of the raw PNGs vs the official pixels (if --images is given)
/// Runs in fp32 (`--dtype fp16` for the shipping dtype). DINO is released before the DiT loads.
func cmdParityMV(_ args: Args) throws {
    let fx = FixtureStore(args)
    let name = args.str("fixture") ?? "shape_mv_fixture.safetensors"
    guard fx.exists(name) else { throw CLIError("parity-mv: no \(name) under \(fx.dir)") }
    guard let w = args.str("weights"), let wURL = resolveShapeWeights(w) else {
        throw CLIError("parity-mv: --weights <mv checkpoint dir> required")
    }
    let dtype: DType = args.str("dtype") == "fp16" ? .float16 : .float32
    let f = try fx.load(name)
    let idxs = f["view_idxs"]!.asArray(Int32.self).map { ViewSlot(rawValue: Int($0))! }
    print("parity-mv — fixture \(fx.path(name)) · views \(idxs.map(\.name)) · dtype \(dtype)")
    func line(_ label: String, _ got: MLXArray, _ exp: MLXArray, gate: String) {
        print(String(format: "  %-30@ cos %.7f  maxabs %.3e   [%@]", label,
                     Metric.cosine(got, exp), Metric.maxabs(got, exp), gate))
    }

    // 1. view embeddings
    let ve = MLXArray(ViewEmbedding.sincos(hidden: 1536, views: 4), [4, 1536])
    line("view_embed (sin-cos, 4x1536)", ve, f["view_embed"]!, gate: "maxabs <= 1e-6")

    let all = try loadArrays(url: wURL)
    func sub(_ prefix: String) -> [String: MLXArray] {
        var d: [String: MLXArray] = [:]
        for (k, v) in all where k.hasPrefix(prefix) { d[String(k.dropFirst(prefix.count))] = v.asType(dtype) }
        return d
    }

    // 2. conditioner on official pixels
    var cond: MLXArray
    do {
        let dino = DINOv2(weights: sub("conditioner.main_image_encoder.model."))
        let t0 = Date()
        let views = idxs.enumerated().map { (slot: $0.element, pixels: f["pixels_\($0.offset)"]!.asType(dtype)) }
        cond = try dino.encodeViews(views)!
        eval(cond)
        line("cond (DINOv2-MV, official px)", cond, f["cond"]!, gate: "cos >= 0.9999")
        print(String(format: "    %d views encoded sequentially in %.1fs, cond %@", views.count,
                     -t0.timeIntervalSinceNow, "\(cond.shape)"))
        // per-view breakdown
        let per = split(cond, parts: idxs.count, axis: 1), ref = split(f["cond"]!, parts: idxs.count, axis: 1)
        for (i, s) in idxs.enumerated() { line("  view \(s.name)", per[i], ref[i], gate: "cos >= 0.9999") }

        // 4. Swift preprocessing from raw PNGs
        if let dir = args.str("images") {
            for (i, s) in idxs.enumerated() {
                let p = (dir as NSString).appendingPathComponent("\(s.name).png")
                guard let px = Preprocess.dinoPixels(p) else { continue }
                line("  swift preprocess \(s.name)", px, f["pixels_\(i)"]!, gate: "cos ~0.99 (resampler)")
            }
            let views2 = idxs.compactMap { s -> (slot: ViewSlot, pixels: MLXArray)? in
                Preprocess.dinoPixels((dir as NSString).appendingPathComponent("\(s.name).png")).map { (s, $0.asType(dtype)) }
            }
            if views2.count == idxs.count {
                let c2 = try dino.encodeViews(views2)!
                line("cond (swift preprocess e2e)", c2, f["cond"]!, gate: "cos ~0.97+ (resampler)")
            }
        }
    }
    MLX.Memory.clearCache()

    // 3. DiT forward on the official cond (the official cond, so this isolates the DiT)
    do {
        let dit = DiT(weights: sub("model."), depth: 16, depthSingle: 32, guidanceEmbed: true)
        let t0 = Date()
        let v = dit(f["x"]!.asType(dtype), f["t"]!, f["cond"]!.asType(dtype), guidance: f["guidance"]!)
        eval(v)
        line("DiT forward (V*1370 cond tokens)", v, f["v"]!, gate: "cos >= 0.9999")
        print(String(format: "    DiT forward %.1fs", -t0.timeIntervalSinceNow))
        let vs = dit(f["x"]!.asType(dtype), f["t"]!, cond.asType(dtype), guidance: f["guidance"]!)
        line("DiT forward (swift cond)", vs, f["v"]!, gate: "cos >= 0.999")
    }
}
