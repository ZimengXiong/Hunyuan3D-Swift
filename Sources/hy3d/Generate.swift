import Foundation
import MLX
import Hy3DMLX
import HunyuanPaintMLX

// MARK: - hy3d generate (chained shape -> paint; the flagship demo)

let generateFlagNames: Set<String> = [
    "o", "output", "shape-weights", "paint-weights", "paint-model", "steps", "guidance", "octree",
    "resolution", "quantize", "paint-steps", "res", "tex", "no-superres", "seed", "json",
]

func cmdGenerate(_ args: Args) throws {
    runReported(args) { _ in try runGenerate(args) }
}

private func runGenerate(_ args: Args) throws {
    try rejectUnknownFlags(args, allowed: generateFlagNames)
    // shape knobs
    let steps = try args.validatedSteps() ?? 30
    let guidance = try args.validatedGuidance()
    let resolution = try args.validatedOctree()
    let quantize = try args.validatedQuantize()
    let seed = try args.validatedSeed()
    // paint knobs
    let paintModel = (args.str("paint-model") ?? "rgb").lowercased()
    guard ["rgb", "pbr"].contains(paintModel) else { throw usageError("--paint-model must be rgb or pbr") }
    let paintSteps = try args.validatedInt(["paint-steps"], in: 1...200) ?? 15
    let res = try args.validatedInt(["res"], in: 64...2048) ?? 512
    let tex = try args.validatedInt(["tex"], in: 64...8192) ?? (paintModel == "pbr" ? 4096 : 2048)
    let superRes = !args.flag("no-superres")

    guard let imagePath = args.positional.first else { throw usageError("generate: missing <image.png>") }
    guard let out = args.str("o", "output") else { throw usageError("generate: missing -o <out.glb>") }
    guard let shapeW = args.str("shape-weights") else { throw usageError("generate: missing --shape-weights <dir>") }
    guard let paintW = args.str("paint-weights") else { throw usageError("generate: missing --paint-weights <dir>") }
    guard let shapeURL = resolveShapeWeights(shapeW) else {
        throw ShapeCLIError(code: "weights_missing", exit: .weights, message: "generate: no .safetensors checkpoint under \(shapeW)")
    }
    guard let cg = loadCGImage(imagePath) else {
        throw ShapeCLIError(code: "image_unreadable", exit: .input, message: "generate: cannot read image \(imagePath)")
    }

    // ---- 1. shape ----
    print("generate[1/2] shape: \(shapeURL.lastPathComponent)  steps=\(steps) octree=\(resolution)")
    let gen = try ShapeGenerator(weightsURL: shapeURL, quantize: quantize)
    guard let mesh = gen.generate(image: cg, steps: steps, guidance: guidance, seed: seed,
                                  resolution: resolution, octree: true, onProgress: { p in
        print(String(format: "  [%3.0f%%] %@", p.fraction * 100, p.stage))
    }) else { throw CLIError("generate: shape stage failed (image preprocessing?)") }
    print("generate[1/2] shape mesh: \(mesh.vertices.count) verts, \(mesh.faces.count) faces")

    // ---- 2. paint ----
    print("generate[2/2] paint (\(paintModel)): res=\(res) steps=\(paintSteps) tex=\(tex) super-res=\(superRes)")
    let pipe = PaintPipeline(weightsRoot: paintW, res: res, steps: paintSteps, tex: tex, superRes: superRes)
    switch paintModel {
    case "pbr":
        // The PBR path writes the GLB itself; hand it the shape mesh via a temp .glb.
        let tmp = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("hy3d_shape_\(UUID().uuidString).glb")
        try GLB.write(mesh, to: tmp)
        defer { try? FileManager.default.removeItem(at: tmp) }
        try pipe.run(meshPath: tmp.path, imagePath: imagePath, outGLB: out)
    case "rgb":
        guard let r = try pipe.paintRGB(mesh: flatten(mesh), imagePath: imagePath, onProgress: { s, f in
            print(String(format: "  [%3.0f%%] %@", f * 100, s))
        }) else { throw CLIError("generate: paint stage returned no result (UV unwrap failed?)") }
        try writeGLB(path: out, vertices: r.vertices, faces: r.faces, uvs: r.uvs,
                     baseColorPNG: r.albedoPNG, metallicRoughnessPNG: nil)
    default:
        throw usageError("--paint-model must be rgb or pbr")
    }
    print("generate: wrote \(out)")
}
