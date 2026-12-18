import XCTest
import CoreGraphics
import MLX
@testable import Hy3DMLX

/// Multi-view (Hunyuan3D-2mv): view embedding, view naming, image-sheet layout / order / label
/// parsing and splitting (pure logic, always run), plus checkpoint parity against the official
/// PyTorch dump (`parity/dump_mv_fixture.py` → `shape_mv_fixture.safetensors`; skipped if absent;
/// weights from `HY3D_SHAPE_MV` or `<fixtures>/shape-mv`).
final class MultiViewTests: XCTestCase {

    // MARK: view embedding + names

    func testViewEmbeddingMatchesNumpyFormula() {
        let d = 1536, half = d / 2
        let e = ViewEmbedding.sincos(hidden: d)
        XCTAssertEqual(e.count, 4 * d)
        for i in 0 ..< half {                                       // view 0: sin 0 = 0, cos 0 = 1
            XCTAssertEqual(e[i], 0); XCTAssertEqual(e[half + i], 1)
        }
        for m in 1 ..< 4 {
            for i in [0, 1, 100, half - 1] {
                let w = 1.0 / pow(10000.0, Double(i) / Double(half))
                XCTAssertEqual(Double(e[m * d + i]), sin(Double(m) * w), accuracy: 1e-6)
                XCTAssertEqual(Double(e[m * d + half + i]), cos(Double(m) * w), accuracy: 1e-6)
            }
        }
        XCTAssertEqual(ViewEmbedding.row(.back, hidden: d).shape, [1, 1, d])
    }

    func testViewSlotOrderAndNames() {
        XCTAssertEqual(ViewSlot.allCases.map(\.rawValue), [0, 1, 2, 3])
        XCTAssertEqual(ViewSlot.allCases.map(\.name), ["front", "left", "back", "right"])
        XCTAssertEqual(ViewSlot(name: "Rear"), .back)
        XCTAssertEqual(ViewSlot(name: "l"), .left)
        XCTAssertNil(ViewSlot(name: "top"))
    }

    /// The three official 2mv configs differ only in guidance embedding and scheduler; the
    /// sampler must follow the config, not infer the schedule from guidance_embed (mv-fast is
    /// guidance-distilled yet flow-match).
    func testSchedulerAndGuidanceFollowConfig() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("mvcfg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        func config(_ name: String, guidanceEmbed: Bool, scheduler: String, pcm: Bool) throws -> URL {
            let d = dir.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
            let text = """
            model:
              target: hy3dgen.shapegen.models.Hunyuan3DDiT
              params:
                depth: 16
                depth_single_blocks: 32
                num_latents: 3072
            \(guidanceEmbed ? "    guidance_embed: true\n" : "")
            conditioner:
              params:
                main_image_encoder:
                  type: DinoImageEncoderMV # dino large
            scheduler:
              target: hy3dgen.shapegen.schedulers.\(scheduler)
              params:
                num_train_timesteps: 1000
            \(pcm ? "    pcm_timesteps: 100\n" : "")
            """
            try text.write(to: d.appendingPathComponent("config.yaml"), atomically: true, encoding: .utf8)
            return d.appendingPathComponent("model.fp16.safetensors")
        }
        let std = try config("mv", guidanceEmbed: false, scheduler: "FlowMatchEulerDiscreteScheduler", pcm: false)
        let fast = try config("mv-fast", guidanceEmbed: true, scheduler: "FlowMatchEulerDiscreteScheduler", pcm: false)
        let turbo = try config("mv-turbo", guidanceEmbed: true, scheduler: "ConsistencyFlowMatchEulerDiscreteScheduler", pcm: true)
        for u in [std, fast, turbo] { XCTAssertTrue(ShapeGenerator.isMultiViewCheckpoint(u)) }
        XCTAssertEqual([std, fast, turbo].map(ShapeGenerator.checkpointUsesCFG), [true, false, false])
        XCTAssertEqual([std, fast, turbo].map(ShapeGenerator.checkpointUsesConsistency), [false, false, true])
    }

    // MARK: sheets

    func testLayoutGuessAndCells() {
        XCTAssertEqual(SheetLayout.guess(width: 1000, height: 1000), .grid2x2)
        XCTAssertEqual(SheetLayout.guess(width: 2000, height: 500), .row1x4)
        XCTAssertEqual(SheetLayout.guess(width: 500, height: 2000), .column4x1)
        let cells = ImageSheet.cells(for: .grid2x2, width: 100, height: 80)
        XCTAssertEqual(cells.count, 4)
        XCTAssertEqual(cells[1], CGRect(x: 50, y: 0, width: 50, height: 40))   // reading order
        XCTAssertEqual(ImageSheet.cells(for: .row1x4, width: 400, height: 100)[3].minX, 300)
        XCTAssertEqual(ImageSheet.cells(for: .column4x1, width: 100, height: 400)[2].minY, 200)
    }

    func testParseOrder() throws {
        XCTAssertEqual(try ImageSheet.parseOrder("back, front,-,left"), [.back, .front, nil, .left])
        XCTAssertEqual(try ImageSheet.parseOrder("front,right", count: 2), [.front, .right])
        XCTAssertThrowsError(try ImageSheet.parseOrder("front,right"))   // must name every cell ("-" skips)
        XCTAssertThrowsError(try ImageSheet.parseOrder("front,front"))
        XCTAssertThrowsError(try ImageSheet.parseOrder("front,top"))
    }

    func testLabelWords() {
        XCTAssertEqual(ImageSheet.slot(forLabel: "FRONT VIEW"), .front)
        XCTAssertEqual(ImageSheet.slot(forLabel: "Left side"), .left)
        XCTAssertEqual(ImageSheet.slot(forLabel: "rear"), .back)
        XCTAssertEqual(ImageSheet.slot(forLabel: "Right"), .right)
        XCTAssertNil(ImageSheet.slot(forLabel: "Frontier"))          // whole words only
        XCTAssertNil(ImageSheet.slot(forLabel: "front and back"))    // ambiguous
        XCTAssertNil(ImageSheet.slot(forLabel: "Figure 1"))
    }

    /// Synthetic 2×2 sheet: a white background with a dark object of a different size in each cell
    /// plus a thin frame line around each cell. Each extracted view must be a tight cut-out of its
    /// own cell's object (frame line and background removed, aspect ratio kept).
    func testSplitWithExplicitOrderCutsOutEachObject() throws {
        let w = 400, h = 400
        let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        let sizes = [(60, 120), (80, 100), (40, 140), (100, 60)]       // reading order (top-left first)
        for (i, s) in sizes.enumerated() {
            let cx = (i % 2) * 200, cyTop = (i / 2) * 200
            let cell = CGRect(x: cx, y: h - cyTop - 200, width: 200, height: 200)   // CG is y-up
            ctx.setStrokeColor(CGColor(red: 0.6, green: 0.6, blue: 0.6, alpha: 1))
            ctx.setLineWidth(2)
            ctx.stroke(cell.insetBy(dx: 3, dy: 3))
            ctx.setFillColor(CGColor(red: 0.15, green: 0.2, blue: 0.5, alpha: 1))
            ctx.fill(CGRect(x: cell.midX - CGFloat(s.0) / 2, y: cell.midY - CGFloat(s.1) / 2,
                            width: CGFloat(s.0), height: CGFloat(s.1)))
        }
        let sheet = ctx.makeImage()!
        let split = try ImageSheet.split(image: sheet, layout: .grid2x2,
                                         order: [.back, .front, .right, .left], ocr: false)
        XCTAssertEqual(split.views.map(\.slot).sorted(), [.front, .left, .back, .right])
        let bySlot = Dictionary(uniqueKeysWithValues: split.views.map { ($0.slot, $0.image) })
        for (slot, s) in zip([ViewSlot.back, .front, .right, .left], sizes) {
            let img = try XCTUnwrap(bySlot[slot])
            let aspect = Double(img.width) / Double(img.height), want = Double(s.0) / Double(s.1)
            XCTAssertEqual(aspect, want, accuracy: 0.12, "\(slot.name): \(img.width)x\(img.height)")
            XCTAssertLessThan(img.width, 150, "\(slot.name) crop kept the cell frame")
        }
    }

    func testReadConfigStripsCommentsOutsideQuotes() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("mvcfg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let text = """
        model:
          params:
            depth: 8
            depth_single_blocks: 16
            num_latents: 512
        conditioner:
          params:
            type: "Dino#ImageEncoderMV" # trailing comment
        """
        try text.write(to: dir.appendingPathComponent("config.yaml"), atomically: true, encoding: .utf8)
        let cfg = ShapeGenerator.readConfig(dir.appendingPathComponent("model.fp16.safetensors"))
        XCTAssertEqual(cfg?.conditioner, "Dino#ImageEncoderMV")
        XCTAssertEqual(ShapeGenerator.stripComment("front # note"), "front ")
        XCTAssertEqual(ShapeGenerator.stripComment("'a # b' # note"), "'a # b' ")
    }

    func testUnquoteScalars() {
        XCTAssertEqual(ShapeGenerator.unquote("\"DinoImageEncoderMV\""), "DinoImageEncoderMV")
        XCTAssertEqual(ShapeGenerator.unquote("'true'"), "true")
        XCTAssertEqual(ShapeGenerator.unquote("\"mixed'"), "\"mixed'")
        XCTAssertEqual(ShapeGenerator.unquote("\""), "\"")
        XCTAssertEqual(ShapeGenerator.unquote("plain"), "plain")
    }

    func testReadConfigUnquotesGuidanceEmbed() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("mvcfgq-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let text = "depth: 8\ndepth_single_blocks: 16\nnum_latents: 512\nguidance_embed: \"true\"\ntype: \"DinoImageEncoderMV\"\n"
        try text.write(to: dir.appendingPathComponent("config.yaml"), atomically: true, encoding: .utf8)
        let cfg = ShapeGenerator.readConfig(dir.appendingPathComponent("model.fp16.safetensors"))
        XCTAssertEqual(cfg?.guidanceEmbed, true)
        XCTAssertEqual(cfg?.conditioner, "DinoImageEncoderMV")
    }

    func testExtractIgnoresNullAndNonFiniteExclusionRects() {
        let ctx = CGContext(data: nil, width: 100, height: 100, bitsPerComponent: 8, bytesPerRow: 0,
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1)); ctx.fill(CGRect(x: 0, y: 0, width: 100, height: 100))
        ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1)); ctx.fill(CGRect(x: 30, y: 25, width: 40, height: 50))
        let img = ctx.makeImage()!
        let bad = [CGRect.null, CGRect(x: CGFloat.infinity, y: 0, width: 10, height: 10),
                   CGRect(x: 1e30, y: -1e30, width: 1, height: 1), CGRect(x: 5, y: 5, width: 0, height: 4)]
        let out = ImageSheet.extract(from: img, crop: CGRect(x: 0, y: 0, width: 100, height: 100),
                                     excluding: bad, useVisionFallback: false)
        XCTAssertNotNil(out)
    }

    func testCheckpointMissingConditionerKeyIsRejected() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("nocond-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let names = ["model.latent_in.weight", "model.final_layer.linear.weight",
                     "model.double_blocks.7.img_attn.qkv.weight", "model.single_blocks.15.linear1.weight",
                     "vae.post_kl.weight", "vae.geo_decoder.query_proj.weight",
                     "vae.transformer.resblocks.0.attn.c_qkv.weight"]
        var entries: [String] = []
        for (i, n) in names.enumerated() {
            entries.append("\"\(n)\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[\(i * 2),\(i * 2 + 2)]}")
        }
        let header = "{" + entries.joined(separator: ",") + "}"
        let padded = header + String(repeating: " ", count: (8 - header.utf8.count % 8) % 8)
        var data = Data()
        var len = UInt64(padded.utf8.count).littleEndian
        withUnsafeBytes(of: &len) { data.append(contentsOf: $0) }
        data.append(Data(padded.utf8))
        data.append(Data(count: names.count * 2))
        let url = dir.appendingPathComponent("model.fp16.safetensors")
        try data.write(to: url)
        XCTAssertThrowsError(try ShapeGenerator(weightsURL: url)) {
            guard case ShapeCheckpointError.invalid(_, let missing) = $0 else {
                return XCTFail("expected ShapeCheckpointError, got \($0)")
            }
            XCTAssertEqual(missing.count, 1)
            XCTAssertTrue(missing.first?.hasSuffix("patch_embeddings.projection.weight") ?? false)
        }
    }

    func testSplitHonoursCancellation() {
        let ctx = CGContext(data: nil, width: 400, height: 100, bitsPerComponent: 8, bytesPerRow: 0,
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1)); ctx.fill(CGRect(x: 0, y: 0, width: 400, height: 100))
        ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        for i in 0 ..< 4 { ctx.fill(CGRect(x: i * 100 + 35, y: 25, width: 30, height: 50)) }
        let sheet = ctx.makeImage()!
        var polls = 0
        XCTAssertThrowsError(try ImageSheet.split(image: sheet, layout: .row1x4,
                                                 order: [.front, .left, .back, .right], ocr: false,
                                                 isCancelled: { polls += 1; return polls > 1 })) {
            XCTAssertTrue($0 is CancellationError)
        }
        XCTAssertEqual(polls, 2)
    }

    func testExtractDownscalesLargeCellForAnalysis() throws {
        let w = 2200, h = 1000
        let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1)); ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        ctx.setFillColor(CGColor(red: 0.2, green: 0.3, blue: 0.6, alpha: 1))
        ctx.fill(CGRect(x: 900, y: 400, width: 400, height: 200))
        let sheet = ctx.makeImage()!
        let cut = try XCTUnwrap(ImageSheet.extract(from: sheet, crop: CGRect(x: 0, y: 0, width: w, height: h),
                                                   useVisionFallback: false))
        XCTAssertLessThanOrEqual(max(cut.width, cut.height), 2048)
        XCTAssertEqual(Double(cut.width) / Double(cut.height), 2.0, accuracy: 0.25)
    }

    func testInvalidCheckpointThrowsShapeCheckpointError() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("badcp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let header = "{\"__metadata__\":{}}"
        let padded = header + String(repeating: " ", count: (8 - header.utf8.count % 8) % 8)
        var data = Data()
        var len = UInt64(padded.utf8.count).littleEndian
        withUnsafeBytes(of: &len) { data.append(contentsOf: $0) }
        data.append(Data(padded.utf8))
        let url = dir.appendingPathComponent("model.fp16.safetensors")
        try data.write(to: url)
        XCTAssertThrowsError(try ShapeGenerator(weightsURL: url)) {
            guard case ShapeCheckpointError.invalid = $0 else {
                return XCTFail("expected ShapeCheckpointError, got \($0)")
            }
        }
    }

    func testUnlabeledSheetWithoutOrderNeedsOrder() {
        let ctx = CGContext(data: nil, width: 400, height: 100, bitsPerComponent: 8, bytesPerRow: 0,
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1)); ctx.fill(CGRect(x: 0, y: 0, width: 400, height: 100))
        ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        for i in 0 ..< 4 { ctx.fill(CGRect(x: i * 100 + 35, y: 25, width: 30, height: 50)) }
        XCTAssertThrowsError(try ImageSheet.split(image: ctx.makeImage()!, layout: .row1x4, order: nil, ocr: true)) {
            guard case SheetError.orderNeeded = $0 else { return XCTFail("expected orderNeeded, got \($0)") }
        }
    }

    // MARK: checkpoint parity (official PyTorch dump)

    private func mvWeights() throws -> URL {
        let base = ProcessInfo.processInfo.environment["HY3D_SHAPE_MV"]
            ?? (FixtureStore().dir as NSString).appendingPathComponent("shape-mv")
        let file = (base as NSString).appendingPathComponent("model.fp16.safetensors")
        guard FileManager.default.fileExists(atPath: file) else { throw XCTSkip("mv weights not present: \(file)") }
        return URL(fileURLWithPath: file)
    }

    // fp16 (the shipping dtype; fp32 needs ~10 GB, see `hy3d parity-mv` for the fp32 panel):
    // conditioning on the official preprocessed pixels: cos ≥ 0.9999 (measured 0.9999942)
    // DiT forward on the official inputs: cos ≥ 0.9999 (measured 0.9999954)
    func testMultiViewConditioningAndDiTParity() throws {
        let f = try FixtureStore().require("shape_mv_fixture.safetensors")
        let gen = try ShapeGenerator(weightsURL: try mvWeights(), dtype: .float16)
        XCTAssertTrue(gen.isMultiView)
        let idx = f["view_idxs"]!.asArray(Int32.self)
        var views: [(slot: ViewSlot, pixels: MLXArray)] = []
        for (i, v) in idx.enumerated() { views.append((ViewSlot(rawValue: Int(v))!, f["pixels_\(i)"]!.asType(.float16))) }
        let cond = try XCTUnwrap(try gen.conditioner().encodeViews(views))
        let cc = Metric.cosine(cond, f["cond"]!)
        XCTAssertGreaterThanOrEqual(cc, 0.9999, "mv cond cosine \(cc)")
        let h = { (k: String) in f[k]!.asType(.float16) }
        let v = gen.dit(h("x"), f["t"]!, h("cond"), guidance: f["guidance"]!)   // as `hy3d parity-mv --dtype fp16`
        let cd = Metric.cosine(v, f["v"]!)
        XCTAssertGreaterThanOrEqual(cd, 0.9999, "mv DiT cosine \(cd)")
    }
}
