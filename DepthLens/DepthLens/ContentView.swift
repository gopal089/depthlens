//
//  ContentView.swift
//  DepthLens
//
//  Shows a 3D scene made from a single photo inside the app's volume, and lets you
//  spin it by dragging. A switch at the bottom chooses between:
//    - "Generated (Core ML)": made inside the app (GeneratedScene.swift)
//    - "Prebuilt .usdz":      home_office.usdz, made by the Python pipeline (Step 3)
//
//  Launch arguments (handy for testing from the command line):
//    -prebuilt    start on the prebuilt .usdz
//    -selfCheck   (Debug builds only) also print depth/mesh stats to the console
//

import SwiftUI     // Apple's UI framework: views, layout, state, gestures
import RealityKit  // Apple's 3D engine: Model3D (.usdz files), RealityView (our own entities)

/// Which scene the volume shows.
enum SceneSource: String, CaseIterable, Identifiable {
    case generated = "Generated (Core ML)"
    case prebuilt = "Prebuilt .usdz"
    var id: Self { self }
}

struct ContentView: View {

    @State private var source: SceneSource =
        ProcessInfo.processInfo.arguments.contains("-prebuilt") ? .prebuilt : .generated

    // The in-app pipeline (photo -> Core ML depth -> mesh). Runs once.
    @State private var generated = GeneratedScene()

    // How far the model is turned right now (around the vertical / Y axis).
    @State private var angle: Angle = .zero

    // The angle when the current drag started, so each new drag continues
    // from where the last one stopped instead of snapping back to 0.
    @State private var angleAtDragStart: Angle = .zero

    var body: some View {
        Group {
            switch source {
            case .generated: generatedView
            case .prebuilt: prebuiltView
            }
        }
        .toolbar {
            ToolbarItemGroup(placement: .bottomOrnament) {
                VStack(spacing: 6) {
                    Picker("Scene", selection: $source) {
                        ForEach(SceneSource.allCases) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    if source == .generated, !generated.statusText.isEmpty {
                        Text(generated.statusText)
                            .font(.caption)
                            .multilineTextAlignment(.center)
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
        // Start the in-app pipeline as soon as the view appears (whichever scene is
        // shown), so switching to "Generated" is instant once it is ready.
        .task { await generated.buildIfNeeded() }
        #if DEBUG
        // Debug builds only, and only with the -selfCheck launch argument:
        // print the stage (a)/(b) numbers to the console. Normal launches skip it.
        .task {
            if ProcessInfo.processInfo.arguments.contains("-selfCheck") {
                await DepthSelfCheck.run()
            }
        }
        #endif
    }

    // MARK: - Generated scene (RealityView)

    private var generatedView: some View {
        // GeometryReader3D tells us how big the volume is, so the mesh can be
        // scaled to fit it (like scaledToFit3D does for the prebuilt model).
        GeometryReader3D { proxy in
            RealityView { content in
                // A "pivot" entity at the centre of the volume. The mesh hangs under it,
                // centred on it, so turning the pivot spins the mesh around its own centre.
                let pivot = Entity()
                pivot.name = "pivot"
                content.add(pivot)
            } update: { content in
                guard let pivot = content.entities.first(where: { $0.name == "pivot" }) else { return }

                // The volume's SIZE, converted from SwiftUI points to RealityKit metres.
                // We only use its size: the converted box came out shifted by half the
                // depth (centre z = +0.118 m for a 0.235 m volume), and centring the mesh
                // there pushed its front out of the volume, where it was clipped. The
                // RealityView's own origin is the centre of the volume, so the pivot
                // stays at (0, 0, 0).
                let volume = content.convert(proxy.frame(in: .local), from: .local, to: .scene)
                pivot.position = .zero

                if let entity = generated.entity {
                    if entity.parent == nil {
                        pivot.addChild(entity)
                        // Input target + collision shape: lets the drag gesture "hit" the mesh.
                        entity.components.set(InputTargetComponent())
                        entity.generateCollisionShapes(recursive: false)
                    }
                    // Shrink to fit the volume in width, height AND depth (90 % to leave
                    // a margin), and move the mesh so its centre sits on the pivot.
                    let fit = 0.9 * min(volume.extents.x / generated.meshExtents.x,
                                        volume.extents.y / generated.meshExtents.y,
                                        volume.extents.z / generated.meshExtents.z)
                    entity.scale = SIMD3(repeating: fit)
                    entity.position = -generated.meshCenter * fit                }
                pivot.orientation = simd_quatf(angle: Float(angle.radians), axis: [0, 1, 0])
            }
            .gesture(
                DragGesture()
                    .targetedToAnyEntity()
                    .onChanged { drag in
                        angle = angleAtDragStart + .degrees(drag.translation.width * 0.5)
                    }
                    .onEnded { _ in
                        angleAtDragStart = angle
                    }
            )
        }
        .overlay {
            switch generated.state {
            case .idle, .working:
                ProgressView(progressText)
            case .failed(let message):
                errorView(title: "Could not build the 3D scene", message: message)
            case .ready:
                EmptyView()
            }
        }
    }

    private var progressText: String {
        if case .working(let step) = generated.state { return step }
        return "Starting…"
    }

    // MARK: - Prebuilt scene (Model3D, unchanged from Step 4)

    private var prebuiltView: some View {
        // Model3D finds "home_office.usdz" inside the app bundle and loads it
        // in the background. `phase` tells us how loading is going.
        Model3D(named: "home_office") { phase in
            switch phase {
            case .empty:
                // Still loading: show a spinner.
                ProgressView("Loading 3D scene…")

            case .success(let model):
                model
                    // The model is ~3 m wide and ~3.7 m tall: far bigger than
                    // the volume. resizable() lets SwiftUI scale it, and
                    // scaledToFit3D() shrinks it (keeping its proportions) until
                    // its bounding box fits the volume in width, height AND depth.
                    // This also CENTRES the bounding box in the volume, which is
                    // what makes the rotation below spin around the model's own
                    // centre rather than its far-away origin.
                    .resizable()
                    .scaledToFit3D()

            case .failure(let error):
                // Loading failed (e.g. the file is missing from the bundle).
                errorView(title: "Could not load home_office.usdz", message: error.localizedDescription)

            @unknown default:
                // Future loading states Apple might add: show nothing.
                EmptyView()
            }
        }
        // Turn the whole view around the vertical (Y) axis. A view rotates
        // around its own centre by default (anchor: .center), and because the
        // model was centred in the view above, that centre IS the model's centre.
        .rotation3DEffect(angle, axis: .y, anchor: .center)
        // Dragging left/right changes the angle: 1 point of drag = 0.5 degrees.
        .gesture(
            DragGesture()
                .onChanged { drag in
                    angle = angleAtDragStart + .degrees(drag.translation.width * 0.5)
                }
                .onEnded { _ in
                    angleAtDragStart = angle
                }
        )
    }

    private func errorView(title: String, message: String) -> some View {
        VStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle")
                .font(.largeTitle)
            Text(title)
                .font(.headline)
            Text(message)
                .font(.caption)
                .multilineTextAlignment(.center)
        }
        .padding()
        .glassBackgroundEffect()
    }
}

#Preview(windowStyle: .volumetric) {
    ContentView()
}
