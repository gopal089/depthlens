//
//  ContentView.swift
//  DepthLens
//
//  Shows the 3D scene we generated from a single photo (home_office.usdz)
//  inside the app's volume, and lets you spin it by dragging.
//

import SwiftUI     // Apple's UI framework: views, layout, state, gestures
import RealityKit  // Apple's 3D engine: provides Model3D, which loads and draws .usdz files

struct ContentView: View {

    // How far the model is turned right now (around the vertical / Y axis).
    @State private var angle: Angle = .zero

    // The angle when the current drag started, so each new drag continues
    // from where the last one stopped instead of snapping back to 0.
    @State private var angleAtDragStart: Angle = .zero

    var body: some View {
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
                VStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle")
                        .font(.largeTitle)
                    Text("Could not load home_office.usdz")
                        .font(.headline)
                    Text(error.localizedDescription)
                        .font(.caption)
                        .multilineTextAlignment(.center)
                }
                .padding()
                .glassBackgroundEffect()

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
        // Step 6 Part B, stage (a): when the view appears, run the Core ML depth
        // model on the bundled photo once and print the results to the console.
        // The heavy work happens inside the DepthEstimator actor, off the main thread.
        .task {
            await DepthSelfCheck.run()
        }
    }
}

#Preview(windowStyle: .volumetric) {
    ContentView()
}
