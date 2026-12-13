import NNLabCore
import SwiftUI

/// A square canvas: drag to draw strokes. Every change is classified (coalesced).
struct DrawingCanvas: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        GeometryReader { geometry in
            Canvas { context, _ in
                for stroke in model.allStrokes {
                    var path = Path()
                    if stroke.count == 1 {
                        path.addEllipse(in: CGRect(x: stroke[0].x - 9, y: stroke[0].y - 9, width: 18, height: 18))
                        context.fill(path, with: .color(.white))
                    } else {
                        path.addLines(stroke.map { CGPoint(x: $0.x, y: $0.y) })
                        context.stroke(path, with: .color(.white),
                                       style: StrokeStyle(lineWidth: 18, lineCap: .round, lineJoin: .round))
                    }
                }
            }
            .background(Color.black)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        let p = Point2D(x: value.location.x, y: value.location.y)
                        if model.currentStroke.last != p { model.currentStroke.append(p) }
                        model.canvasSize = (geometry.size.width, geometry.size.height)
                        model.classifyDrawing()
                    }
                    .onEnded { _ in
                        model.strokes.append(model.currentStroke)
                        model.currentStroke = []
                        model.classifyDrawing()
                    }
            )
        }
        .aspectRatio(1, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay {
            if model.allStrokes.isEmpty {
                Text("Draw a digit").foregroundStyle(.white.opacity(0.5)).allowsHitTesting(false)
            }
        }
    }
}
