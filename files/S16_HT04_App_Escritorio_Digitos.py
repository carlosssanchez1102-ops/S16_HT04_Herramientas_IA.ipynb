"""App de escritorio: clasifica un dígito escrito en papel (cámara web o foto) con OpenCV + modelo TFLite int8."""
import argparse, time, cv2, numpy as np
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tensorflow.lite import Interpreter

def preprocesar(bgr):
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    pts = cv2.findNonZero(b)
    if pts is None:
        return np.zeros((28, 28), np.float32)
    x, y, w, h = cv2.boundingRect(pts)
    t = b[y:y + h, x:x + w]
    k = 20.0 / max(w, h)
    t = cv2.resize(t, (max(1, int(w * k)), max(1, int(h * k))))
    lienzo = np.zeros((28, 28), np.uint8)
    oy, ox = (28 - t.shape[0]) // 2, (28 - t.shape[1]) // 2
    lienzo[oy:oy + t.shape[0], ox:ox + t.shape[1]] = t
    return lienzo.astype(np.float32) / 255.0

class Clasificador:
    def __init__(self, ruta):
        self.it = Interpreter(model_path=ruta)
        self.it.allocate_tensors()
        self.e = self.it.get_input_details()[0]
        self.s = self.it.get_output_details()[0]

    def predecir(self, x28):
        esc, cero = self.e["quantization"]
        xq = np.round(x28[None, :, :, None] / esc + cero).astype(np.int8)
        t0 = time.perf_counter()
        self.it.set_tensor(self.e["index"], xq)
        self.it.invoke()
        ms = 1000 * (time.perf_counter() - t0)
        sal = self.it.get_tensor(self.s["index"])[0].astype(np.float32)
        es, cs = self.s["quantization"]
        p = (sal - cs) * es
        return int(np.argmax(p)), float(p.max()), ms

def anotar(frame, clf, roi):
    x, y, w, h = roi
    pred, conf, ms = clf.predecir(preprocesar(frame[y:y + h, x:x + w]))
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(frame, f"{pred} ({conf*100:.0f}%) {ms:.1f} ms", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--imagen")
    ap.add_argument("--camara", default="0", help="Índice de cámara o URL HTTP, por ejemplo http://192.168.1.20:8080/video")
    a = ap.parse_args()
    clf = Clasificador(a.modelo)
    if a.imagen:
        f = cv2.imread(a.imagen)
        h, w = f.shape[:2]; l = min(h, w) // 2
        roi = ((w - l) // 2, (h - l) // 2, l, l)
        cv2.imwrite("resultado.jpg", anotar(f, clf, roi))
        print("Guardado resultado.jpg")
        return
    try:
        camara = int(a.camara)
    except ValueError:
        camara = a.camara
    cap = cv2.VideoCapture(camara)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]; l = min(h, w) // 2
        cv2.imshow("HT-04 Digitos (q para salir)", anotar(f, clf, ((w - l) // 2, (h - l) // 2, l, l)))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
