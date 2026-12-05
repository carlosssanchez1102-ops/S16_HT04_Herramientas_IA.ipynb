// Sketch de referencia (no se carga en esta tarea): reconoce quieto / golpe / flexion con el IMU.
#include <Arduino_LSM9DS1.h>
#include <TensorFlowLite.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>
#include "model.h"

const int T = 119;
constexpr int kArena = 10 * 1024;
alignas(16) uint8_t arena[kArena];
tflite::MicroMutableOpResolver<4> resolver;
tflite::MicroInterpreter* interprete;
float ventana[T * 6];

void setup() {
  Serial.begin(9600);
  pinMode(LED_BUILTIN, OUTPUT);
  IMU.begin();
  resolver.AddQuantize(); resolver.AddFullyConnected(); resolver.AddSoftmax(); resolver.AddDequantize();
  static tflite::MicroInterpreter si(tflite::GetModel(model), resolver, arena, kArena);
  interprete = &si;
  interprete->AllocateTensors();
}

void loop() {
  for (int i = 0; i < T; i++) {
    float aX, aY, aZ, gX, gY, gZ;
    while (!(IMU.accelerationAvailable() && IMU.gyroscopeAvailable())) {}
    IMU.readAcceleration(aX, aY, aZ); IMU.readGyroscope(gX, gY, gZ);
    ventana[i*6+0] = (aX + 4.0) / 8.0; ventana[i*6+1] = (aY + 4.0) / 8.0; ventana[i*6+2] = (aZ + 4.0) / 8.0;
    ventana[i*6+3] = (gX + 2000.0) / 4000.0; ventana[i*6+4] = (gY + 2000.0) / 4000.0; ventana[i*6+5] = (gZ + 2000.0) / 4000.0;
  }
  for (int i = 0; i < T * 6; i++) interprete->input(0)->data.f[i] = ventana[i];
  interprete->Invoke();
  int k = 0; float mx = 0;
  for (int i = 0; i < 3; i++) if (interprete->output(0)->data.f[i] > mx) { mx = interprete->output(0)->data.f[i]; k = i; }
  digitalWrite(LED_BUILTIN, (mx >= 0.70 && k != 0) ? HIGH : LOW);
  Serial.println(k);
}
