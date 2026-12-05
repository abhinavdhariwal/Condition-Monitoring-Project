#include <Wire.h>
#include "MPU6050.h"

// ESP32-C3 Super Mini wiring used in this project
const int SDA_PIN = 4;
const int SCL_PIN = 5;
const int ENA_PIN = 6;  // L298N ENA; remove ENA jumper
const int IN1_PIN = 7;
const int IN2_PIN = 10;

const uint32_t SAMPLE_INTERVAL_US = 10000; // 100 Hz
MPU6050 mpu;
uint32_t nextSample = 0;
int speedPercent = 0;

void setMotorSpeed(int percent) {
  percent = constrain(percent, 0, 100);
  speedPercent = percent;
  digitalWrite(IN1_PIN, HIGH);
  digitalWrite(IN2_PIN, LOW);
  ledcWrite(ENA_PIN, map(percent, 0, 100, 0, 255));
}

void setup() {
  Serial.begin(115200);
  delay(1200);

  pinMode(IN1_PIN, OUTPUT);
  pinMode(IN2_PIN, OUTPUT);
  digitalWrite(IN1_PIN, LOW);
  digitalWrite(IN2_PIN, LOW);

  // Arduino-ESP32 core 3.x LEDC API
  ledcAttach(ENA_PIN, 20000, 8);
  ledcWrite(ENA_PIN, 0);

  Wire.begin(SDA_PIN, SCL_PIN);
  mpu.initialize();
  mpu.setFullScaleAccelRange(MPU6050_ACCEL_FS_16);

  if (!mpu.testConnection()) {
    Serial.println("ERROR: MPU6050 connection failed. Check SDA/SCL/VCC/GND.");
    while (true) delay(1000);
  }

  Serial.println("MPU6050 connected.");
  Serial.println("Enter motor speed from 0 to 100, then press Enter.");
  while (!Serial.available()) delay(10);
  speedPercent = constrain(Serial.readStringUntil('\n').toInt(), 0, 100);
  setMotorSpeed(speedPercent);

  Serial.println("Time_ms,Speed_percent,Accel_X,Accel_Y,Accel_Z");
  nextSample = micros();
}

void loop() {
  if (Serial.available()) {
    String input = Serial.readStringUntil('\n');
    int requested = input.toInt();
    if (requested >= 0 && requested <= 100) {
      setMotorSpeed(requested);
    }
  }

  uint32_t now = micros();
  if ((int32_t)(now - nextSample) >= 0) {
    nextSample += SAMPLE_INTERVAL_US;

    int16_t ax, ay, az, gx, gy, gz;
    mpu.getMotion6(&ax, &ay, &az, &gx, &gy, &gz);

    // MPU6050 +/-16 g sensitivity = 2048 LSB/g
    const float G_TO_MS2 = 9.80665f;
    float x = (ax / 2048.0f) * G_TO_MS2;
    float y = (ay / 2048.0f) * G_TO_MS2;
    float z = (az / 2048.0f) * G_TO_MS2;

    Serial.print(millis());
    Serial.print(",");
    Serial.print(speedPercent);
    Serial.print(",");
    Serial.print(x, 4);
    Serial.print(",");
    Serial.print(y, 4);
    Serial.print(",");
    Serial.println(z, 4);
  }
}
