/*
  servo_sorter.ino  -  Servo sorting gate for the Fruit Ripeness project
  (webcam version: the colour sensing is done by the laptop webcam + Python,
  the Arduino only receives the predicted class and moves the servo).

  Wiring (SG90 / MG90S micro servo):
     Servo brown/black  -> Arduino GND
     Servo red          -> Arduino 5V   (use an external 5V supply for MG996R,
                                         and connect its GND to Arduino GND)
     Servo orange/yellow-> Arduino pin 9 (PWM)
     Optional LEDs: pin 4 = Unripe (green), pin 5 = Semi-ripe (yellow),
                    pin 6 = Ripe (red), each through a 220 ohm resistor to GND.

  Serial protocol (9600 baud): Python sends one character
     '0' = Unripe    -> servo 30 deg
     '1' = Semi-ripe -> servo 90 deg
     '2' = Ripe      -> servo 150 deg
  The gate stays in position for HOLD_MS, then returns to the home position.
*/

#include <Servo.h>

const int SERVO_PIN = 9;
const int LED_PINS[3]   = {4, 5, 6};
const int ANGLES[3]     = {30, 90, 150};
const char* NAMES[3]    = {"Unripe", "Semi-ripe", "Ripe"};
const int HOME_ANGLE    = 90;
const unsigned long HOLD_MS = 2000;

Servo gate;

void setup() {
  Serial.begin(9600);
  gate.attach(SERVO_PIN);
  gate.write(HOME_ANGLE);
  for (int i = 0; i < 3; i++) {
    pinMode(LED_PINS[i], OUTPUT);
    digitalWrite(LED_PINS[i], LOW);
  }
  Serial.println("READY");
}

void sortFruit(int cls) {
  digitalWrite(LED_PINS[cls], HIGH);
  gate.write(ANGLES[cls]);
  Serial.print("SORTED ");
  Serial.print(NAMES[cls]);
  Serial.print(" angle=");
  Serial.println(ANGLES[cls]);
  delay(HOLD_MS);
  gate.write(HOME_ANGLE);
  digitalWrite(LED_PINS[cls], LOW);
}

void loop() {
  if (Serial.available() > 0) {
    char c = Serial.read();
    if (c >= '0' && c <= '2') {
      sortFruit(c - '0');
    }
  }
}
