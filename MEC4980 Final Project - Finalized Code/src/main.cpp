#include <Arduino.h>
#include <ESP32Servo.h>
#include "esp_camera.h"

// ============================================================
// SERVO SETTINGS
// ============================================================

#define SERVO_PIN 9

#define SERVO_CLOSED_ANGLE 0
#define SERVO_OPEN_ANGLE 90

const unsigned long TRAPDOOR_OPEN_TIME = 1500;
const unsigned long DICE_SETTLE_TIME = 2000;

Servo trapdoorServo;


// ============================================================
// CAMERA INITIALIZATION
// ============================================================

bool initializeCamera() {

    camera_config_t config = {};

    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;

    config.pin_d0 = 15;
    config.pin_d1 = 17;
    config.pin_d2 = 18;
    config.pin_d3 = 16;
    config.pin_d4 = 14;
    config.pin_d5 = 12;
    config.pin_d6 = 11;
    config.pin_d7 = 48;

    config.pin_xclk = 10;
    config.pin_pclk = 13;
    config.pin_vsync = 38;
    config.pin_href = 47;

    config.pin_sccb_sda = 40;
    config.pin_sccb_scl = 39;

    config.pin_pwdn = -1;
    config.pin_reset = -1;

    config.xclk_freq_hz = 20000000;

    config.pixel_format = PIXFORMAT_JPEG;
    config.frame_size = FRAMESIZE_QVGA;
    config.jpeg_quality = 12;
    config.fb_count = 1;

    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    config.fb_location = CAMERA_FB_IN_PSRAM;

    esp_err_t error = esp_camera_init(&config);

    if (error != ESP_OK) {

        Serial.print("Camera initialization failed: 0x");
        Serial.println(error, HEX);

        return false;
    }

    sensor_t *sensor = esp_camera_sensor_get();

    if (sensor != nullptr) {

        sensor->set_brightness(sensor, 0);
        sensor->set_contrast(sensor, 1);
        sensor->set_saturation(sensor, 0);
    }

    Serial.println("Camera initialized successfully.");

    return true;
}


// ============================================================
// SERVO INITIALIZATION
// ============================================================

void initializeServo() {

    trapdoorServo.setPeriodHertz(50);

    trapdoorServo.attach(
        SERVO_PIN,
        500,
        2400
    );

    trapdoorServo.write(
        SERVO_CLOSED_ANGLE
    );

    delay(500);

    Serial.println("Servo initialized.");
}


// ============================================================
// TRAPDOOR OPERATION
// ============================================================

void openTrapdoor() {

    trapdoorServo.write(
        SERVO_OPEN_ANGLE
    );

    delay(TRAPDOOR_OPEN_TIME);

    trapdoorServo.write(
        SERVO_CLOSED_ANGLE
    );

    Serial.println("Trapdoor closed.");
}


void closeTrapdoor() {

    trapdoorServo.write(
        SERVO_CLOSED_ANGLE
    );

    Serial.println("Trapdoor manually closed.");
}


void manualOpenTrapdoor() {

    trapdoorServo.write(
        SERVO_OPEN_ANGLE
    );

    Serial.println("Trapdoor manually opened.");
}


// ============================================================
// CAMERA IMAGE CAPTURE AND SERIAL TRANSFER
// ============================================================

bool captureAndSendImage() {

    Serial.println("Capturing camera image...");

    // Discard an old frame if one is available.
    camera_fb_t *oldFrame = esp_camera_fb_get();

    if (oldFrame != nullptr) {
        esp_camera_fb_return(oldFrame);
    }

    delay(200);

    camera_fb_t *frame = esp_camera_fb_get();

    if (frame == nullptr) {

        Serial.println("Camera capture failed.");

        return false;
    }

    if (frame->format != PIXFORMAT_JPEG) {

        Serial.println("Image is not JPEG format.");

        esp_camera_fb_return(frame);

        return false;
    }

    // Send image header.
    Serial.print("IMG:");
    Serial.println(frame->len);

    // Send the exact JPEG byte count.
    Serial.write(
        frame->buf,
        frame->len
    );

    Serial.flush();

    esp_camera_fb_return(frame);

    Serial.println();
    Serial.println("IMAGE_SENT");

    return true;
}


// ============================================================
// COMPLETE DICE ROLL SEQUENCE
// ============================================================

void performDiceRoll() {

    Serial.println("Starting dice roll.");

    // Open and close trapdoor.
    openTrapdoor();

    // Wait for dice to settle.
    Serial.println("Waiting for dice to settle.");

    delay(DICE_SETTLE_TIME);

    // Capture and send image.
    captureAndSendImage();

    Serial.println("Dice roll sequence complete.");
}


// ============================================================
// SETUP
// ============================================================

void setup() {

    Serial.begin(921600);

    delay(2000);

    Serial.println();
    Serial.println("XIAO Dice Camera System Starting.");

    initializeServo();

    if (!initializeCamera()) {

        Serial.println(
            "WARNING: Camera failed to initialize."
        );
    }

    Serial.println("System ready.");
}


// ============================================================
// MAIN LOOP
// ============================================================

void loop() {

    if (Serial.available()) {

        String command = Serial.readStringUntil('\n');

        command.trim();

        if (command == "r") {

            performDiceRoll();

        }

        else if (command == "o") {

            manualOpenTrapdoor();

        }

        else if (command == "c") {

            closeTrapdoor();

        }

        else {

            Serial.println("Unknown command.");
        }
    }
}