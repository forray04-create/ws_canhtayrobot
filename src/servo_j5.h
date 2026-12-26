/*
  JOINT 5: hobby servo MG996 on GPIO12, turns the suction tool about its own axis.

  Angle = servo angle, 90 = middle. The tool axis is vertical while BETA = 0, so joint 5 turns the part
  about the vertical and moves neither X, Y nor Z of the tool.

    J5            status
    J5 <deg>      turn there (first use after a restart: pulses start at 90, the servo jumps to it)
    J5 MOVE <d>   relative to the last target
    J5 SPEED <d>  deg/s, 5..180
    J5 OFF        no pulses, the servo is free; pulses start again at the last angle
    J5 HOLD <ON|OFF>  OFF = pulses only while turning: less twitching by noise, but no holding torque

  Every command is answered with one status line, sent again when the servo has arrived:
    [J5] angle=90.0 target=90.0 busy=0 on=1 range=[45.0, 135.0]
  The servo reports nothing back: `angle` is what it was told, not what was measured.

  There is no mechanical stop and the hose and wires turn with the tool. So the limits are checked twice: a
  command outside them is refused, and write() never sends a pulse outside them whatever it is asked for.

  No pulses at boot. GPIO12 is a strapping pin: it must not be pulled HIGH while the ESP32 starts.
  Without pulses the pin is driven LOW, not left open: noise on an open signal wire can turn the servo.
*/
#pragma once
#include <Arduino.h>
#include <esp_timer.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef J5_PIN
#define J5_PIN 12
#endif

class ServoJ5 {
  static constexpr int PIN=J5_PIN, CHANNEL=0, PWM_HZ=50, PWM_BITS=16;
  static constexpr float US_AT_0=500, US_AT_180=2500, HOME_DEG=90;
  static constexpr float MIN_DEG=45, MAX_DEG=135;    // keep camera/robot/arm.py J5_MIN / J5_MAX equal to these
  static constexpr uint32_t STEP_MS=20;
  static constexpr uint32_t START_MS=800, SETTLE_MS=300; // first jump to 90; the servo lags behind its pulses

  portMUX_TYPE mux=portMUX_INITIALIZER_UNLOCKED;
  esp_timer_handle_t timer=nullptr;
  // Shared with the timer, which keeps the motion even while loop() waits for RS485.
  float angle=HOME_DEG, target=HOME_DEG, speed=45;
  uint32_t waitMs=0;                                  // still to wait: before the first turn / after the last
  bool on=false, wasBusy=false, keep=true;            // keep: pulses go on after the arrival

  static uint32_t duty(float deg){
    return uint32_t((US_AT_0+deg*(US_AT_180-US_AT_0)/180)*float(1UL<<PWM_BITS)*PWM_HZ/1000000);
  }
  static void write(float deg){
    deg=deg>=MIN_DEG?(deg<=MAX_DEG?deg:MAX_DEG):MIN_DEG;
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(PIN,duty(deg));
#else
    ledcWrite(CHANNEL,duty(deg));
#endif
  }
  static void onTimer(void*self){static_cast<ServoJ5*>(self)->step();}
  void step(){
    bool turn=false;float a=0;
    portENTER_CRITICAL(&mux);
    if(on){
      if(angle!=target&&!waitMs){
        const float d=speed*STEP_MS/1000;
        angle=fabsf(target-angle)<=d?target:angle+(target>angle?d:-d);
        if(angle==target)waitMs=SETTLE_MS;
        turn=true;a=angle;
      }else if(waitMs)waitMs=waitMs>STEP_MS?waitMs-STEP_MS:0;
    }
    portEXIT_CRITICAL(&mux);
    if(turn)write(a);
  }
  bool pulsesOn(){
    if(on)return true;
    if(!timer){
      esp_timer_create_args_t args={};args.callback=&ServoJ5::onTimer;args.arg=this;args.name="j5";
      if(esp_timer_create(&args,&timer)!=ESP_OK||esp_timer_start_periodic(timer,STEP_MS*1000)!=ESP_OK){
        Serial.println("[J5] cannot start timer");return false;
      }
    }
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcAttach(PIN,PWM_HZ,PWM_BITS);write(angle);
#else
    ledcSetup(CHANNEL,PWM_HZ,PWM_BITS);write(angle);ledcAttachPin(PIN,CHANNEL);
#endif
    portENTER_CRITICAL(&mux);
    target=angle;waitMs=START_MS;on=true;
    portEXIT_CRITICAL(&mux);
    return true;
  }
  void pulsesOff(){
    if(!on)return;
    portENTER_CRITICAL(&mux);on=false;target=angle;waitMs=0;portEXIT_CRITICAL(&mux);
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcDetach(PIN);
#else
    ledcDetachPin(PIN);
#endif
    quiet();
  }
  static void quiet(){digitalWrite(PIN,LOW);pinMode(PIN,OUTPUT);digitalWrite(PIN,LOW);}
  static bool number(const char*s,float&v){
    if(!s||!*s)return false;
    char*end=nullptr;v=strtof(s,&end);return end&&!*end&&isfinite(v);
  }
  void turnTo(float deg){
    if(deg<MIN_DEG-0.001f||deg>MAX_DEG+0.001f){
      Serial.printf("[J5] REFUSED %.1f: outside [%.1f, %.1f]\n",deg,MIN_DEG,MAX_DEG);return;
    }
    if(!pulsesOn())return;
    portENTER_CRITICAL(&mux);target=deg;portEXIT_CRITICAL(&mux);
    wasBusy=busy();status();
  }
public:
  void begin(){quiet();}
  bool busy(){
    portENTER_CRITICAL(&mux);const bool b=on&&(angle!=target||waitMs);portEXIT_CRITICAL(&mux);return b;
  }
  void status(){
    portENTER_CRITICAL(&mux);
    const float a=angle,t=target;const bool o=on,b=on&&(angle!=target||waitMs);
    portEXIT_CRITICAL(&mux);
    Serial.printf("[J5] angle=%.1f target=%.1f busy=%d on=%d range=[%.1f, %.1f]\n",a,t,b,o,MIN_DEG,MAX_DEG);
  }
  // STOP / ESTOP: stay where it is, with holding torque.
  void hold(){portENTER_CRITICAL(&mux);target=angle;portEXIT_CRITICAL(&mux);}
  // From loop(): reports the arrival.
  void tick(){
    const bool b=busy();
    if(wasBusy&&!b){status();if(!keep)pulsesOff();}
    wasBusy=b;
  }
  // True when the line was for joint 5.
  bool command(const char*line){
    if(strncmp(line,"J5",2)||(line[2]&&line[2]!=' '))return false;
    char buf[40];strncpy(buf,line+2,sizeof(buf)-1);buf[sizeof(buf)-1]=0;
    char*a=strtok(buf," "),*b=strtok(nullptr," "),*more=strtok(nullptr," ");
    float v;
    if(!a)status();
    else if(!b&&!strcmp(a,"OFF")){pulsesOff();status();}
    else if(!b&&number(a,v))turnTo(v);
    else if(b&&!more&&!strcmp(a,"HOLD")&&(!strcmp(b,"ON")||!strcmp(b,"OFF"))){
      keep=b[1]=='N';Serial.printf("[J5] hold %s\n",b);
    }
    else if(b&&!more&&!strcmp(a,"MOVE")&&number(b,v))turnTo(target+v);
    else if(b&&!more&&!strcmp(a,"SPEED")&&number(b,v)&&v>=5&&v<=180){
      portENTER_CRITICAL(&mux);speed=v;portEXIT_CRITICAL(&mux);
      Serial.printf("[J5] speed %.0f deg/s\n",v);
    }else Serial.println("[INPUT] J5 | J5 <deg> | J5 MOVE <deg> | J5 SPEED <5..180> | J5 OFF | J5 HOLD <ON|OFF>");
    return true;
  }
};
