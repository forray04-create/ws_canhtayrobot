/*
  ESP32 + XY-485 + 4 FASTECH Ezi-SERVO Plus-R STANDARD (FASTECH V6, NOT Modbus)
  UART2: RX=16, TX=17; RS485 bus 115200 8N1; driver IDs = 1,2,3,4.
  Joint 5 (turns the tool about its own axis): MG996 servo on GPIO12, commands J5 ..., see servo_j5.h.
  USB Serial Monitor: 115200 baud. Upload speed / port are configured in platformio.ini.
  ORG optical sensors (3.3V-safe inputs to ESP32):
    ID1 -> GPIO25
    ID2 -> GPIO26
    ID3 -> GPIO27
    ID4 -> GPIO14
  Every driver has 2 independent HARDWARE limits: LIMIT+ and LIMIT-
  connected to that driver's CN1 (NOT to ESP32 GPIO in this sketch).

  SEQUENTIAL SOFTWARE HOMING:
    Order ID2 -> ID3 -> ID4 -> ID1 (HOME_ORDER). Axes already homed (valid zero) are SKIPPED;
    UNHOME <id>|ALL forces re-homing. An axis that STARTS on one LIMIT (e.g. limit=2 = LIMIT-)
    first moves AWAY from it (LIMIT- -> +, LIMIT+ -> -) within ESCAPE budget, then searches ORG.
    An axis that STARTS on ORG backs off against DIR (ESCAPE budget) until ORG is released
    + 3 chunks, then searches ORG in DIR again (zero always latched from the same side).
    Each ID: short relative moves (0x35),
    ORG stable -> request STOP (0x31) -> verify standstill -> clear position (0x56)
    -> verify CMD and ACT zero -> allow next ID to start.
    First HW limit: STOP, reverse only once with limited escape budget;
    other/second limit -> FAULT. Reverse can be blocked by drive alarm.
    Never invoke drive's internal homing (0x33). P20 is not used.

  ALARM DIAGNOSTICS:
    ALARM <id> or ALARM ALL: GetAlarmType (0x2E) plus bitwise flag diagnosis.
    RESET ALARM <id> CONFIRM: manual alarm reset (0x2B), no automatic restart.
    ERROR 0x87: Servo ON refused because a driver alarm is active.

  SAFETY:
    No motion at boot. DIR/BUDGET/ESCAPE (+GEAR/RANGE/SPEED) are fixed defaults (DEF_* table),
    ensure servo ready and limits clear, then ARM and HOME within 15 seconds.
    25ms ORG filtering adds stop latency; verify stop distance mechanically.
    RS485 STOP/ESTOP commands are NOT a hardwired safety E-stop.
    Use a real safety circuit, driver-rated protections, and safe manual recovery.
    Secure backdrivable axes; no automatic Servo OFF or alarm reset.

  ANGLE CONTROL (added; allowed ONLY after HOME COMPLETE, per-axis zero verified):
    Angle 0 deg (+OFFSET) = software zero set at ORG during HOME.
    pulses = (deg - OFFSET) * PPR * GEAR / 360
      PPR  = pulses per MOTOR revolution (driver parameter P0, auto-read at boot:
             P0 1..9 -> 500,1000,1600,2000,3600,5000,6400,7200,10000; P0=0 -> set PPR manually)
      GEAR = motor revolutions per 1 OUTPUT revolution (e.g. reducer 1:50 -> GEAR 50)
    GOTO <id> <deg>   -> MoveSingleAxisAbsPos 0x34 (abs pulse 4B + speed pps 4B)
    MOVE <id> <ddeg>  -> MoveSingleAxisIncPos 0x35 (inc pulse 4B + speed pps 4B)
    Every target is checked against RANGE <id> <min> <max> (must be set by user).
    Speed limited by driver P1 (Axis Max Speed); P5 (Speed Override) must be 100.
    Accel/decel use driver P3/P4. During a move: alarm/limit/servo-off/timeout -> FAULT.

  KINEMATICS (5DOF report, D-H modified; ID1..ID4 = theta1..theta4; theta5 = servo, does not move EE):
    ID1=theta1 base, ID2=theta2 shoulder, ID3=theta3 elbow, ID4=theta4 wrist pitch.
    Firmware angle = model COMMAND angle (0 = model zero pose: arm vertical, tool horizontal)
      cmd = SIGN * pulses / (PPR*GEAR/360) + OFFSET   (DEF_SIGN / DEF_OFFSET, measure on robot!)
    cmd -> D-H: t1=c1, t2=c2+90, t3=c3+phi, t4=c4-phi, phi=atan2(15,137.1)=6.244 deg
    BETA = t2+t3+t4 (D-H): 0 = tool pointing straight down, 90 = tool horizontal.
    XYZ                     -> current EE position (mm) and BETA from ACT angles
    FK <c1> <c2> <c3> <c4>  -> EE pose for given command angles (no motion)
    IK <x> <y> <z> <beta>   -> list solutions, no motion
    GOTOXYZ <x> <y> <z> <beta> -> IK, choose in-RANGE solution closest to current pose, GOTO ALL
*/
#include <Arduino.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <stdlib.h>
#include <stdio.h>
#include <limits.h>
#include "servo_j5.h"

// Geometry from report Table 4.2 (mm). Keep in sync with the CAD / measured robot.
namespace kin {
  constexpr double D0=201.3;    // base -> joint 2 axis height
  constexpr double A1=37.5;     // z1 - z2 offset
  constexpr double D1=160.0;    // joint 2 -> joint 3
  constexpr double D2=137.918;  // joint 3 -> joint 4 (137.1 + 15 mm kink)
  constexpr double LA=40.278;   // d3 component along x4
  constexpr double LB=67.933;   // d3 component along z5
  constexpr double D4=81.0;     // joint 5 -> EE along z5
  constexpr double L=LB+D4;
  constexpr double E=0.205;     // lateral EE offset
  constexpr double RAD=M_PI/180.0, DEG=180.0/M_PI;
  const double PHI_DEG=atan2(15.0,137.1)*DEG; // zero-pose offset of link d2 (6.244 deg)
  constexpr double IK_TOL_MM=0.5;             // FK re-check tolerance for an IK solution
}

class FourAxisSoftwareHome {
  static constexpr uint32_t RS_BAUD=115200;
  static constexpr int RX_PIN=16, TX_PIN=17;
  static constexpr int N_AXES=4;
  static constexpr uint8_t IDS[N_AXES]={1,2,3,4};
  static constexpr int ORG_PINS[N_AXES]={25,26,27,14};
  // Verify polarity at ESP32 PIN. Use safe 3.3V input conditioning.
  static constexpr bool ORG_ACTIVE_HIGH[N_AXES]={true,true,true,true};
  static constexpr uint32_t ORG_FILTER_MS=10;
  static constexpr uint32_t WATCH_MS=500;   // idle: one driver is asked this often
  static constexpr uint32_t POLL_MS=60, RX_TIMEOUT_MS=160;
  static constexpr uint32_t STANDSTILL_MS=250, STOP_TIMEOUT_MS=5000;
  static constexpr uint32_t ARM_WINDOW_MS=15000, HOME_TIMEOUT_MS=600000;
  static constexpr uint32_t LIMIT_RELEASE_MS=180;
  // Per-axis homing chunk / search speed (pulses). Scaled with GEAR so every axis searches at a
  // similar JOINT angle per chunk and deg/s. ID2 = 100*16.8 / 500*16.8 (gear 74.67 vs old 4.44).
  // Verify stopping distance; ensure P2 < SEARCH_PPS <= P1 and P5=100 on each driver.
  //                                              ID1   ID2   ID3   ID4
  static constexpr uint32_t CHUNK_PULSES[4]     ={ 100, 1700,  100,  100 };
  static constexpr uint32_t SEARCH_PPS[4]       ={ 500, 8400,  500,  500 };
  // HOMESPEED <pct> scales SEARCH_PPS until the next reset. The chunk length is not scaled, so the
  // travel past ORG stays limited to one chunk; the zero point may still shift slightly with speed.
  static constexpr uint32_t HOME_PCT_MIN=25, HOME_PCT_MAX=150;
  uint32_t homePct=100;
  uint32_t searchPps(int i) const {return SEARCH_PPS[i]*homePct/100;}
  static constexpr uint32_t MAX_CHUNK_TIMEOUT_MS=7000;
  static constexpr uint32_t POSITION_TOL=10;
  static constexpr uint8_t ORG_BACKOFF_EXTRA_CHUNKS=3; // chunks to continue after ORG released

  static constexpr uint32_t I_LP=0x1, I_LM=0x2;
  static constexpr uint32_t F_ALARM=0x1,F_HLP=0x2,F_HLM=0x4;
  static constexpr uint32_t F_SLP=0x8,F_SLM=0x10,F_ESTOP=0x10000;
  static constexpr uint32_t F_HOMING=0x40000,F_SERVO=0x100000,F_MOVING=0x8000000;
  static constexpr uint32_t F_ERRPOSOVERFLOW=0x80, F_OVERCURRENT=0x100;
  static constexpr uint32_t F_OVERSPEED=0x200, F_POSTRACKING=0x400;
  static constexpr uint32_t F_OVERLOAD=0x800, F_OVERHEAT=0x1000;
  static constexpr uint32_t F_BACKEMF=0x2000, F_MOTORPOWER=0x4000;
  static constexpr uint32_t F_INPOSITION_ERR=0x8000;

  struct Reply { uint8_t status=0xff,data[240]={}; size_t n=0; };
  struct Snapshot {
    uint32_t inputs=0, outputs=0, flags=0;
    int32_t cmd=0,act=0,err=0,vel=0;
  };
  struct Optical {
    bool initialized=false, raw=false, stable=false;
    uint32_t changedAt=0;
  };
  struct Axis {
    int8_t dir=0, currentDir=0;
    uint32_t maxTravel=0, maxEscape=0;
    uint32_t used=0, escapeUsed=0, homeAt=0, segmentAt=0;
    uint32_t stopAt=0, stillAt=0, releasedAt=0;
    uint32_t segmentTimeout=0;
    int32_t target=0, stillPos=0;
    uint32_t firstLimit=0;
    uint8_t limitHits=0;
    bool zero=false;
    bool startEscape=false;   // homing started on a LIMIT -> escaping it first
    bool orgBackoff=false;    // homing started ON ORG -> back off against DIR first
    uint8_t orgClearChunks=0;
  };
  enum Phase:uint8_t { IDLE, SEARCH, STOP_ORG, STOP_LIMIT, ESCAPE, DONE, FAULT };

  // ---------- Angle control configuration / state (per axis) ----------
  static constexpr int32_t MAX_ABS_PULSE=134217727;      // manual: S/W limit range (older FW)
  static constexpr uint32_t MOVE_EXTRA_TIMEOUT_MS=10000; // margin over theoretical move time
  static constexpr uint32_t STALL_MS=4000;               // CMD unchanged this long (before target) -> fault
  struct Motion {
    uint32_t ppr=0;          // 0 = unknown -> must set PPR before moving
    double gear=1.0;         // motor rev per output rev
    double offsetDeg=0.0;    // angle value at home (ORG) position
    int8_t sign=1;           // -1 if driver + direction is opposite to the model's + direction
    double minDeg=0.0, maxDeg=0.0; bool rangeSet=false;
    double speedDeg=30.0;    // output-shaft speed [deg/s]
    bool busy=false;
    int32_t target=0;
    uint32_t startAt=0, timeout=0, lastReport=0;
    int32_t startCmd=0, progressCmd=0;
    uint32_t progressAt=0;
    uint32_t accDecMs=0;
  };
  Motion mv[N_AXES];

  // ================= FIXED DEFAULT SETTINGS (applied at boot) =================
  // Change here if the machine changes. Serial commands can still override them
  // until the next reset.        ID1    ID2    ID3    ID4
  static constexpr int8_t   DEF_DIR[N_AXES]      ={ +1,    -1,    +1,    +1   };
  // ID2 budget/escape in pulses at gear 74.67 (PPR 10000 -> ~2074 pulse/deg): 600000 ~ 289 deg, 300000 ~ 145 deg.
  static constexpr uint32_t DEF_BUDGET[N_AXES]   ={100000,600000,100000,100000};
  static constexpr uint32_t DEF_ESCAPE[N_AXES]   ={ 50000,300000, 50000, 50000};
  // ID1/3/4: pulley 100T (joint) / 16T (motor). ID2: planetary 1:14 x pulley 80T/15T = 74.667.
  static constexpr double   DEF_GEAR[N_AXES]     ={ 6.25, 14.0*80.0/15.0, 6.25, 1};
  // OFFSET = model command angle of the joint at HOME (ORG). SIGN = -1 if the driver's + pulse
  // direction turns the joint opposite to the model's + direction (Fig. 4.1). MEASURE BOTH!
  // At HOME: ID1 = model 0, ID2 = model 0 (ORG moved to the theoretical pose: upper arm vertical;
  // was -30 deg), ID3 = -90 deg, ID4 = model 0
  // (tool perpendicular to forearm = ID4 0, the 90 deg is built into the D-H geometry).
  // -> HOME pose FK: X=214.9 Y=-0.2 Z=227.4 mm, BETA=0 deg (tool pointing down). VERIFY with XYZ.
  static constexpr double   DEF_OFFSET[N_AXES]   ={ 0.0,   0.0, -90.0,   0.0  }; // deg
  // ID2 = -1: verified, MOVE 2 +10 with SIGN +1 moved the arm DOWN/forward (model + = back/up).
  // ID4 = -1: verified, MOVE 4 +10 with SIGN +1 swung the tool tip BACK (model + = tip forward, BETA up).
  // ID1 = -1: verified, MOVE 1 +50 with SIGN +1 turned CLOCKWISE seen from above (model + = CCW, +Y).
  //      (was +1 until 2026-12-24: Y of every pose was mirrored. The control panel reads this sign with
  //      CONFIG and refuses XYZ moves when it differs from J1_SIGN in camera/robot_route.py.)
  static constexpr int8_t   DEF_SIGN[N_AXES]     ={ -1,    -1,    +1,    -1   }; // VERIFY with MOVE <id> 5
  // RANGE is in the MODEL command-angle frame (after SIGN/OFFSET).
  // = HOME-relative range + OFFSET (ID2 OFFSET 0 -> HOME-relative = model [-60,120]; ID3 [-90,90]).
  // ID3 max: its LIMIT switch was hit at -37.6 deg on the machine -> -42 keeps about 4 deg clear.
  // ID1 +-150 since 2026-12-24 (was +-100): cables and hoses must reach that far.
  // VERIFY MECHANICALLY. Keep camera/robot/arm.py MIN_DEG / MAX_DEG equal to these.
  static constexpr double   DEF_MIN_DEG[N_AXES]  ={-150.0,-90.0,-145.0,-150.0 };
  static constexpr double   DEF_MAX_DEG[N_AXES]  ={ 150.0,13.0,  -42.0, 150.0 };
  static constexpr double   DEF_SPEED_DEG[N_AXES]={ 5.0,   5.0,   5.0,   5.0  }; // deg/s
  void applyDefaults(){
    for(int i=0;i<N_AXES;i++){
      axes[i].dir=DEF_DIR[i];axes[i].maxTravel=DEF_BUDGET[i];axes[i].maxEscape=DEF_ESCAPE[i];
      mv[i].gear=DEF_GEAR[i];mv[i].minDeg=DEF_MIN_DEG[i];mv[i].maxDeg=DEF_MAX_DEG[i];
      mv[i].rangeSet=true;mv[i].speedDeg=DEF_SPEED_DEG[i];
      mv[i].offsetDeg=DEF_OFFSET[i];mv[i].sign=DEF_SIGN[i];
      Serial.printf("[DEFAULT ID%d] DIR=%c BUDGET=%lu ESCAPE=%lu GEAR=%.2f OFFSET=%.2f SIGN=%+d RANGE=[%.1f, %.1f] SPEED=%.1f deg/s\n",
        IDS[i],DEF_DIR[i]>0?'+':'-',(unsigned long)DEF_BUDGET[i],(unsigned long)DEF_ESCAPE[i],
        DEF_GEAR[i],DEF_OFFSET[i],DEF_SIGN[i],DEF_MIN_DEG[i],DEF_MAX_DEG[i],DEF_SPEED_DEG[i]);
    }
  }

  HardwareSerial bus{2};
  ServoJ5 j5;
  bool servoOff[N_AXES]={};             // switched off by command: the driver still counts its position
  int watched=0,silent=0;uint32_t lastWatch=0;
  Optical org[N_AXES]; Axis axes[N_AXES];
  Phase phase=IDLE;
  static constexpr int HOME_ORDER[N_AXES]={1,2,3,0}; // indices: ID2 -> ID3 -> ID4 -> ID1
  int seqPos=-1;
  int8_t active=-1;
  bool armed=false, fault=false;
  bool verbose=false; // LOG ON: print every homing chunk ([MOVE ...]); default quiet
  uint32_t armedAt=0,lastPoll=0,lastPrint=0;
  uint32_t good=0,bad=0,crcBad=0;
  char cmd[100]={}; uint8_t cmdLen=0;

  static uint16_t crc16(const uint8_t *p,size_t n) {
    uint16_t crc=0xffff;
    for(size_t i=0;i<n;++i){crc^=p[i];for(int j=0;j<8;j++)crc=(crc&1)?uint16_t((crc>>1)^0xa001):uint16_t(crc>>1);}
    return crc;
  }
  static uint32_t le32(const uint8_t *p) {
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
  }
  static int32_t signed32(const uint8_t *p) {uint32_t u=le32(p);int32_t s;memcpy(&s,&u,4);return s;}
  static void put32(uint8_t*p,uint32_t v){for(uint8_t j=0;j<4;j++)p[j]=uint8_t(v>>(8*j));}
  static uint64_t dist(int32_t a,int32_t b){int64_t d=int64_t(a)-b;return uint64_t(d<0?-d:d);}
  static bool moving(const Snapshot&s){return (s.flags&(F_MOVING|F_HOMING))!=0;}
  static bool alarm(const Snapshot&s){return (s.flags&(F_ALARM|F_ESTOP|F_SLP|F_SLM))!=0;}
  static uint32_t limitBits(const Snapshot&s){return (s.inputs&(I_LP|I_LM))|((s.flags&(F_HLP|F_HLM))>>1);}
  static bool running(Phase p){return p==SEARCH||p==STOP_ORG||p==STOP_LIMIT||p==ESCAPE;}
  static const char* phaseName(Phase p){
    switch(p){
      case IDLE:return "IDLE"; case SEARCH:return "SEARCH"; case STOP_ORG:return "STOP_ORG";
      case STOP_LIMIT:return "STOP_LIMIT"; case ESCAPE:return "ESCAPE"; case DONE:return "DONE";
      case FAULT:return "FAULT";
    }
    return "?";
  }

  void sampleOptical(){
    uint32_t t=millis();
    for(int i=0;i<N_AXES;i++){
      bool pinHigh=digitalRead(ORG_PINS[i])==HIGH;
      bool present=ORG_ACTIVE_HIGH[i]?pinHigh:!pinHigh;
      Optical &o=org[i];
      if(!o.initialized){o.initialized=true;o.raw=o.stable=present;o.changedAt=t;continue;}
      if(present!=o.raw){o.raw=present;o.changedAt=t;}
      if(o.raw!=o.stable && uint32_t(t-o.changedAt)>=ORG_FILTER_MS)o.stable=o.raw;
    }
  }

  // FASTECH V6 frame: AA CC ID CMD payload CRC16LE AA EE; AA bytes doubled.
  bool transact(int index,uint8_t code,const uint8_t *args,size_t n,Reply &r){
    r=Reply(); if(index<0||index>=N_AXES||n>32||(n&&!args))return false;
    uint8_t body[40]={};body[0]=IDS[index];body[1]=code;
    if(n)memcpy(body+2,args,n);
    uint16_t crc=crc16(body,n+2);body[n+2]=uint8_t(crc);body[n+3]=uint8_t(crc>>8);
    uint8_t packet[84]={};size_t m=0;packet[m++]=0xaa;packet[m++]=0xcc;
    for(size_t j=0;j<n+4;j++){packet[m++]=body[j];if(body[j]==0xaa)packet[m++]=0xaa;}
    packet[m++]=0xaa;packet[m++]=0xee;
    while(bus.available())bus.read();
    if(bus.write(packet,m)!=m){bad++;return false;}
    bus.flush();
    enum Parse:uint8_t{START,HEADER,BODY,ESC}; Parse state=START;
    uint8_t buf[252]={};size_t used=0;uint32_t t0=millis();
    while(uint32_t(millis()-t0)<RX_TIMEOUT_MS){
      sampleOptical();
      if(!bus.available()){delay(1);continue;}
      uint8_t c=uint8_t(bus.read());
      if(state==START){if(c==0xaa)state=HEADER;continue;}
      if(state==HEADER){if(c==0xcc){used=0;state=BODY;}else if(c!=0xaa)state=START;continue;}
      if(state==BODY){if(c==0xaa)state=ESC;else if(used<sizeof(buf))buf[used++]=c;else{used=0;state=START;}continue;}
      if(c==0xaa){if(used<sizeof(buf)){buf[used++]=c;state=BODY;}else{used=0;state=START;}}
      else if(c==0xcc){used=0;state=BODY;}
      else if(c==0xee){
        state=START;
        if(used<5||buf[0]!=IDS[index]||buf[1]!=code)continue;
        uint16_t rx=uint16_t(buf[used-2])|(uint16_t(buf[used-1])<<8);
        if(rx!=crc16(buf,used-2)){crcBad++;continue;}
        r.status=buf[2];r.n=used-5;
        if(r.n>sizeof(r.data)){bad++;return false;}
        if(r.n)memcpy(r.data,buf+3,r.n);
        if(r.status){bad++;Serial.printf("[NACK ID%d] CMD=%02X status=%02X\n",IDS[index],code,r.status);return false;}
        good++;return true;
      }else{used=0;state=START;}
    }
    bad++;Serial.printf("[RS485 TIMEOUT] ID%d CMD=%02X\n",IDS[index],code);return false;
  }
  bool noArgs(int i,uint8_t code){Reply r;return transact(i,code,nullptr,0,r)&&r.n==0;}
  // One reply lost to electrical noise is not a lost driver: reading again is always safe.
  static constexpr uint8_t ST_NO_REPLY=0xff;  // Reply.status when nothing valid was received
  static constexpr int COMM_TRIES=3;
  bool readRetry(int i,uint8_t code,const uint8_t*args,size_t n,Reply&r){
    for(int k=0;k<COMM_TRIES;k++){
      if(transact(i,code,args,n,r))return true;
      if(r.status!=ST_NO_REPLY)return false;   // the driver answered with an error
    }
    return false;
  }
  // Absolute move 0x34 from CMD position `from`. If the acknowledgement is lost, look at the axis
  // first; sending the same absolute target again cannot add travel (unlike the relative 0x35).
  bool absMove(int i,int32_t tp,uint32_t pps,int32_t from){
    uint8_t p8[8];put32(p8,uint32_t(tp));put32(p8+4,pps);
    for(int k=0;k<COMM_TRIES;k++){
      Reply r;
      if(transact(i,0x34,p8,8,r))return r.n==0;
      if(r.status!=ST_NO_REPLY)return false;
      Snapshot s;
      if(!readState(i,s))return false;
      if(moving(s)||s.cmd!=from)return true;   // it was accepted, only the reply was lost
    }
    return false;
  }
  bool readState(int i,Snapshot&s){
    Reply r;if(!readRetry(i,0x43,nullptr,0,r)||r.n!=32)return false;
    s.inputs=le32(r.data);s.outputs=le32(r.data+4);s.flags=le32(r.data+8);
    s.cmd=signed32(r.data+12);s.act=signed32(r.data+16);
    s.err=signed32(r.data+20);s.vel=signed32(r.data+24);
    // A driver that lost its supply starts with servo off and position 0, wherever the arm is.
    if(axes[i].zero&&!(s.flags&F_SERVO)&&!servoOff[i])loseZero(i,"driver restarted or servo dropped out");
    return true;
  }
  void loseZero(int i,const char*why){
    axes[i].zero=false;armed=false;
    Serial.printf("[ZERO LOST ID%d] %s: HOME again\n",IDS[i],why);
  }
  // While nothing moves: a driver that does not answer has no supply, so its position is lost as well.
  void watchDrivers(){
    if(!axes[watched].zero){watched=(watched+1)%N_AXES;silent=0;return;}
    Snapshot s;
    if(!readState(watched,s)){if(++silent>=2){silent=0;loseZero(watched,"no answer");}return;}
    silent=0;watched=(watched+1)%N_AXES;
  }
  bool readParameter(int i,uint8_t p,uint32_t&v){Reply r;if(!readRetry(i,0x13,&p,1,r)||r.n!=4)return false;v=le32(r.data);return true;}
  bool servoCmd(int i,bool on){
    if(!on)servoOff[i]=true;               // also when the acknowledgement is lost: it may have been executed
    uint8_t v=on?1:0;Reply r;const bool ok=transact(i,0x2a,&v,1,r)&&r.n==0;
    if(on&&ok)servoOff[i]=false;
    return ok;
  }

  // Manual FASTECH Communication Function V6:
  // GetAlarmType (0x2E), reply: communication status (transact handles it)
  // followed by 1-byte alarm type (r.data[0]).
  bool getAlarmType(int i,uint8_t&alarmType){
    Reply r;
    if(!transact(i,0x2E,nullptr,0,r))return false;
    if(r.n!=1){
      Serial.printf("[ALARM ID%d] invalid response length=%u\n",IDS[i],unsigned(r.n));
      return false;
    }
    alarmType=r.data[0];
    return true;
  }

  static const char* alarmName(uint8_t code){
    switch(code){
      case 0: return "NO ALARM";
      case 1: return "OverCurrent";
      case 2: return "OverSpeed";
      case 3: return "StepOut";
      case 4: return "OverLoad";
      case 5: return "OverTemperature";
      case 6: return "BackEMF";
      case 7: return "MotorConnect";
      case 8: return "EncoderConnect";
      case 9: return "MotorPower";
      case 10:return "Inposition";
      case 11:return "SystemHalt";
      case 12:return "ROMdevice";
      case 15:return "PositionOverflow";
      default:return "UNRECOGNIZED - consult model manual";
    }
  }

  void printFlagAlarmDetails(uint32_t f){
    if(f&F_ERRPOSOVERFLOW)Serial.println("    FLAG: Position error overflow");
    if(f&F_OVERCURRENT)Serial.println("    FLAG: OverCurrent");
    if(f&F_OVERSPEED)Serial.println("    FLAG: OverSpeed");
    if(f&F_POSTRACKING)Serial.println("    FLAG: Position tracking error");
    if(f&F_OVERLOAD)Serial.println("    FLAG: OverLoad");
    if(f&F_OVERHEAT)Serial.println("    FLAG: OverTemperature");
    if(f&F_BACKEMF)Serial.println("    FLAG: BackEMF");
    if(f&F_MOTORPOWER)Serial.println("    FLAG: MotorPower - check motor supply, wiring and voltage before reset!");
    if(f&F_INPOSITION_ERR)Serial.println("    FLAG: Inposition error");
    if(f&F_ESTOP)Serial.println("    FLAG: External Emergency Stop");
    if(f&F_SLP)Serial.println("    FLAG: Software positive limit");
    if(f&F_SLM)Serial.println("    FLAG: Software negative limit");
    if(f&F_HLP)Serial.println("    FLAG: Hardware positive limit");
    if(f&F_HLM)Serial.println("    FLAG: Hardware negative limit");
  }

  void showAlarm(int i){
    Snapshot s;
    if(!readState(i,s)){
      Serial.printf("[ALARM ID%d] STATE READ FAIL\n",IDS[i]);return;
    }
    uint8_t type=0;
    if(getAlarmType(i,type)){
      Serial.printf("[ALARM ID%d] TYPE=%u (%s) FLAG_ALARM=%d FLAGS=%08lX SERVO=%d LIMIT=%lu\n",
                    IDS[i],unsigned(type),alarmName(type),!!(s.flags&F_ALARM),
                    (unsigned long)s.flags,!!(s.flags&F_SERVO),
                    (unsigned long)limitBits(s));
    }else{
      Serial.printf("[ALARM ID%d] TYPE=UNKNOWN FLAGS=%08lX\n",
                    IDS[i],(unsigned long)s.flags);
    }
    printFlagAlarmDetails(s.flags);
  }

  // Deliberately NOT an automatic recovery: explicit confirmation required.
  // Reset is refused if servo enabled, motor moving, E-stop, or LIMIT active.
  void manualAlarmReset(int i){
    armed=false;
    Snapshot s;
    if(!readState(i,s)){
      Serial.printf("[RESET ID%d] Cannot read driver\n",IDS[i]);return;
    }
    if(moving(s)||(s.flags&F_SERVO)||(s.flags&F_ESTOP)||limitBits(s)){
      Serial.printf("[RESET ID%d] BLOCKED: motor/servo/estop/limit state unsafe\n",IDS[i]);
      return;
    }
    if(!(s.flags&F_ALARM)){
      Serial.printf("[RESET ID%d] No active alarm, no reset sent\n",IDS[i]);return;
    }
    uint8_t before=0;
    if(!getAlarmType(i,before)){
      Serial.printf("[RESET ID%d] Read alarm first; reset blocked\n",IDS[i]);return;
    }
    Serial.printf("[RESET ID%d] alarm before=%u (%s)\n",IDS[i],unsigned(before),alarmName(before));
    if(!noArgs(i,0x2B)){
      Serial.printf("[RESET ID%d] Driver did not acknowledge reset\n",IDS[i]);return;
    }
    axes[i].zero=false;
    fault=true;phase=FAULT;active=-1;
    if(!readState(i,s)){
      Serial.printf("[RESET ID%d] Cannot verify status after reset\n",IDS[i]);return;
    }
    uint8_t after=0;
    bool readOk=getAlarmType(i,after);
    Serial.printf("[RESET ID%d] alarm_flag=%d alarm_type=%s; use CLEAR FAULT after ALL faults resolved\n",
                  IDS[i],!!(s.flags&F_ALARM),
                  readOk?alarmName(after):"UNKNOWN");
  }
  bool move(int i,int32_t dp){
    uint8_t payload[8];put32(payload,uint32_t(dp));put32(payload+4,searchPps(i));
    Reply r;return transact(i,0x35,payload,8,r)&&r.n==0;
  }
  bool stop(int i,bool emergency=false){return noArgs(i,emergency?0x32:0x31);}
  void safeStop(int i){if(i>=0&&i<N_AXES){if(!stop(i,false))stop(i,true);}}
  void fail(const char *reason){
    Serial.printf("[FAULT] ID%d: %s\n",active>=0?IDS[active]:0,reason);
    int i=active;phase=FAULT;armed=false;fault=true;
    if(i>=0&&i<N_AXES)axes[i].zero=false;
    if(i>=0&&i<N_AXES)safeStop(i);
    Serial.println("[FAULT] Check physical standstill and hardwired E-stop. No auto Servo OFF / alarm reset.");
  }
  // Homed axes rest on their ORG: only axes that still need homing must have ORG clear.
  bool allOrgClear() const {
    // Not a lock any more: an un-homed axis on ORG backs off automatically during HOME.
    for(int i=0;i<N_AXES;i++)if(!axes[i].zero&&(org[i].raw||org[i].stable))
      Serial.printf("[INFO] ID%d is on ORG: HOME will back off against DIR first\n",IDS[i]);
    return true;
  }
  bool allDriversReady(){
    for(int i=0;i<N_AXES;i++){
      Snapshot s;
      // A single active LIMIT is allowed on an axis to be homed: it will escape first.
      if(!driverReady(i,s,!axes[i].zero))return false;
    }
    return true;
  }
  int nextSeqPos(int from) const {
    for(int k=from;k<N_AXES;k++)if(!axes[HOME_ORDER[k]].zero)return k;
    return -1;
  }
  static int8_t awayFrom(uint32_t lb){return lb==I_LP?-1:(lb==I_LM?+1:0);}
  bool settingsReady(){
    for(int i=0;i<N_AXES;i++){
      Axis&a=axes[i];
      if(!a.dir||!a.maxTravel||!a.maxEscape||a.maxEscape>a.maxTravel||a.maxTravel>1000000UL){
        Serial.printf("[LOCK] ID%d: set DIR, BUDGET, ESCAPE (verified pulses).\n",IDS[i]);return false;
      }
    }
    return true;
  }
  bool driverReady(int i,Snapshot&s,bool allowOneLimit=false){
    if(!readState(i,s)){Serial.printf("[LOCK] ID%d no response\n",IDS[i]);return false;}
    uint32_t lb=limitBits(s);
    bool limitBad=allowOneLimit?(lb==(I_LP|I_LM)):(lb!=0);
    if(alarm(s)||moving(s)||limitBad||!(s.flags&F_SERVO)){
      Serial.printf("[LOCK] ID%d not ready: flags=%08lX limit=%lu%s\n",IDS[i],(unsigned long)s.flags,(unsigned long)limitBits(s),
        s.flags&F_SERVO?"":" SERVO OFF -> SERVO ALL ON first");return false;
    }
    uint32_t p1=0,p2=0,p5=0;
    if(!readParameter(i,1,p1)||!readParameter(i,2,p2)||!readParameter(i,5,p5))return false;
    if(p1<searchPps(i)||p2>=searchPps(i)||p5!=100){
      Serial.printf("[LOCK] ID%d P1=%lu P2=%lu P5=%lu (need P2<%lu<=P1 and P5=100)\n",
        IDS[i],(unsigned long)p1,(unsigned long)p2,(unsigned long)p5,(unsigned long)searchPps(i));return false;
    }
    return true;
  }
  bool startSegment(int i,bool allowOldLimit){
    Axis&a=axes[i];Snapshot s;
    if(!readState(i,s)||alarm(s)||moving(s)||!(s.flags&F_SERVO))return false;
    uint32_t lb=limitBits(s);
    if(!allowOldLimit && lb)return false;
    if(allowOldLimit && (a.limitHits!=1||(lb&~a.firstLimit)||
       a.currentDir!=(a.startEscape?awayFrom(a.firstLimit):-a.dir)))return false;
    if(a.used>=a.maxTravel)return false;
    uint32_t n=CHUNK_PULSES[i];
    if(n>a.maxTravel-a.used)n=a.maxTravel-a.used;
    if(allowOldLimit||phase==ESCAPE||a.orgBackoff){
      if(a.escapeUsed>=a.maxEscape)return false;
      if(n>a.maxEscape-a.escapeUsed)n=a.maxEscape-a.escapeUsed;
    }
    if(!n)return false;
    int32_t delta=a.currentDir>0?int32_t(n):-int32_t(n);
    int64_t target=int64_t(s.cmd)+delta;
    if(target<INT32_MIN||target>INT32_MAX)return false;
    if(!move(i,delta))return false; // never blindly retransmit motion commands
    a.target=int32_t(target);a.used+=n;
    if(phase==ESCAPE||a.orgBackoff)a.escapeUsed+=n;
    a.segmentAt=millis();
    a.segmentTimeout=uint32_t(((uint64_t)n*1000)/searchPps(i)+MAX_CHUNK_TIMEOUT_MS);
    if(verbose)Serial.printf("[MOVE ID%d] delta=%ld target=%ld used=%lu/%lu\n",IDS[i],(long)delta,(long)a.target,
      (unsigned long)a.used,(unsigned long)a.maxTravel);
    return true;
  }
  void beginAxis(int i){
    active=i;Axis&a=axes[i];a.zero=false;a.used=0;a.escapeUsed=0;a.limitHits=0;
    a.firstLimit=0;a.releasedAt=0;a.currentDir=a.dir;a.homeAt=millis();a.startEscape=false;
    a.orgBackoff=false;a.orgClearChunks=0;
    Snapshot s;
    if(!readState(i,s)){fail("cannot read driver at HOME start");return;}
    uint32_t lb=limitBits(s);
    if(lb==(I_LP|I_LM)){fail("both LIMIT+ and LIMIT- active at start");return;}
    if(org[i].stable||org[i].raw){
      if(lb){fail("ORG and LIMIT both active at start");return;}
      // Started ON ORG: back off against DIR (bounded by ESCAPE budget) until ORG is clearly
      // released, then search ORG again in DIR so zero is always latched from the same side.
      a.orgBackoff=true;a.currentDir=-a.dir;phase=SEARCH;
      Serial.printf("[HOME ID%d] starts ON ORG -> back off %c (max %lu pulses), then search %c\n",
        IDS[i],a.currentDir>0?'+':'-',(unsigned long)a.maxEscape,a.dir>0?'+':'-');
      if(!startSegment(i,false)){fail("ORG back-off movement not acknowledged");return;}
      return;
    }
    if(lb){
      // Started ON a limit: move away from it (counts as the one allowed limit event).
      a.startEscape=true;a.limitHits=1;a.firstLimit=lb;a.currentDir=awayFrom(lb);
      phase=ESCAPE;
      Serial.printf("[HOME ID%d] starts on LIMIT%c (limit=%lu) -> escape %c, budget %lu pulses\n",
        IDS[i],lb==I_LP?'+':'-',(unsigned long)lb,a.currentDir>0?'+':'-',(unsigned long)a.maxEscape);
      if(!startSegment(i,true)){fail("cannot move away from start LIMIT");return;}
      return;
    }
    phase=SEARCH;
    if(!startSegment(i,false)){fail("first movement not acknowledged");return;}
    Serial.printf("[HOME ID%d] START DIR=%c ORG=GPIO%d\n",IDS[i],a.dir>0?'+':'-',ORG_PINS[i]);
  }
  void onOrg(int i){
    Axis&a=axes[i];phase=STOP_ORG;a.stopAt=millis();a.stillAt=0;
    Serial.printf("[HOME ID%d] ORG confirmed -> STOP (0x31)\n",IDS[i]);
    if(!stop(i,false))fail("stop acknowledgement missing after ORG");
  }
  void onFirstLimit(int i,uint32_t lb){
    Axis&a=axes[i];if(a.limitHits||lb==0||lb==3){fail("invalid LIMIT event");return;}
    a.limitHits=1;a.firstLimit=lb;a.stopAt=millis();a.stillAt=0;
    phase=STOP_LIMIT;
    Serial.printf("[LIMIT ID%d] first LIMIT%c -> STOP, then reverse once\n",IDS[i],lb==I_LP?'+':'-');
    if(!stop(i,false))fail("limit STOP acknowledgement missing");
  }
  bool standing(Axis&a,const Snapshot&s,uint32_t now){
    if(moving(s)){a.stillAt=0;return false;}
    if(!a.stillAt||dist(a.stillPos,s.act)>2){a.stillAt=now;a.stillPos=s.act;return false;}
    return uint32_t(now-a.stillAt)>=STANDSTILL_MS;
  }
  void completeAxis(int i){
    Axis&a=axes[i];Snapshot s;
    if(!org[i].stable||!org[i].raw){fail("ORG no longer stable at standstill; refusing zero");return;}
    if(!readState(i,s)||moving(s)||alarm(s)||limitBits(s)||!(s.flags&F_SERVO)){
      fail("not safely stationary for zero");return;
    }
    if(!noArgs(i,0x56)){fail("ClearPosition 0x56 failed");return;}
    if(!readState(i,s)||moving(s)||alarm(s)||limitBits(s)||dist(s.act,0)>POSITION_TOL||dist(s.cmd,0)>POSITION_TOL){
      fail("zero readback failed");return;
    }
    a.zero=true;
    Serial.printf("[HOME ID%d] SOFTWARE ZERO OK\n",IDS[i]);
    int np=nextSeqPos(seqPos+1);
    if(np>=0){
      // Next axis is allowed to move ONLY after this axis was zeroed and verified.
      seqPos=np;
      const int nextIndex=HOME_ORDER[np];
      Snapshot next;
      if(!driverReady(nextIndex,next,true)){
        fail("next driver is not ready; sequential HOME aborted");return;
      }
      Serial.printf("[HOME SEQUENCE] ID%d done -> ID%d start\n",IDS[i],IDS[nextIndex]);
      beginAxis(nextIndex);
    }else{
      phase=DONE;
      active=-1;seqPos=-1;
      Serial.println("[HOME COMPLETE] ID2 -> ID3 -> ID4 -> ID1: all axes homed");
    }
  }
  void pollMotion(){
    int i=active;if(i<0||i>=N_AXES)return;
    Axis&a=axes[i];uint32_t now=millis();
    // Optical is filtered and SILENT. No raw edge can request STOP.
    if((phase==SEARCH||phase==ESCAPE)&&org[i].stable&&!a.orgBackoff){onOrg(i);return;}
    if(uint32_t(now-a.homeAt)>HOME_TIMEOUT_MS){fail("home timeout");return;}
    Snapshot s;
    if(!readState(i,s)){fail("RS485 status lost");return;}
    if(alarm(s)){fail("driver alarm / estop / software limit");return;}
    if(!(s.flags&F_SERVO)){fail("servo disabled during HOME");return;}
    uint32_t lb=limitBits(s);
    if(phase==SEARCH){
      if(lb&&a.orgBackoff){fail("LIMIT reached while backing off ORG");return;}
      if(lb){if(a.limitHits)fail("second LIMIT before HOME");else onFirstLimit(i,lb);return;}
    }else if(phase==ESCAPE||phase==STOP_LIMIT){
      if(lb&~a.firstLimit){fail("other LIMIT active during escape");return;}
    }
    if(phase==STOP_ORG){
      if(uint32_t(now-a.stopAt)>STOP_TIMEOUT_MS){fail("ORG stop timeout");return;}
      if(standing(a,s,now))completeAxis(i);
      return;
    }
    if(phase==STOP_LIMIT){
      if(uint32_t(now-a.stopAt)>STOP_TIMEOUT_MS){fail("LIMIT stop timeout");return;}
      if(standing(a,s,now)){
        phase=ESCAPE;a.currentDir=-a.dir;a.escapeUsed=0;a.releasedAt=0;
        if(!startSegment(i,true))fail("cannot reverse away from first LIMIT");
      }
      return;
    }
    if(phase==ESCAPE){
      if(!(lb&a.firstLimit)){
        if(!a.releasedAt)a.releasedAt=now;
        if(uint32_t(now-a.releasedAt)>=LIMIT_RELEASE_MS){
          phase=SEARCH;
          if(a.startEscape){
            a.startEscape=false;
            if(a.currentDir==a.dir){
              // Escaped in the configured search direction: the normal one-reverse rule still applies.
              a.limitHits=0;a.firstLimit=0;
            } // else: escaping direction is -DIR, ORG must lie that way; any further LIMIT -> FAULT.
            Serial.printf("[LIMIT ID%d] start LIMIT released, search ORG towards %c\n",IDS[i],a.currentDir>0?'+':'-');
          }else
          Serial.printf("[LIMIT ID%d] released, continue opposite direction\n",IDS[i]);
        }
      }else a.releasedAt=0;
    }
    if(phase!=SEARCH&&phase!=ESCAPE)return;
    if(uint32_t(now-a.segmentAt)>a.segmentTimeout){fail("segment timeout");return;}
    if(moving(s)||uint32_t(now-a.segmentAt)<150)return;
    if(dist(s.act,a.target)>POSITION_TOL)return;
    if(a.used>=a.maxTravel){fail("travel budget exhausted");return;}
    if(phase==ESCAPE&&a.escapeUsed>=a.maxEscape){fail("first LIMIT did not release within escape budget");return;}
    if(a.orgBackoff){
      if(org[i].raw||org[i].stable)a.orgClearChunks=0;
      else if(++a.orgClearChunks>=ORG_BACKOFF_EXTRA_CHUNKS){
        a.orgBackoff=false;a.currentDir=a.dir;a.escapeUsed=0;
        Serial.printf("[HOME ID%d] ORG released -> search ORG towards %c\n",IDS[i],a.dir>0?'+':'-');
      }
      if(a.orgBackoff&&a.escapeUsed>=a.maxEscape){fail("ORG did not release within ESCAPE budget");return;}
    }
    if(!startSegment(i,phase==ESCAPE&&(lb&a.firstLimit))){fail("next segment failed");return;}
  }
  // ======================= ANGLE CONTROL =======================
  static uint32_t pprFromP0(uint32_t p0){
    static const uint32_t table[10]={0,500,1000,1600,2000,3600,5000,6400,7200,10000};
    return p0<=9?table[p0]:0; // P0=0 depends on encoder -> user must set PPR manually
  }
  double pulsesPerDeg(int i) const {return double(mv[i].ppr)*mv[i].gear/360.0;}
  double pulseToDeg(int i,int32_t p) const {
    double k=pulsesPerDeg(i);return k>0?mv[i].sign*double(p)/k+mv[i].offsetDeg:NAN;
  }
  bool degToPulse(int i,double deg,int32_t&p){
    double k=pulsesPerDeg(i);if(!(k>0))return false;
    double v=mv[i].sign*(deg-mv[i].offsetDeg)*k;
    if(!isfinite(v)||v>MAX_ABS_PULSE||v<-MAX_ABS_PULSE)return false;
    p=int32_t(lround(v));return true;
  }
  bool anyMoveBusy() const {for(int i=0;i<N_AXES;i++)if(mv[i].busy)return true;return false;}
  static bool parseNum(const char*tok,double&out){
    if(!tok||!*tok)return false;
    char*end=nullptr;out=strtod(tok,&end);
    return end&&*end==0&&isfinite(out);
  }
  static bool parseId(const char*tok,int&i){
    double v;if(!parseNum(tok,v)||v!=floor(v)||v<1||v>N_AXES)return false;
    i=int(v)-1;return true;
  }
  bool angleConfigOk(int i){
    Motion&m=mv[i];
    if(!m.ppr){Serial.printf("[ANGLE ID%d] PPR unknown: PPR %d <pulses/motor rev>\n",IDS[i],IDS[i]);return false;}
    if(!(m.gear>0)){Serial.printf("[ANGLE ID%d] GEAR invalid\n",IDS[i]);return false;}
    if(!m.rangeSet){Serial.printf("[ANGLE ID%d] set RANGE %d <minDeg> <maxDeg> first (measured safe travel)\n",IDS[i],IDS[i]);return false;}
    if(!(m.speedDeg>0)){Serial.printf("[ANGLE ID%d] SPEED invalid\n",IDS[i]);return false;}
    return true;
  }
  // All preconditions for one axis before any angle motion command.
  bool angleReady(int i,Snapshot&s,uint32_t&pps,uint32_t*accDecMs=nullptr){
    if(fault){Serial.println("[ANGLE] FAULT latched, CLEAR FAULT and HOME again");return false;}
    if(running(phase)){Serial.println("[ANGLE] HOME running");return false;}
    if(!axes[i].zero){Serial.printf("[ANGLE ID%d] not homed: ARM + HOME first\n",IDS[i]);return false;}
    if(mv[i].busy){Serial.printf("[ANGLE ID%d] still moving\n",IDS[i]);return false;}
    if(!angleConfigOk(i))return false;
    if(!readState(i,s)){Serial.printf("[ANGLE ID%d] no response\n",IDS[i]);return false;}
    if(alarm(s)||moving(s)||limitBits(s)||!(s.flags&F_SERVO)){
      Serial.printf("[ANGLE ID%d] driver not ready: flags=%08lX limit=%lu\n",IDS[i],(unsigned long)s.flags,(unsigned long)limitBits(s));
      return false;
    }
    double ppsD=mv[i].speedDeg*pulsesPerDeg(i);
    if(!(ppsD>=1.0)||ppsD>2500000.0){Serial.printf("[ANGLE ID%d] speed out of range (%.1f pps)\n",IDS[i],ppsD);return false;}
    pps=uint32_t(lround(ppsD));
    uint32_t p1=0,p2=0,p3=0,p4=0,p5=0;
    if(!readParameter(i,1,p1)||!readParameter(i,2,p2)||!readParameter(i,3,p3)||
       !readParameter(i,4,p4)||!readParameter(i,5,p5)){Serial.printf("[ANGLE ID%d] param read fail\n",IDS[i]);return false;}
    // Move speed must be ABOVE P2 (Axis Start Speed), same rule as homing (P2 < speed <= P1).
    if(pps<=p2){
      Serial.printf("[ANGLE ID%d] %lu pps (%.2f deg/s) <= P2 Axis Start Speed %lu -> drive may not run.\n",
        IDS[i],(unsigned long)pps,mv[i].speedDeg,(unsigned long)p2);
      Serial.printf("  Fix: set P2 < %lu (e.g. P2=1, factory default) in GUI, or raise SPEED %d (> %.2f deg/s)\n",
        (unsigned long)pps,IDS[i],double(p2)/pulsesPerDeg(i));
      return false;
    }
    if(accDecMs)*accDecMs=p3+p4;
    if(p5!=100){Serial.printf("[ANGLE ID%d] P5 (Speed Override)=%lu, must be 100\n",IDS[i],(unsigned long)p5);return false;}
    if(pps>p1){Serial.printf("[ANGLE ID%d] %lu pps > P1 Axis Max Speed %lu, lower SPEED\n",IDS[i],(unsigned long)pps,(unsigned long)p1);return false;}
    return true;
  }
  // Validate target angle against RANGE, then send 0x34 (absolute) or 0x35 (relative).
  bool startAngleMove(int i,double targetDeg,bool relative){
    Snapshot s;uint32_t pps=0,accDec=0;
    if(!angleReady(i,s,pps,&accDec))return false;
    Motion&m=mv[i];
    if(targetDeg<m.minDeg-1e-9||targetDeg>m.maxDeg+1e-9){
      Serial.printf("[ANGLE ID%d] %.3f deg outside RANGE [%.3f, %.3f]\n",IDS[i],targetDeg,m.minDeg,m.maxDeg);return false;
    }
    int32_t tp=0;
    if(!degToPulse(i,targetDeg,tp)){Serial.printf("[ANGLE ID%d] target pulse overflow\n",IDS[i]);return false;}
    int64_t delta=int64_t(tp)-s.cmd;
    bool sent;
    if(relative){
      // Single transmission: a repeated relative move could travel twice.
      uint8_t payload[8];put32(payload,uint32_t(int32_t(delta)));put32(payload+4,pps);
      Reply r;sent=transact(i,0x35,payload,8,r)&&r.n==0;
    }else sent=absMove(i,tp,pps,s.cmd);
    if(!sent){
      Serial.printf("[ANGLE ID%d] move command not acknowledged; check STATE\n",IDS[i]);return false;
    }
    uint64_t absDelta=uint64_t(delta<0?-delta:delta);
    if(absDelta==0){Serial.printf("[ANGLE ID%d] already at target\n",IDS[i]);return true;}
    m.busy=true;m.target=tp;m.startAt=millis();m.lastReport=m.startAt;m.startCmd=s.cmd;m.accDecMs=accDec;
    m.progressCmd=s.cmd;m.progressAt=m.startAt;
    // Overall cap only: 3x theoretical time + accel/decel + margin. The real guard is the
    // progress watchdog in pollMoves() (fault only if CMD/ACT stop changing while not at target).
    // Measured on hardware: at ~56 pps the drive ran at roughly half the commanded rate,
    // so a tight time-based timeout cut a healthy move.
    m.timeout=uint32_t(((absDelta*1000ULL)/pps)*3+accDec+MOVE_EXTRA_TIMEOUT_MS);
    Serial.printf("[%s ID%d] %.3f deg -> %.3f deg | pulse %ld -> %ld | %lu pps (%.1f deg/s) | ~%.1f s, timeout %.1f s\n",
      relative?"MOVE":"GOTO",IDS[i],pulseToDeg(i,s.cmd),targetDeg,(long)s.cmd,(long)tp,
      (unsigned long)pps,m.speedDeg,double(absDelta)/pps,m.timeout/1000.0);
    return true;
  }
  void failMove(int i,const char*reason,const Snapshot*last=nullptr){
    Serial.printf("[FAULT] ID%d angle move: %s\n",IDS[i],reason);
    if(last){
      Serial.printf("  start CMD=%ld target=%ld | now CMD=%ld ACT=%ld posErr=%ld vel=%ld FLAGS=%08lX servo=%d moving=%d\n",
        (long)mv[i].startCmd,(long)mv[i].target,(long)last->cmd,(long)last->act,(long)last->err,(long)last->vel,
        (unsigned long)last->flags,!!(last->flags&F_SERVO),moving(*last));
      if(last->cmd==mv[i].startCmd)Serial.println("  -> CMD never changed: the drive did NOT generate motion (check P2 start speed, inputs, ALARM, PARAM).");
      else if(dist(last->cmd,last->act)>POSITION_TOL)Serial.println("  -> CMD moved but ACT lags: motor/mechanics blocked or encoder issue.");
      printFlagAlarmDetails(last->flags);
    }
    armed=false;fault=true;phase=FAULT;active=-1;
    const bool wasPath=pathActive;  // SMOOTH path: axes run without busy flag -> stop them all
    if(pathActive){pathActive=false;Serial.println("[PATH] ABORTED");}
    for(int j=0;j<N_AXES;j++){if(mv[j].busy||wasPath)safeStop(j);mv[j].busy=false;}
    axes[i].zero=false;
    Serial.printf("[FAULT] All moves stopped. ID%d must be re-homed; other homed axes are kept.\n",IDS[i]);
    Serial.println("[FAULT] Diagnose, CLEAR FAULT, then ARM + HOME (homed axes are skipped).");
  }
  void pollMoves(){
    uint32_t now=millis();
    for(int i=0;i<N_AXES;i++){
      Motion&m=mv[i];if(!m.busy)continue;
      Snapshot s;
      if(!readState(i,s)){failMove(i,"RS485 status lost");return;}
      if(alarm(s)){failMove(i,"driver alarm / estop / software limit");return;}
      if(limitBits(s)){failMove(i,"hardware LIMIT reached");return;}
      if(!(s.flags&F_SERVO)){failMove(i,"servo disabled during move");return;}
      if(uint32_t(now-m.startAt)>m.timeout){failMove(i,"move timeout",&s);return;}
      // Drive accepted the command but no motion was generated at all -> fail early with diagnostics.
      if(uint32_t(now-m.startAt)>2000+m.accDecMs&&!moving(s)&&s.cmd==m.startCmd){
        failMove(i,"drive accepted command but did not start motion",&s);return;
      }
      // Progress watchdog: the drive's command position must keep advancing until the target.
      if(s.cmd!=m.progressCmd){m.progressCmd=s.cmd;m.progressAt=now;}
      if(s.cmd!=m.target&&uint32_t(now-m.progressAt)>STALL_MS){
        failMove(i,"stalled: command position stopped advancing",&s);return;
      }
      if(uint32_t(now-m.lastReport)>=2000){
        m.lastReport=now;
        Serial.printf("[RUN ID%d] cmd=%.2f act=%.2f -> %.2f deg moving=%d\n",IDS[i],
          pulseToDeg(i,s.cmd),pulseToDeg(i,s.act),pulseToDeg(i,m.target),moving(s));
      }
      if(moving(s)||uint32_t(now-m.startAt)<150)continue;
      if(dist(s.act,m.target)>POSITION_TOL)continue; // settling; timeout covers a stuck axis
      m.busy=false;
      if(!pathActive)Serial.printf("[DONE ID%d] angle=%.3f deg (CMD=%ld ACT=%ld err=%ld pulse)\n",
        IDS[i],pulseToDeg(i,s.act),(long)s.cmd,(long)s.act,(long)(s.act-m.target));
    }
  }
  void showPositions(){
    for(int i=0;i<N_AXES;i++){
      Snapshot s;bool ok=readState(i,s);
      Serial.printf("[POS ID%d] homed=%d busy=%d",IDS[i],axes[i].zero,mv[i].busy);
      if(ok&&mv[i].ppr)Serial.printf(" angle=%.3f deg (cmd %.3f) ACT=%ld",pulseToDeg(i,s.act),pulseToDeg(i,s.cmd),(long)s.act);
      else if(ok)Serial.printf(" ACT=%ld pulse (PPR not set)",(long)s.act);
      else Serial.print(" comm FAIL");
      Serial.println();
    }
  }
  // ======================= KINEMATICS =======================
  struct Pose { double x=0,y=0,z=0,beta=0; };
  static double wrap180(double a){while(a>180.0)a-=360.0;while(a<=-180.0)a+=360.0;return a;}
  // Command angles (deg, model frame, ID1..ID4) -> EE position (mm) + BETA (deg, D-H t2+t3+t4).
  static Pose forwardKin(const double c[N_AXES]){
    using namespace kin;
    const double t1=c[0], t2=c[1]+90.0, t3=c[2]+PHI_DEG, t4=c[3]-PHI_DEG;
    const double a1=t1*RAD, a2=t2*RAD, a23=(t2+t3)*RAD, b=(t2+t3+t4)*RAD;
    const double r=A1+D1*cos(a2)+D2*cos(a23)+LA*cos(b)+L*sin(b);
    Pose p;
    p.x=cos(a1)*r+E*sin(a1);
    p.y=sin(a1)*r-E*cos(a1);
    p.z=D0+D1*sin(a2)+D2*sin(a23)+LA*sin(b)-L*cos(b);
    p.beta=t2+t3+t4;
    return p;
  }
  // Report eqs. (4.20)-(4.36): up to 4 solutions (2 base branches x 2 elbow branches),
  // returned as command angles. Returns the number of solutions.
  static int inverseKin(const Pose&p,double sol[4][N_AXES]){
    using namespace kin;
    const double A=-E, dd=p.x*p.x+p.y*p.y;
    if(dd<=A*A+1e-9)return 0;                // target on the base axis: theta1 undefined
    const double q=sqrt(dd-A*A), b=p.beta*RAD, cb=cos(b), sb=sin(b);
    int n=0;
    for(int bs=0;bs<2;bs++){
      const double t1=atan2(p.y,p.x)-atan2(A,bs?-q:q);
      const double C=p.x*cos(t1)+p.y*sin(t1)-A1-LA*cb-L*sb;
      const double Ez=p.z-D0-LA*sb+L*cb;
      const double det=C*C+Ez*Ez;            // = d1^2+d2^2+2 d1 d2 c3
      if(det<1e-9)continue;
      double c3=(det-D1*D1-D2*D2)/(2.0*D1*D2);
      if(c3>1.0+1e-9||c3<-1.0-1e-9)continue; // out of reach for this branch
      if(c3>1.0)c3=1.0;
      if(c3<-1.0)c3=-1.0;
      for(int es=0;es<2;es++){
        const double s3=(es?-1.0:1.0)*sqrt(1.0-c3*c3);
        const double s2=(Ez*(D1+D2*c3)-C*D2*s3)/det, c2=(C*(D1+D2*c3)+Ez*D2*s3)/det;
        const double t2=atan2(s2,c2)*DEG, t3=atan2(s3,c3)*DEG, t4=p.beta-t2-t3;
        sol[n][0]=wrap180(t1*DEG);
        sol[n][1]=wrap180(t2-90.0);
        sol[n][2]=wrap180(t3-PHI_DEG);
        sol[n][3]=wrap180(t4+PHI_DEG);
        n++;
        if(s3==0.0)break;                    // both elbow branches identical
      }
    }
    return n;
  }
  // Current command angles of all axes (ACT or CMD pulses). False if any axis unreadable / PPR unknown.
  bool readAngles(double c[N_AXES],bool useAct){
    for(int i=0;i<N_AXES;i++){
      Snapshot s;if(!mv[i].ppr||!readState(i,s))return false;
      c[i]=pulseToDeg(i,useAct?s.act:s.cmd);
    }
    return true;
  }
  // Valid = in RANGE and FK re-check within tolerance. Pick the one closest to cur[].
  int chooseSolution(const Pose&p,double sol[4][N_AXES],int n,const double*cur,bool verbose){
    int best=-1;double bestCost=1e30;
    for(int k=0;k<n;k++){
      Pose f=forwardKin(sol[k]);
      double err=sqrt((f.x-p.x)*(f.x-p.x)+(f.y-p.y)*(f.y-p.y)+(f.z-p.z)*(f.z-p.z));
      double berr=fabs(wrap180(f.beta-p.beta));
      int outAxis=0;
      for(int i=0;i<N_AXES;i++)
        if(!mv[i].rangeSet||sol[k][i]<mv[i].minDeg-1e-9||sol[k][i]>mv[i].maxDeg+1e-9){outAxis=IDS[i];break;}
      double cost=0;if(cur)for(int i=0;i<N_AXES;i++)cost+=fabs(sol[k][i]-cur[i]);
      bool ok=err<=kin::IK_TOL_MM&&berr<=0.01&&!outAxis;
      if(verbose){
        Serial.printf("[IK #%d] cmd=[%.2f %.2f %.2f %.2f] FKerr=%.3f mm ",k+1,
          sol[k][0],sol[k][1],sol[k][2],sol[k][3],err);
        if(outAxis)Serial.printf("ID%d OUT OF RANGE\n",outAxis);
        else if(!ok)Serial.println("REJECTED (FK mismatch)");
        else Serial.printf("OK move=%.1f deg\n",cost);
      }
      if(ok&&cost<bestCost){bestCost=cost;best=k;}
    }
    return best;
  }
  void showXYZ(){
    double c[N_AXES];
    if(!readAngles(c,true)){Serial.println("[XYZ] cannot read all axes / PPR not set");return;}
    for(int i=0;i<N_AXES;i++)if(!axes[i].zero)
      Serial.printf("[XYZ] WARNING ID%d not homed: position is not meaningful\n",IDS[i]);
    Pose p=forwardKin(c);
    Serial.printf("[XYZ] X=%.2f Y=%.2f Z=%.2f mm BETA=%.2f deg | cmd=[%.2f %.2f %.2f %.2f]\n",
      p.x,p.y,p.z,p.beta,c[0],c[1],c[2],c[3]);
  }
  // Validate every axis first; start nothing unless all four are acceptable.
  bool gotoAll(const double d[N_AXES],const char*tag){
    for(int i=0;i<N_AXES;i++){
      Snapshot s;uint32_t pps;int32_t tp;
      if(!angleReady(i,s,pps))return false;
      if(d[i]<mv[i].minDeg-1e-9||d[i]>mv[i].maxDeg+1e-9){
        Serial.printf("[%s] ID%d target %.3f outside RANGE [%.3f, %.3f]\n",tag,IDS[i],d[i],mv[i].minDeg,mv[i].maxDeg);return false;
      }
      if(!degToPulse(i,d[i],tp)){Serial.printf("[%s] ID%d target pulse overflow\n",tag,IDS[i]);return false;}
    }
    for(int i=0;i<N_AXES;i++)if(!startAngleMove(i,d[i],false)){failMove(i,"multi-axis start failed");return false;}
    return true;
  }
  // FK / IK / GOTOXYZ / XYZ. Returns true when the line was a kinematics command.
  bool kinematicsCommand(char*tk[],int n){
    const char*c=tk[0];
    if(!strcmp(c,"XYZ")&&n==1){showXYZ();return true;}
    bool isFk=!strcmp(c,"FK"), isIk=!strcmp(c,"IK"), isGo=!strcmp(c,"GOTOXYZ");
    if(!isFk&&!isIk&&!isGo)return false;
    double v[4];
    if(n!=5||!parseNum(tk[1],v[0])||!parseNum(tk[2],v[1])||!parseNum(tk[3],v[2])||!parseNum(tk[4],v[3])){
      Serial.println("[INPUT] FK <c1> <c2> <c3> <c4> | IK <x> <y> <z> <beta> | GOTOXYZ <x> <y> <z> <beta>");
      return true;
    }
    if(isFk){
      Pose p=forwardKin(v);
      Serial.printf("[FK] X=%.2f Y=%.2f Z=%.2f mm BETA=%.2f deg\n",p.x,p.y,p.z,p.beta);return true;
    }
    Pose target;target.x=v[0];target.y=v[1];target.z=v[2];target.beta=v[3];
    double sol[4][N_AXES];int ns=inverseKin(target,sol);
    if(!ns){Serial.printf("[IK] (%.2f, %.2f, %.2f) beta=%.2f unreachable\n",v[0],v[1],v[2],v[3]);return true;}
    double cur[N_AXES];bool haveCur=readAngles(cur,false);
    int best=chooseSolution(target,sol,ns,haveCur?cur:nullptr,true);
    if(best<0){Serial.println("[IK] no solution inside RANGE");return true;}
    Serial.printf("[IK] chosen #%d%s\n",best+1,haveCur?" (closest to current pose)":"");
    if(isGo){
      if(!haveCur){Serial.println("[GOTOXYZ] cannot read current pose; no motion");return true;}
      gotoAll(sol[best],"GOTOXYZ");
    }
    return true;
  }
  // ======================= CARTESIAN STRAIGHT-LINE PATH =======================
  // WP ADD x y z beta (up to MAX_WP points). PATH RUN: straight lines current pose -> WP1 -> ... -> WPn.
  // Every segment is cut into sub-points <= pathStepMm apart; each sub-point is solved by IK (solution
  // closest to the previous one, inside RANGE) and the WHOLE path is validated before any motion.
  // Execution: one synchronized absolute move (0x34) per sub-point, all axes arrive together; the next
  // sub-point starts when every axis is DONE (stop-and-go: small steps = straighter but slower).
  static constexpr int MAX_WP=10, MAX_PATH_PTS=800;
  static constexpr double PATH_MAX_JUMP_DEG=15.0; // joint change between sub-points -> branch flip/singularity
  Pose wp[MAX_WP]; int nWp=0;
  double pathStepMm=5.0, pathSpeedMm=20.0;
  float pathQ[MAX_PATH_PTS][N_AXES]; float pathLen[MAX_PATH_PTS];
  int pathWpEnd[MAX_WP]={};
  int pathN=0, pathIdx=0, pathWpDone=0; bool pathActive=false;
  uint32_t pathP1[N_AXES]={}, pathP2[N_AXES]={}, pathAccDec[N_AXES]={}, pathStartAt=0;
  // SMOOTH mode (default): no stop at sub-points. Segment k runs Q(k-1)->Q(k) in pathDur[k] seconds.
  // At each segment start the target is pushed one sub-point ahead with PositionAbsOverride (0x38)
  // and the speed is set with VelocityOverride (0x3A) while the motor keeps running.
  bool pathSmooth=true, pathFinishing=false;
  float pathQ0[N_AXES]={};                     // start pose (CMD) = Q(-1)
  float pathDur[MAX_PATH_PTS]; float pathTau[MAX_PATH_PTS]; // segment duration / cumulative end time [s]
  int pathSeg=-1; uint32_t pathT0=0, pathLastCheck=0; uint32_t pathLastPps[N_AXES]={};
  uint32_t pathWantPps[N_AXES]={};            // speed wanted now; differs from pathLastPps if refused
  static constexpr uint32_t OVR_MIN_PPS=31;   // manual: VelocityOverride speed must be over 30 pps
  static constexpr uint8_t ST_REFUSED=0x85;   // NACK: command refused in the current motion state
  static constexpr int OVR_RETRIES=6;

  // Build pathQ from the current CMD pose through all waypoints. False (with reason) if any point fails.
  bool pathPlan(bool verboseWp){
    if(!nWp){Serial.println("[PATH] no waypoint: WP ADD <x> <y> <z> <beta>");return false;}
    double prev[N_AXES];
    if(!readAngles(prev,false)){Serial.println("[PATH] cannot read current pose / PPR not set");return false;}
    for(int i=0;i<N_AXES;i++)if(!axes[i].zero)Serial.printf("[PATH] WARNING ID%d not homed\n",IDS[i]);
    Pose a=forwardKin(prev);
    Serial.printf("[PATH] start (current) X=%.2f Y=%.2f Z=%.2f BETA=%.2f\n",a.x,a.y,a.z,a.beta);
    for(int i=0;i<N_AXES;i++)pathQ0[i]=float(prev[i]);
    pathN=0;
    for(int w=0;w<nWp;w++){
      const Pose b=wp[w];
      const double dx=b.x-a.x,dy=b.y-a.y,dz=b.z-a.z,db=b.beta-a.beta;
      const double len=sqrt(dx*dx+dy*dy+dz*dz);
      int steps=int(ceil(len/pathStepMm));
      int stepsB=int(ceil(fabs(db)/2.0));      // BETA at most 2 deg per sub-point
      if(stepsB>steps)steps=stepsB;
      if(steps<1)steps=1;
      for(int k=1;k<=steps;k++){
        const double s=double(k)/steps;
        Pose q;q.x=a.x+dx*s;q.y=a.y+dy*s;q.z=a.z+dz*s;q.beta=a.beta+db*s;
        double sol[4][N_AXES];int ns=inverseKin(q,sol);
        int best=ns?chooseSolution(q,sol,ns,prev,false):-1;
        if(best<0){
          Serial.printf("[PATH] segment %d point %d/%d (%.1f, %.1f, %.1f, beta %.1f): unreachable or outside RANGE\n",
            w+1,k,steps,q.x,q.y,q.z,q.beta);
          return false;
        }
        for(int i=0;i<N_AXES;i++)if(fabs(sol[best][i]-prev[i])>PATH_MAX_JUMP_DEG){
          Serial.printf("[PATH] segment %d point %d/%d: ID%d jumps %.1f deg (singularity / IK branch change)\n",
            w+1,k,steps,IDS[i],sol[best][i]-prev[i]);
          return false;
        }
        if(pathN>=MAX_PATH_PTS){Serial.printf("[PATH] more than %d sub-points: raise PATH STEP\n",MAX_PATH_PTS);return false;}
        for(int i=0;i<N_AXES;i++){pathQ[pathN][i]=float(sol[best][i]);prev[i]=sol[best][i];}
        pathLen[pathN]=float(len/steps);
        pathN++;
      }
      pathWpEnd[w]=pathN-1;
      if(verboseWp)Serial.printf("[PATH] WP%d (%.2f, %.2f, %.2f, beta %.2f): %d steps of %.2f mm, len %.1f mm -> cmd=[%.2f %.2f %.2f %.2f]\n",
        w+1,b.x,b.y,b.z,b.beta,steps,len/steps,len,prev[0],prev[1],prev[2],prev[3]);
      a=b;
    }
    return true;
  }
  // Start one synchronized sub-point move. All axes get pps so they finish together.
  bool pathStep(){
    const float*q=pathQ[pathIdx];
    Snapshot s[N_AXES];int32_t tp[N_AXES];uint32_t dp[N_AXES];
    double T=double(pathLen[pathIdx])/pathSpeedMm; // Cartesian speed limit [s]
    for(int i=0;i<N_AXES;i++){
      if(!readState(i,s[i])){failMove(i,"PATH: no response");return false;}
      if(alarm(s[i])||limitBits(s[i])||!(s[i].flags&F_SERVO)||moving(s[i])){failMove(i,"PATH: driver not ready",&s[i]);return false;}
      if(!degToPulse(i,q[i],tp[i])){failMove(i,"PATH: target pulse overflow");return false;}
      int64_t d=int64_t(tp[i])-s[i].cmd;dp[i]=uint32_t(d<0?-d:d);
      const double maxPps=fmin(mv[i].speedDeg*pulsesPerDeg(i),double(pathP1[i])); // joint speed limit
      if(dp[i]&&maxPps>0)T=fmax(T,dp[i]/maxPps);
    }
    if(!(T>0))T=0.001;
    for(int i=0;i<N_AXES;i++){
      if(!dp[i])continue;
      uint32_t pps=uint32_t(ceil(dp[i]/T));
      if(pps<=pathP2[i])pps=pathP2[i]+1;     // drive needs speed > P2 (this axis then arrives a bit early)
      if(pps>pathP1[i])pps=pathP1[i];
      if(!absMove(i,tp[i],pps,s[i].cmd)){failMove(i,"PATH: move command not acknowledged");return false;}
      Motion&m=mv[i];
      m.busy=true;m.target=tp[i];m.startAt=millis();m.lastReport=m.startAt;m.startCmd=s[i].cmd;
      m.accDecMs=pathAccDec[i];m.progressCmd=s[i].cmd;m.progressAt=m.startAt;
      m.timeout=uint32_t(((uint64_t(dp[i])*1000ULL)/pps)*3+pathAccDec[i]+MOVE_EXTRA_TIMEOUT_MS);
    }
    return true;
  }
  // ---- SMOOTH mode ----
  const float* pathPoint(int k) const {return k<0?pathQ0:pathQ[k];}
  // Segment durations: Cartesian speed, each joint's SPEED and the drive's P1 all respected.
  void pathTiming(){
    double tau=0;
    for(int k=0;k<pathN;k++){
      double T=double(pathLen[k])/pathSpeedMm;
      for(int i=0;i<N_AXES;i++){
        const double dpul=fabs(double(pathPoint(k)[i])-pathPoint(k-1)[i])*pulsesPerDeg(i);
        const double maxPps=fmin(mv[i].speedDeg*pulsesPerDeg(i),double(pathP1[i]));
        if(maxPps>0)T=fmax(T,dpul/maxPps);
      }
      if(T<0.05)T=0.05;
      pathDur[k]=float(T);tau+=T;pathTau[k]=float(tau);
    }
  }
  // Command segment s: velocity of segment s, target one sub-point ahead (or Q(s) where this axis
  // reverses direction). Running axes get overrides, stopped axes a fresh absolute move.
  bool pathStreamCommand(int s){
    const int nx=s+1<pathN?s+1:s;
    for(int i=0;i<N_AXES;i++){
      Snapshot st;
      if(!readState(i,st)){failMove(i,"PATH: no response");return false;}
      if(alarm(st)||limitBits(st)||!(st.flags&F_SERVO)){failMove(i,"PATH: driver alarm/limit/servo off",&st);return false;}
      const double a=pathPoint(s-1)[i], b=pathPoint(s)[i], c=pathPoint(nx)[i];
      const bool reverses=(b-a)*(c-b)<0;           // stop exactly at Q(s) before turning back
      int32_t tp;
      if(!degToPulse(i,float(reverses?b:c),tp)){failMove(i,"PATH: target pulse overflow");return false;}
      double ppsD=fabs(b-a)*pulsesPerDeg(i)/pathDur[s];
      uint32_t pps=uint32_t(ceil(ppsD));
      const uint32_t minPps=pathP2[i]+1>OVR_MIN_PPS?pathP2[i]+1:OVR_MIN_PPS;
      if(pps<minPps)pps=minPps;
      if(pps>pathP1[i])pps=pathP1[i];
      pathWantPps[i]=pps;
      bool run=moving(st), ok=false;
      // PositionAbsOverride while running. NACK 0x85 = refused in the current motion state (e.g. the
      // axis is just stopping): re-read and retry briefly. 0x34 is only valid once it has stopped.
      for(int attempt=0;run&&!ok&&attempt<OVR_RETRIES;attempt++){
        uint8_t p4[4];put32(p4,uint32_t(tp));Reply r;
        ok=transact(i,0x38,p4,4,r);
        if(ok)break;
        if(r.status!=ST_REFUSED&&r.status!=ST_NO_REPLY){failMove(i,"PATH: position override not acknowledged",&st);return false;}
        delay(15);
        if(!readState(i,st)){failMove(i,"PATH: no response");return false;}
        if(alarm(st)||limitBits(st)||!(st.flags&F_SERVO)){failMove(i,"PATH: driver alarm/limit/servo off",&st);return false;}
        run=moving(st);
      }
      if(ok){if(!pathApplySpeed(i))return false;continue;}
      if(run){failMove(i,"PATH: position override refused repeatedly",&st);return false;}
      if(tp==st.cmd)continue;                       // idle and already there
      if(!absMove(i,tp,pps,st.cmd)){failMove(i,"PATH: move not acknowledged",&st);return false;}
      pathLastPps[i]=pps;
    }
    return true;
  }
  // VelocityOverride for a running axis. A refusal (0x85) or a lost reply is not a fault: the axis keeps its previous,
  // already validated speed towards a valid target, and the 200 ms safety poll tries again.
  bool pathApplySpeed(int i){
    if(pathWantPps[i]==pathLastPps[i])return true;
    uint8_t p4[4];put32(p4,pathWantPps[i]);Reply r;
    if(transact(i,0x3A,p4,4,r)){pathLastPps[i]=pathWantPps[i];return true;}
    if(r.status==ST_REFUSED||r.status==ST_NO_REPLY)return true;
    failMove(i,"PATH: velocity override not acknowledged");return false;
  }
  void pathStreamService(){
    const uint32_t now=millis();
    const double el=(now-pathT0)/1000.0;
    int s=pathSeg<0?0:pathSeg;
    while(s<pathN-1&&el>=pathTau[s])s++;
    while(pathWpDone<nWp&&s>pathWpEnd[pathWpDone]){
      Serial.printf("[PATH] reached WP%d/%d\n",pathWpDone+1,nWp);pathWpDone++;
    }
    if(el>=pathTau[pathN-1]){
      // Last target (Q(N-1)) was already commanded; let pollMoves() wait for every axis to settle.
      int32_t tp;
      for(int i=0;i<N_AXES;i++){
        if(!degToPulse(i,pathQ[pathN-1][i],tp)){failMove(i,"PATH: target pulse overflow");return;}
        Snapshot st;if(!readState(i,st)){failMove(i,"PATH: no response");return;}
        Motion&m=mv[i];
        m.busy=true;m.target=tp;m.startAt=now;m.lastReport=now;m.startCmd=st.cmd;m.accDecMs=pathAccDec[i];
        m.progressCmd=st.cmd;m.progressAt=now;m.timeout=pathAccDec[i]+MOVE_EXTRA_TIMEOUT_MS;
        if(!moving(st)&&st.cmd!=tp){               // e.g. reversed axis that stopped one point early
          if(!absMove(i,tp,pathLastPps[i]?pathLastPps[i]:OVR_MIN_PPS,st.cmd)){failMove(i,"PATH: final move not acknowledged",&st);return;}
        }
      }
      pathFinishing=true;pathIdx=pathN;
      return;
    }
    if(s!=pathSeg){pathSeg=s;pathLastCheck=now;pathStreamCommand(s);return;}
    if(now-pathLastCheck>=200){                     // safety poll between segment boundaries
      pathLastCheck=now;
      for(int i=0;i<N_AXES;i++){
        Snapshot st;
        if(!readState(i,st)){failMove(i,"PATH: no response");return;}
        if(alarm(st)||limitBits(st)||!(st.flags&F_SERVO)){failMove(i,"PATH: driver alarm/limit/servo off",&st);return;}
        if(moving(st)&&!pathApplySpeed(i))return;   // retry a speed change the drive refused earlier
      }
    }
  }
  // Called from tick() while pathActive and no axis is busy.
  void pathService(){
    if(fault){pathActive=false;Serial.println("[PATH] ABORTED (fault/STOP). Path not finished.");return;}
    if(pathSmooth&&!pathFinishing){pathStreamService();return;}
    if(pathIdx>0&&pathWpDone<nWp&&pathIdx-1==pathWpEnd[pathWpDone]){
      Serial.printf("[PATH] reached WP%d/%d\n",pathWpDone+1,nWp);pathWpDone++;
    }
    if(pathIdx>=pathN){
      pathActive=false;
      Serial.printf("[PATH] DONE in %.1f s\n",(millis()-pathStartAt)/1000.0);
      showXYZ();return;
    }
    if(pathStep())pathIdx++;
    else pathActive=false;
  }
  bool pathCommand(char*tk[],int n){
    const char*c=tk[0];
    if(!strcmp(c,"WP")){
      if(n==2&&!strcmp(tk[1],"CLEAR")){nWp=0;Serial.println("[WP] cleared");return true;}
      if(n==2&&!strcmp(tk[1],"LIST")){
        if(!nWp)Serial.println("[WP] empty");
        for(int w=0;w<nWp;w++)Serial.printf("[WP%d] X=%.2f Y=%.2f Z=%.2f BETA=%.2f\n",w+1,wp[w].x,wp[w].y,wp[w].z,wp[w].beta);
        return true;
      }
      double v[4];
      if(n==6&&!strcmp(tk[1],"ADD")&&parseNum(tk[2],v[0])&&parseNum(tk[3],v[1])&&parseNum(tk[4],v[2])&&parseNum(tk[5],v[3])){
        if(nWp>=MAX_WP){Serial.printf("[WP] full (%d)\n",MAX_WP);return true;}
        Pose p;p.x=v[0];p.y=v[1];p.z=v[2];p.beta=v[3];
        double sol[4][N_AXES];int ns=inverseKin(p,sol);
        if(!ns||chooseSolution(p,sol,ns,nullptr,false)<0){
          Serial.printf("[WP] (%.2f, %.2f, %.2f, beta %.2f) unreachable or outside RANGE -> not added\n",v[0],v[1],v[2],v[3]);return true;
        }
        wp[nWp++]=p;
        Serial.printf("[WP%d] added X=%.2f Y=%.2f Z=%.2f BETA=%.2f\n",nWp,v[0],v[1],v[2],v[3]);return true;
      }
      Serial.println("[INPUT] WP ADD <x> <y> <z> <beta> | WP LIST | WP CLEAR");return true;
    }
    if(strcmp(c,"PATH"))return false;
    double v=0;
    if(n==3&&!strcmp(tk[1],"STEP")&&parseNum(tk[2],v)){
      if(v<1.0||v>50.0){Serial.println("[PATH] STEP 1..50 mm");return true;}
      pathStepMm=v;Serial.printf("[PATH] step %.1f mm\n",v);return true;
    }
    if(n==3&&!strcmp(tk[1],"SPEED")&&parseNum(tk[2],v)){
      if(v<1.0||v>200.0){Serial.println("[PATH] SPEED 1..200 mm/s");return true;}
      pathSpeedMm=v;Serial.printf("[PATH] speed %.1f mm/s (also limited by each SPEED <id>)\n",v);return true;
    }
    if(n==2&&!strcmp(tk[1],"CHECK")){
      if(pathPlan(true))Serial.printf("[PATH] OK: %d sub-points, step %.1f mm. No motion.\n",pathN,pathStepMm);
      return true;
    }
    if(n==2&&!strcmp(tk[1],"RUN")){
      for(int i=0;i<N_AXES;i++){
        Snapshot s;uint32_t pps=0,accDec=0;
        if(!angleReady(i,s,pps,&accDec))return true;   // fault, homed, busy, config, driver, P1/P2/P5
        if(!readParameter(i,1,pathP1[i])||!readParameter(i,2,pathP2[i])){Serial.printf("[PATH] ID%d param read fail\n",IDS[i]);return true;}
        pathAccDec[i]=accDec;
      }
      if(!pathPlan(true))return true;
      pathTiming();
      Serial.printf("[PATH] RUN %d sub-points, %.1f mm/s, step %.1f mm, %s, ~%.1f s. STOP: '!' + Enter or ESTOP\n",
        pathN,pathSpeedMm,pathStepMm,pathSmooth?"SMOOTH":"STEP",double(pathTau[pathN-1]));
      pathIdx=0;pathWpDone=0;pathSeg=-1;pathFinishing=false;
      for(int i=0;i<N_AXES;i++)pathLastPps[i]=pathWantPps[i]=0;
      pathStartAt=pathT0=pathLastCheck=millis();pathActive=true;
      return true;
    }
    if(n==3&&!strcmp(tk[1],"SMOOTH")&&(!strcmp(tk[2],"ON")||!strcmp(tk[2],"OFF"))){
      pathSmooth=!strcmp(tk[2],"ON");
      Serial.printf("[PATH] %s\n",pathSmooth?"SMOOTH ON: continuous (position/velocity override)":"SMOOTH OFF: stop at every sub-point");
      return true;
    }
    Serial.println("[INPUT] PATH CHECK | PATH RUN | PATH STEP <mm> | PATH SPEED <mm/s> | PATH SMOOTH ON|OFF");
    return true;
  }
  void showConfig(){
    for(int i=0;i<N_AXES;i++){
      const Motion&m=mv[i];
      Serial.printf("[CFG ID%d] PPR=%lu GEAR=%.4f OFFSET=%.3f SIGN=%+d RANGE=",IDS[i],(unsigned long)m.ppr,m.gear,m.offsetDeg,m.sign);
      if(m.rangeSet)Serial.printf("[%.3f, %.3f]",m.minDeg,m.maxDeg);else Serial.print("NOT SET");
      Serial.printf(" SPEED=%.2f deg/s pulse/deg=%.4f\n",m.speedDeg,pulsesPerDeg(i));
    }
  }
  // Returns true when the line was an angle command (handled here).
  bool angleCommand(const char*line){
    char buf[100];strncpy(buf,line,sizeof(buf)-1);buf[sizeof(buf)-1]=0;
    char*tk[8]={};int n=0;
    for(char*p=strtok(buf," \t");p&&n<8;p=strtok(nullptr," \t"))tk[n++]=p;
    if(!n)return false;
    const char*c=tk[0];
    if(!strcmp(c,"POS")&&n==1){showPositions();return true;}
    if(!strcmp(c,"CONFIG")&&n==1){showConfig();return true;}
    if(pathCommand(tk,n))return true;
    if(kinematicsCommand(tk,n))return true;
    bool isCfg=!strcmp(c,"PPR")||!strcmp(c,"GEAR")||!strcmp(c,"OFFSET")||!strcmp(c,"RANGE")||!strcmp(c,"SPEED")||!strcmp(c,"SIGN");
    bool isMove=!strcmp(c,"GOTO")||!strcmp(c,"MOVE");
    if(!isCfg&&!isMove)return false;
    if(isMove&&!strcmp(c,"GOTO")&&n==6&&!strcmp(tk[1],"ALL")){
      double d[N_AXES];
      for(int i=0;i<N_AXES;i++)if(!parseNum(tk[2+i],d[i])){Serial.println("[INPUT] GOTO ALL <d1> <d2> <d3> <d4>");return true;}
      gotoAll(d,"GOTO ALL");
      return true;
    }
    int i=-1;double v=0;
    if(n<3||!parseId(tk[1],i)||!parseNum(tk[2],v)||(n!=3&&!(!strcmp(c,"RANGE")&&n==4))){
      Serial.println("[INPUT] GOTO <id> <deg> | MOVE <id> <deg> | PPR/GEAR/OFFSET/SPEED <id> <value> | RANGE <id> <min> <max>");
      return true;
    }
    if(isCfg&&mv[i].busy){Serial.printf("[CFG ID%d] busy, wait for move to finish\n",IDS[i]);return true;}
    if(!strcmp(c,"GOTO")){startAngleMove(i,v,false);return true;}
    if(!strcmp(c,"MOVE")){
      Snapshot s;if(!readState(i,s)||!mv[i].ppr){Serial.printf("[MOVE ID%d] cannot read position / PPR not set\n",IDS[i]);return true;}
      // Relative to last commanded position, so small errors do not accumulate.
      startAngleMove(i,pulseToDeg(i,s.cmd)+v,true);return true;
    }
    if(!strcmp(c,"PPR")){
      if(v!=floor(v)||v<100||v>1000000){Serial.println("[PPR] 100..1000000 pulses per motor rev");return true;}
      mv[i].ppr=uint32_t(v);Serial.printf("[PPR ID%d] %lu pulse/rev (must match driver P0 / encoder)\n",IDS[i],(unsigned long)mv[i].ppr);return true;
    }
    if(!strcmp(c,"GEAR")){
      if(!(v>0)||v>10000){Serial.println("[GEAR] ratio > 0 (motor rev per output rev)");return true;}
      mv[i].gear=v;Serial.printf("[GEAR ID%d] %.4f\n",IDS[i],v);return true;
    }
    if(!strcmp(c,"OFFSET")){
      if(fabs(v)>36000){Serial.println("[OFFSET] |deg| <= 36000");return true;}
      mv[i].offsetDeg=v;mv[i].rangeSet=false;
      Serial.printf("[OFFSET ID%d] home = %.3f deg. RANGE cleared, set it again.\n",IDS[i],v);return true;
    }
    if(!strcmp(c,"SIGN")){
      if(v!=1&&v!=-1){Serial.println("[SIGN] SIGN <id> 1 | -1");return true;}
      mv[i].sign=int8_t(v);mv[i].rangeSet=false;
      Serial.printf("[SIGN ID%d] %+d. RANGE cleared, set it again.\n",IDS[i],mv[i].sign);return true;
    }
    if(!strcmp(c,"SPEED")){
      if(!(v>0)||v>36000){Serial.println("[SPEED] deg/s > 0");return true;}
      mv[i].speedDeg=v;Serial.printf("[SPEED ID%d] %.2f deg/s\n",IDS[i],v);return true;
    }
    if(!strcmp(c,"RANGE")){
      double hi=0;
      if(n!=4||!parseNum(tk[3],hi)||!(v<hi)){Serial.println("[RANGE] RANGE <id> <minDeg> <maxDeg>, min < max");return true;}
      mv[i].minDeg=v;mv[i].maxDeg=hi;mv[i].rangeSet=true;
      Serial.printf("[RANGE ID%d] [%.3f, %.3f] deg (verify mechanically!)\n",IDS[i],v,hi);return true;
    }
    return true;
  }

  void showStatus(){
    for(int i=0;i<N_AXES;i++){
      Snapshot s;bool ok=readState(i,s);
      Serial.printf("[ID%d] comm=%d ORG_GPIO%d raw=%d filtered=%d homeZero=%d dir=%c budget=%lu escape=%lu\n",
        IDS[i],ok,ORG_PINS[i],org[i].raw,org[i].stable,axes[i].zero,
        axes[i].dir>0?'+':(axes[i].dir<0?'-':'?'),(unsigned long)axes[i].maxTravel,
        (unsigned long)axes[i].maxEscape);
      if(ok)Serial.printf("  LIMIT+=%d LIMIT-=%d servo=%d moving=%d alarm=%d CMD=%ld ACT=%ld FLAGS=%08lX\n",
        !!(limitBits(s)&I_LP),!!(limitBits(s)&I_LM),!!(s.flags&F_SERVO),moving(s),alarm(s),
        (long)s.cmd,(long)s.act,(unsigned long)s.flags);
    }
    Serial.printf("[SYSTEM] phase=%s activeID=%d armed=%d fault=%d RS485 good=%lu fail=%lu crcFail=%lu\n",
      phaseName(phase),active<0?0:IDS[active],armed,fault,(unsigned long)good,(unsigned long)bad,(unsigned long)crcBad);
  }
  void command(char *line){
    if(!strcmp(line,"STOP")||!strcmp(line,"ESTOP")){
      bool emerg=!strcmp(line,"ESTOP");
      const int i=active;
      armed=false;fault=true;phase=FAULT;
      j5.hold();
      if(pathActive){pathActive=false;Serial.println("[PATH] ABORTED by STOP");}
      // Prioritize stopping active axis, then request STOP on other axes.
      if(i>=0){if(!stop(i,emerg)&&!emerg)stop(i,true);}
      for(int j=0;j<N_AXES;j++){
        mv[j].busy=false; // encoder position kept: homed axes stay homed (UNHOME to force)
        if(j!=i){if(!stop(j,emerg)&&!emerg)stop(j,true);}
      }
      Serial.println("[STOP] Sent to all IDs; physically verify standstill. Not a hardwired E-stop.");return;
    }
    if(!strcmp(line,"LOG ON")||!strcmp(line,"LOG OFF")){
      verbose=!strcmp(line,"LOG ON");
      Serial.printf("[LOG] homing chunk log %s\n",verbose?"ON":"OFF");return;
    }
    if(running(phase)){Serial.println("[BUSY] only STOP/ESTOP/LOG allowed during motion");return;}
    if(j5.command(line))return;          // independent of the 4 drivers: also while they move
    if(pathActive&&strcmp(line,"POS")&&strcmp(line,"XYZ")&&strcmp(line,"STATE")){
      Serial.println("[BUSY] PATH running: STOP/ESTOP ('!' + Enter), POS, XYZ, STATE only");return;
    }
    if(anyMoveBusy()&&strncmp(line,"POS",3)&&strncmp(line,"GOTO ",5)&&strncmp(line,"MOVE ",5)
       &&strcmp(line,"STATE")&&strcmp(line,"CONFIG")&&strcmp(line,"XYZ")
       &&strncmp(line,"FK ",3)&&strncmp(line,"IK ",3)){
      Serial.println("[BUSY] angle move running: STOP/ESTOP, POS, XYZ, FK, IK, STATE, CONFIG, GOTO/MOVE (other axis) only");return;
    }
    if(!strcmp(line,"HELP")){
      Serial.println("STATE | PARAM | SERVO <id> ON/OFF  (id=1..4) | SERVO ALL ON/OFF");
      Serial.println("ALARM <id> | ALARM ALL   [read alarm; no motion]");
      Serial.println("RESET ALARM <id> CONFIRM  [manual only; fix cause first]");
      Serial.println("DIR <id> +/- | BUDGET <id> <pulses> | ESCAPE <id> <pulses>");
      Serial.println("ARM | HOME (order ID2,ID3,ID4,ID1; homed axes skipped) | UNHOME <id>|ALL");
      Serial.println("HOMESPEED <25..150>  [homing speed in % of the default]");
      Serial.println("CLEAR FAULT | STOP | ESTOP | LOG ON/OFF");
      Serial.println("Quick STOP: press '!' or ESC (no Enter needed)");
      Serial.println("--- ANGLE (after HOME COMPLETE) ---");
      Serial.println("PPR <id> <pulse/motor rev> | GEAR <id> <motor rev per output rev>");
      Serial.println("OFFSET <id> <deg at home> | RANGE <id> <minDeg> <maxDeg> | SPEED <id> <deg/s>");
      Serial.println("GOTO <id> <deg>  [absolute, 0x34] | MOVE <id> <+/-deg>  [relative, 0x35]");
      Serial.println("GOTO ALL <d1> <d2> <d3> <d4> | POS | CONFIG | SIGN <id> 1|-1");
      Serial.println("--- JOINT 5 (servo, 90 = middle) ---");
      Serial.println("J5 | J5 <deg> | J5 MOVE <+/-deg> | J5 SPEED <deg/s> | J5 OFF | J5 HOLD ON|OFF");
      Serial.println("--- KINEMATICS (mm, BETA deg: 0=tool down, 90=horizontal) ---");
      Serial.println("XYZ | FK <c1> <c2> <c3> <c4> | IK <x> <y> <z> <beta> | GOTOXYZ <x> <y> <z> <beta>");
      Serial.println("--- STRAIGHT-LINE PATH (current pose -> WP1 -> WP2 ...) ---");
      Serial.println("WP ADD <x> <y> <z> <beta> | WP LIST | WP CLEAR | PATH STEP <mm> | PATH SPEED <mm/s>");
      Serial.println("PATH CHECK  [validate, no motion] | PATH RUN | PATH SMOOTH ON|OFF (default ON)");
      return;
    }
    if(angleCommand(line))return;
    if(!strcmp(line,"STATE")||!strcmp(line,"SENSOR")){showStatus();return;}
    if(!strcmp(line,"ALARM ALL")){
      for(int i=0;i<N_AXES;i++)showAlarm(i);
      return;
    }
    int requestedAlarmId=0;
    char extraAlarmToken[20]={};
    if(sscanf(line,"ALARM %d %19s",&requestedAlarmId,extraAlarmToken)>=1){
      if(requestedAlarmId<1||requestedAlarmId>N_AXES||extraAlarmToken[0]){
        Serial.println("[INPUT] ALARM <id> (id=1..4) or ALARM ALL");return;
      }
      showAlarm(requestedAlarmId-1);
      return;
    }
    int resetId=0;
    char resetConfirm[20]={};
    if(sscanf(line,"RESET ALARM %d %19s",&resetId,resetConfirm)>=1){
      if(resetId<1||resetId>N_AXES||strcmp(resetConfirm,"CONFIRM")){
        Serial.println("[INPUT] RESET ALARM <id> CONFIRM (fix cause first!)");return;
      }
      manualAlarmReset(resetId-1);
      return;
    }
    if(!strcmp(line,"PARAM")){
      for(int i=0;i<N_AXES;i++){
        Serial.printf("[PARAM ID%d]",IDS[i]);
        const uint8_t list[]={1,2,5,15,16,17,18,19,20,21,22,23,24,28,29};
        bool okAll=true;
        for(uint8_t p:list){uint32_t val=0;if(!readParameter(i,p,val)){Serial.println(" READ FAIL");okAll=false;break;}
          Serial.printf(" P%d=%ld",p,(long)(int32_t)val);}
        if(okAll)Serial.println();
      }return;
    }
    if(!strcmp(line,"CLEAR FAULT")){
      for(int i=0;i<N_AXES;i++){
        // ORG/LIMIT no longer block: HOME can escape a start LIMIT, homed axes rest on ORG.
        Snapshot s;if(!readState(i,s)||moving(s)||alarm(s)){
          Serial.printf("[CLEAR FAULT] blocked by ID%d state (moving/alarm/no comm)\n",IDS[i]);return;
        }
      }
      fault=false;phase=IDLE;active=-1;seqPos=-1;armed=false;
      for(int i=0;i<N_AXES;i++)mv[i].busy=false;
      Serial.println("[CLEAR FAULT] controller reset; no driver alarm reset");return;
    }
    if(!strcmp(line,"SERVO ALL ON")||!strcmp(line,"SERVO ALL OFF")){
      bool on=!strcmp(line,"SERVO ALL ON");
      // Check all four first: send nothing unless every driver is idle (and alarm-free for ON).
      for(int i=0;i<N_AXES;i++){
        Snapshot s;
        if(!readState(i,s)||moving(s)){
          Serial.printf("[SERVO ALL] ID%d not idle / no response -> nothing sent\n",IDS[i]);return;
        }
        if(on&&(s.flags&(F_ALARM|F_ESTOP))){
          Serial.printf("[SERVO ALL] ID%d alarm or E-stop active -> nothing sent. Use ALARM %d\n",IDS[i],IDS[i]);return;
        }
      }
      armed=false;
      if(!on)Serial.println("[SERVO ALL OFF] WARNING: all axes become free, support the arm against gravity!");
      int ok=0;
      for(int i=0;i<N_AXES;i++){
        bool ack=servoCmd(i,on);ok+=ack;
        Serial.printf("[SERVO ID%d] %s ACK=%d\n",IDS[i],on?"ON":"OFF",ack);
      }
      Serial.printf("[SERVO ALL %s] %d/%d acknowledged\n",on?"ON":"OFF",ok,N_AXES);
      return;
    }
    int id=0;char token[20]={};unsigned long val=0;
    if(sscanf(line,"SERVO %d %19s",&id,token)==2 && (id>=1&&id<=N_AXES)){
      int i=id-1;if(strcmp(token,"ON")&&strcmp(token,"OFF")){Serial.println("[INPUT] use ON/OFF");return;}
      Snapshot s;if(!readState(i,s)||moving(s)){Serial.println("[SERVO] driver not idle");return;}
      // SERVO OFF does not depend on ORG; ensure the axis is mechanically secured.
      bool on=!strcmp(token,"ON");
      if(on&&(s.flags&(F_ALARM|F_ESTOP))){
        Serial.printf("[SERVO ID%d] blocked: alarm or E-stop active. Use ALARM %d\n",id,id);
        return;
      }
      Serial.printf("[SERVO ID%d] ACK=%d\n",id,servoCmd(i,on));return;
    }
    if(sscanf(line,"HOMESPEED %lu %19s",&val,token)==1){
      if(val<HOME_PCT_MIN||val>HOME_PCT_MAX){
        Serial.printf("[HOMESPEED] %lu..%lu %%\n",(unsigned long)HOME_PCT_MIN,(unsigned long)HOME_PCT_MAX);return;
      }
      homePct=uint32_t(val);armed=false;       // ARM checks the new speed against P1/P2
      Serial.printf("[HOMESPEED] %lu %% |",val);
      for(int i=0;i<N_AXES;i++)
        if(mv[i].ppr)Serial.printf(" ID%d=%.1f deg/s",IDS[i],searchPps(i)/pulsesPerDeg(i));
      Serial.println();return;
    }
    if(fault){Serial.println("[LOCK] FAULT latched, diagnose first");return;}
    if(sscanf(line,"DIR %d %19s",&id,token)==2&&(id>=1&&id<=N_AXES)){
      if(strcmp(token,"+")&&strcmp(token,"-")){Serial.println("[INPUT] DIR sign + or -");return;}
      axes[id-1].dir=token[0]=='+'?1:-1;armed=false;
      Serial.printf("[DIR ID%d] %c selected (verify actual mechanical direction)\n",id,token[0]);return;
    }
    if(sscanf(line,"BUDGET %d %lu",&id,&val)==2&&(id>=1&&id<=N_AXES)){
      if(val<CHUNK_PULSES[id-1]||val>1000000UL){Serial.println("[BUDGET] invalid measured travel");return;}
      axes[id-1].maxTravel=uint32_t(val);armed=false;
      Serial.printf("[BUDGET ID%d] %lu pulses\n",id,val);return;
    }
    if(sscanf(line,"ESCAPE %d %lu",&id,&val)==2&&(id>=1&&id<=N_AXES)){
      if(val<CHUNK_PULSES[id-1]||val>1000000UL){Serial.println("[ESCAPE] invalid measured escape distance");return;}
      axes[id-1].maxEscape=uint32_t(val);armed=false;
      Serial.printf("[ESCAPE ID%d] %lu pulses\n",id,val);return;
    }
    if(!strcmp(line,"ARM")){
      armed=false;
      if(phase!=IDLE&&phase!=DONE){Serial.println("[LOCK] not idle");return;}
      if(!settingsReady())return;
      sampleOptical();
      if(!allOrgClear()){Serial.println("[LOCK] at least one ORG is active");return;}
      if(!allDriversReady())return;
      armed=true;armedAt=millis();
      Serial.print("[ARMED] 15 sec: HOME order ID2 -> ID3 -> ID4 -> ID1, to home:");
      for(int k=0;k<N_AXES;k++)if(!axes[HOME_ORDER[k]].zero)Serial.printf(" ID%d",IDS[HOME_ORDER[k]]);
      Serial.println();return;
    }
    if(!strcmp(line,"HOME")){
      if(!armed||uint32_t(millis()-armedAt)>ARM_WINDOW_MS){Serial.println("[HOME] ARM first");armed=false;return;}
      armed=false;
      sampleOptical();
      if(!settingsReady()||!allOrgClear()||!allDriversReady()){
        Serial.println("[HOME] prerequisites not satisfied for ALL 4 drivers");return;
      }
      int sp=nextSeqPos(0);
      if(sp<0){phase=DONE;Serial.println("[HOME] all axes already homed (UNHOME <id>|ALL to redo)");return;}
      phase=IDLE;seqPos=sp;
      for(int k=0;k<N_AXES;k++)if(axes[HOME_ORDER[k]].zero)Serial.printf("[HOME ID%d] already homed -> skip\n",IDS[HOME_ORDER[k]]);
      beginAxis(HOME_ORDER[sp]);
      return;
    }
    if(!strcmp(line,"UNHOME ALL")){
      for(int i=0;i<N_AXES;i++)axes[i].zero=false;
      armed=false;
      Serial.println("[UNHOME] all axes must be homed again");return;
    }
    if(sscanf(line,"UNHOME %d",&id)==1&&id>=1&&id<=N_AXES){
      axes[id-1].zero=false;armed=false;
      Serial.printf("[UNHOME ID%d] must be homed again\n",id);return;
    }
    Serial.println("[INPUT] unknown command, type HELP");
  }
public:
  void begin(){
    j5.begin();
    Serial.begin(115200);
    for(int i=0;i<N_AXES;i++)pinMode(ORG_PINS[i],INPUT); // external proper electrical interface required
    bus.begin(RS_BAUD,SERIAL_8N1,RX_PIN,TX_PIN);
    delay(250);sampleOptical();
    applyDefaults();
    Serial.println("\n=== FASTECH 4 DRIVER SEQUENTIAL HOME + ANGLE CONTROL | ID2 -> ID3 -> ID4 -> ID1 ===");
    Serial.println("ORG: ID1=GPIO25, ID2=GPIO26, ID3=GPIO27, ID4=GPIO14.");
    Serial.println("8 physical LIMIT signals: LIMIT+/- of each driver via its own CN1.");
    Serial.println("No motion on boot. DIR/BUDGET/ESCAPE/GEAR/RANGE/SPEED loaded from fixed defaults. ARM, then HOME.");
    Serial.println("ALARM 4: decode ID4; RESET ALARM 4 CONFIRM: manual reset after power issue repaired.");
    Serial.println("WARNING: Verify GPIO active polarity, travel distance, mechanical limits and hardwired E-stop.");
    showStatus();
    for(int i=0;i<N_AXES;i++){
      uint32_t p0=0;
      if(readParameter(i,0,p0)){
        mv[i].ppr=pprFromP0(p0);
        if(mv[i].ppr)Serial.printf("[CFG ID%d] P0=%lu -> PPR=%lu pulse/rev\n",IDS[i],(unsigned long)p0,(unsigned long)mv[i].ppr);
        else Serial.printf("[CFG ID%d] P0=%lu -> set PPR %d <encoder pulse/rev> manually\n",IDS[i],(unsigned long)p0,IDS[i]);
      }else Serial.printf("[CFG ID%d] P0 read fail -> set PPR manually\n",IDS[i]);
    }
    Serial.println("Angle control: after HOME COMPLETE use GOTO <id> <deg>. Type HELP.");
    for(int i=0;i<N_AXES;i++){Snapshot s;if(readState(i,s)&&moving(s)){
      active=i;fail("existing movement detected at boot");break;
    }}
    lastPoll=millis();lastPrint=millis();
  }
  void tick(){
    sampleOptical();
    j5.tick();
    while(Serial.available()){
      char c=char(Serial.read());
      if(c=='!'||c==27){ // single-key STOP: works without Enter, even while the log scrolls
        cmdLen=0;char s[]="STOP";command(s);continue;
      }
      if(c=='\r'||c=='\n'){
        if(cmdLen){cmd[cmdLen]=0;command(cmd);cmdLen=0;}
      }else if(size_t(cmdLen)+1<sizeof(cmd))cmd[cmdLen++]=char(toupper((unsigned char)c));
      else cmdLen=0;
    }
    uint32_t now=millis();
    if(armed&&uint32_t(now-armedAt)>ARM_WINDOW_MS){armed=false;Serial.println("[ARM] expired");}
    if(running(phase)&&active>=0&&org[active].stable&&!axes[active].orgBackoff&&(phase==SEARCH||phase==ESCAPE)){
      onOrg(active);return;
    }
    if(running(phase)&&uint32_t(now-lastPoll)>=POLL_MS){lastPoll=now;pollMotion();}
    else if(anyMoveBusy()&&uint32_t(now-lastPoll)>=POLL_MS){lastPoll=now;pollMoves();}
    if(pathActive&&!anyMoveBusy())pathService();
    if(!running(phase)&&!pathActive&&!anyMoveBusy()&&uint32_t(now-lastWatch)>=WATCH_MS){lastWatch=now;watchDrivers();}
    if(uint32_t(now-lastPrint)>=3000){lastPrint=now;
      if(running(phase)&&active>=0)Serial.printf("[RUN] ID%d phase=%s ORG=%d used=%lu/%lu\n",
        IDS[active],phaseName(phase),org[active].stable,(unsigned long)axes[active].used,
        (unsigned long)axes[active].maxTravel);
    }
  }
};

// Out-of-class definitions: required when the core compiles with C++11/14 (ESP32 core 2.x).
constexpr uint8_t FourAxisSoftwareHome::IDS[];
constexpr int FourAxisSoftwareHome::ORG_PINS[];
constexpr bool FourAxisSoftwareHome::ORG_ACTIVE_HIGH[];
constexpr int FourAxisSoftwareHome::HOME_ORDER[];
constexpr uint32_t FourAxisSoftwareHome::CHUNK_PULSES[];
constexpr uint32_t FourAxisSoftwareHome::SEARCH_PPS[];
constexpr int8_t FourAxisSoftwareHome::DEF_DIR[];
constexpr uint32_t FourAxisSoftwareHome::DEF_BUDGET[];
constexpr uint32_t FourAxisSoftwareHome::DEF_ESCAPE[];
constexpr double FourAxisSoftwareHome::DEF_GEAR[];
constexpr double FourAxisSoftwareHome::DEF_OFFSET[];
constexpr int8_t FourAxisSoftwareHome::DEF_SIGN[];
constexpr double FourAxisSoftwareHome::DEF_MIN_DEG[];
constexpr double FourAxisSoftwareHome::DEF_MAX_DEG[];
constexpr double FourAxisSoftwareHome::DEF_SPEED_DEG[];

FourAxisSoftwareHome robotHome;
void setup(){robotHome.begin();}
void loop(){robotHome.tick();}
