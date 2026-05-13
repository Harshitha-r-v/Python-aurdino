#include <Servo.h>
Servo myservo;  // create servo object to control a servo
int pos = 0;    // variable to store the servo position

int red = D2;
int green = D3;

int Buzzer = D5;

void setup() 
{
  Serial.begin(9600);
  
  myservo.attach(D8);  // attaches the servo on pin 9 to the servo object
  myservo.write(0);
  
  pinMode(Buzzer,OUTPUT);
  digitalWrite(Buzzer,0);
  pinMode(red,OUTPUT);
  pinMode(green, OUTPUT);
        digitalWrite(red,0);
      digitalWrite(green,0);
}


void loop() 
{
  //Serial.println("I am WOrking");
        digitalWrite(red,0);
      digitalWrite(green,0);
  
  if(Serial.available()>0)
  {
    
    int data_val = Serial.parseInt();
    
    if(data_val == 1)
    {
      myservo.write(90);
      digitalWrite(red,0);
      digitalWrite(green,1);
      digitalWrite(Buzzer,0);
      delay(3000);
      myservo.write(0);
    }
    
    else
    {
      myservo.write(0);
      digitalWrite(red,1);
      digitalWrite(green,0);
      digitalWrite(Buzzer,1);
      delay(2000);
      digitalWrite(Buzzer,0);
      
      
    }
    
    Serial.println(data_val);
    delay(3000);
  }
}
