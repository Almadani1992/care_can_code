/* candump log "(ts) can0 ID#DATA" from stdin -> same 24-byte records as csv2bin (label 0) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#pragma pack(push,1)
typedef struct { double ts; uint32_t id; uint8_t dlc; uint8_t d[8]; uint8_t lab; uint8_t pad[2]; } rec;
#pragma pack(pop)
static int hv(char c){ if(c>='0'&&c<='9')return c-'0'; c|=32; if(c>='a'&&c<='f')return c-'a'+10; return -1; }
int main(){ static char line[512]; rec r; long n=0,bad=0;
  while(fgets(line,sizeof line,stdin)){ char *p=strchr(line,'('); if(!p){bad++;continue;} memset(&r,0,sizeof r);
    r.ts=strtod(p+1,&p); p=strchr(p,' '); if(!p){bad++;continue;} p=strchr(p+1,' '); if(!p){bad++;continue;} p++;
    uint32_t id=0; while(*p&&*p!='#'){int h=hv(*p); if(h<0)break; id=id*16+h; p++;} if(*p!='#'){bad++;continue;} p++;
    int k=0; while(k<8){int a=hv(p[0]); if(a<0)break; int b=hv(p[1]); if(b<0)break; r.d[k++]=(uint8_t)(a*16+b); p+=2;}
    r.id=id; r.dlc=(uint8_t)k; fwrite(&r,sizeof r,1,stdout); n++; }
  fprintf(stderr,"%ld rows %ld bad\n",n,bad); return 0; }
