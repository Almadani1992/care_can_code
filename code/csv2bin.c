/* parse can-train-and-test CSV (timestamp,arbitration_id,data_field,attack) from stdin
   -> packed records: double ts, uint32 id, uint8 dlc, uint8 data[8], uint8 label, pad[2] (24 bytes) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#pragma pack(push,1)
typedef struct { double ts; uint32_t id; uint8_t dlc; uint8_t d[8]; uint8_t lab; uint8_t pad[2]; } rec;
#pragma pack(pop)
static int hv(char c){ if(c>='0'&&c<='9')return c-'0'; c|=32; if(c>='a'&&c<='f')return c-'a'+10; return -1; }
int main(){
  static char line[4096]; rec r; long n=0, bad=0;
  if(!fgets(line,sizeof line,stdin)) return 0;              /* header */
  while(fgets(line,sizeof line,stdin)){
    char *p=line, *q; memset(&r,0,sizeof r);
    r.ts=strtod(p,&q); if(q==p||*q!=','){bad++;continue;} p=q+1;
    uint32_t id=0; while(*p&&*p!=','){int h=hv(*p); if(h<0){break;} id=id*16+h; p++;} if(*p!=','){bad++;continue;} p++;
    int k=0; while(p[0]&&p[0]!=','&&p[1]&&p[1]!=','&&k<8){int a=hv(p[0]),b=hv(p[1]); if(a<0||b<0)break; r.d[k++]=(uint8_t)(a*16+b); p+=2;}
    while(*p&&*p!=',')p++; if(*p!=','){bad++;continue;} p++;
    r.id=id; r.dlc=(uint8_t)k; r.lab=(uint8_t)atoi(p);
    fwrite(&r,sizeof r,1,stdout); n++;
  }
  fprintf(stderr,"%ld rows %ld bad\n",n,bad); return 0;
}
