// Build: gcc -O2 -pthread -o dread tools/dread.c
// Random O_DIRECT reads from N threads (each thread = queue depth 1), like Tubali's readers.
// usage: dread FILE THREADS BLOCK_KB SECONDS
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
static const char *path; static long bs; static double secs; static off_t fsize;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
typedef struct {long n; double lat;} res_t;
static void *run(void *arg){
  res_t *r=arg; int fd=open(path,O_RDONLY|O_DIRECT); void *buf; if(posix_memalign(&buf,4096,bs)) return 0;
  unsigned s=(unsigned)(uintptr_t)arg*2654435761u; double end=now()+secs;
  while(now()<end){ off_t blocks=(fsize-bs)/4096; off_t off=((off_t)(rand_r(&s)%blocks))*4096;
    double t0=now(); if(pread(fd,buf,bs,off)<=0){perror("pread");break;} r->lat+=now()-t0; r->n++; }
  close(fd); return 0; }
int main(int c,char**v){ path=v[1]; int n=atoi(v[2]); bs=atol(v[3])*1024; secs=atof(v[4]);
  struct stat st; stat(path,&st); fsize=st.st_size; pthread_t t[64]; res_t r[64]={0};
  double t0=now(); for(int i=0;i<n;i++) pthread_create(&t[i],0,run,&r[i]); for(int i=0;i<n;i++) pthread_join(t[i],0);
  double el=now()-t0; long tot=0; double lat=0; for(int i=0;i<n;i++){tot+=r[i].n; lat+=r[i].lat;}
  printf("threads %2d  block %4ld KB: %6.0f MB/s  %6.0f reads/s  latency %.2f ms\n", n, bs/1024, tot*bs/el/1e6, tot/el, 1000*lat/tot); }
