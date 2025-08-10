#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define pi 3.14159265

static int DataNum;
static int DataP;
static int stepscale; 

static int total_iteration, warm, savestep;
static double lowE, maxE, scale; 
static double rho=1.0, temperature=1.0;
static int *bestx, sze,**modsave, maxpredictor, maxvar;
static double *refden, bestvalue, *fsave, accept_loc,total_loc;
static double **DataX, *DataY, *cor, PenaltyC;
static double lambda=0.01;
static double a=1,b=1, vn;

static int  WARM=1, samsize=10000, Stepscale=10000;
static int  GRID=2;
static double eps=0.001, Rho=0.001;
static double *Q2;

static int trainNum, testNum, kd;
static int LDataP;
static double **LDataX;

#include "nrutil.h"
#include "nrutil.c"
#include "lib.c"
#include "cost.c"
#include "metropini2.c"
#include "metmove2.c"
#include "Fdr.c"
#include "samcfunction.c"
#include "random.c"


int main(int argc, const char * argv[])
{
 int i,j;
 int stime;
 long ltime;
 int partnumber, parti;
 int *selectid, selectno;
 int *selectfail, selectfno;
 int *finalselect, finalno;
 int *randomlist;
 int datapcad;
 double energy_range, Qpoint1, Qpoint2;
 int simulation, simno=1;
 double my;
 FILE *ins;

 /* initialize the random number generator */
  ltime=time(NULL);
  stime=(unsigned int)ltime/2;
  srand(stime);
  
  
  /* Data input or Data generate*/
  /* LDataX, DataY, LDataP, DataNum, no intercept here*/
  LDataP=9988;
  DataNum=50;
  LDataX=dmatrix_(1,DataNum,1,LDataP);
  DataY=dvector_(1,DataNum);
  
  Qpoint1=0;
  Qpoint2=0;
    
  ins=fopen("/Users/sooyoungcheon/downloads/Select.log","w");
  fclose(ins);
  
  ins=fopen("/Users/sooyoungcheon/Documents/NowWorking/SAM/Real_mQTL/Real_mQTL/MSNeg.txt","r");
  if(ins==NULL) {printf("No data\n"); return 0; }
  for(i=1; i<=DataNum; i++)
     { fscanf(ins," %lf", &DataY[i]); }
  fclose(ins);
  for(i=1,my=0; i<=DataNum; i++) my+=DataY[i]/DataNum;
  for(i=1; i<=DataNum; i++) DataY[i]=DataY[i]-my;
  ins=fopen("/Users/sooyoungcheon/Documents/NowWorking/SAM/Real_mQTL/Real_mQTL/SNPm.txt","r");
  if(ins==NULL){ printf("No data\n"); return 0; }
  for(i=1; i<=DataNum; i++) 
    { 
      for(j=1; j<=LDataP; j++) fscanf(ins," %lf", &LDataX[i][j]);
    }
  fclose(ins);
  
  for(simulation=1;simulation<=simno;simulation++)   {
  
  selectid = ivector_(1, LDataP);
  for (i=1;i<= LDataP; i++) selectid[i] = 0;  selectno=0;
  selectfail = ivector_(1, LDataP);
  for (i=1; i<=LDataP; i++) selectfail[i] = 0;
  randomlist = ivector_(1,LDataP);
  /* Data partition: generate random indicate, decide the partnumber*/
  for (i=1; i<=LDataP;i++) randomlist[i]=i;
  partnumber = 20; 
  Qpoint1=0.15;
  Qpoint2=0.01;
  scale=1.0;
  energy_range = 100; /*1/scale is the energy range for a grid*/
      datapcad=0;
  if(partnumber>0) datapcad = ceil( LDataP*1.0/partnumber);
  for (parti=1; parti<=partnumber; parti++)
  { 
     /*generate the DataX, DataP*/
	if (parti<partnumber) DataP = datapcad + 1;
	else DataP = LDataP - datapcad * (partnumber-1) + 1;
	DataX = dmatrix_(1, DataNum, 1, DataP);
    for(i=1; i<=DataNum; i++)
	  { DataX[i][1]=1.0;
	  for(j=2; j<=DataP; j++) 
        {
		   DataX[i][j]=LDataX[i][randomlist[(parti-1)*datapcad+j-1]];
		}
	  }
	ins=fopen("/Users/sooyoungcheon/downloads/Select.log","a"); fprintf(ins, "Part%d\t:", parti);
	for(j=2; j<=DataP; j++) fprintf(ins," %d",randomlist[(parti-1)*datapcad+j-1]);
	fprintf(ins, "\n"); fclose(ins);
	/*parameter setting*/
	total_iteration=250*DataP;
	stepscale=10*DataP;
    warm=20*DataP;
    savestep =( floor(DataP/2)>1 ? floor(DataP/2):1);
	maxpredictor=45<DataP?45:DataP;
    maxvar=maxpredictor;
    vn=1/pow(DataP,0.75);
//	samc(parti,scale, energy_range);
    samc(0,scale,energy_range);
//	CV(parti);
	Q2=dvector_(1,DataP);
//	FDR(parti);
    FDR(0);
	/*choose variable from Q to selectid*/
	ins=fopen("/Users/sooyoungcheon/downloads/Select.log","a"); fprintf(ins, "IN\t:");
	selectfno=0;
	for (i=2;i<=DataP;i++) 
	{if(Q2[i]<Qpoint1) {selectid[selectno+1]=randomlist[(parti-1)*datapcad+i-1]; selectno++;
	                fprintf(ins,"%d ",selectid[selectno]);}
	 else {selectfail[selectfno+1]=randomlist[(parti-1)*datapcad+i-1]; selectfno++;}
     }
	fprintf(ins,"\n"); fclose(ins);
	free_dvector_(Q2,1,DataP);
    free_dmatrix_(DataX,1, DataNum, 1, DataP);
	/*2nd round partition select*/
	if (1 && selectfno<DataP-1 && selectfno>0 ){
	DataP = selectfno+1;
	DataX = dmatrix_(1, DataNum, 1, DataP);
	for(i=1; i<=DataNum; i++)
	  { DataX[i][1]=1.0;
	  for(j=2; j<=DataP; j++) 
        {
		   DataX[i][j]=LDataX[i][selectfail[j-1]];
		}
	  }
	total_iteration=250*DataP;
	stepscale=10*DataP;
    warm=20*DataP;
    savestep = ( floor(DataP/2)>1 ? floor(DataP/2):1);
	maxpredictor= 45<DataP?45:DataP;	
    maxvar=maxpredictor;
    vn=1/pow(DataP,0.75);
	samc(parti+200,scale, energy_range);
//    samc(0,scale,energy_range);
//	CV(parti+200);
	Q2=dvector_(1,DataP);
//	FDR(parti+200);
    FDR(0);
	ins=fopen("/Users/sooyoungcheon/downloads/Select.log","a"); fprintf(ins, "IN\t:");
	for (i=2;i<=DataP;i++)
	{if(Q2[i]<Qpoint1) {selectid[selectno+1]=selectfail[i-1]; selectno++;
	               fprintf(ins,"%d ",selectid[selectno]);
				   }
     }
	fprintf(ins,"\n"); fclose(ins); 
	free_dvector_(Q2,1,DataP);
	free_dmatrix_(DataX,1, DataNum, 1, DataP);
	}
  }
  /*firt stage screening result*/
  if (simno>1 && partnumber >=2){
    ins=fopen("/Users/sooyoungcheon/downloads/screen.log", "a");
    fprintf(ins,"simulationNo%d:\t%d ", simulation, selectno);
    fclose(ins);
  }
  /*final round selection*/
  if (1){
    if (partnumber==0) {selectno=LDataP; for(i=1;i<=LDataP;i++) selectid[i]=i;}
    DataP=selectno+1;
    DataX = dmatrix_(1, DataNum, 1, DataP);
    for(i=1; i<=DataNum; i++)
  	    { DataX[i][1]=1.0;
	    for(j=2; j<=DataP; j++) 
          {
		     DataX[i][j]=LDataX[i][selectid[j-1]];
		  }
	    }
	  ins=fopen("/Users/sooyoungcheon/downloads/Select.log","a");
      fprintf(ins, "FINAL:%d\t", parti);
	  for(j=2; j<=DataP; j++) fprintf(ins," %d",selectid[j-1]);
	  fprintf(ins, "\n"); fclose(ins);  
	  total_iteration=350*DataP;
	  stepscale=10*DataP;
      warm=20*DataP;
      savestep = ( floor(DataP/2)>1 ? floor(DataP/2):1);
//	  maxpredictor= floor(2.0*sqrt(DataNum));
      maxpredictor = 35<DataP ? 35: DataP;	
      maxvar=maxpredictor;
      vn=1/pow(DataP,0.75);
	  energy_range = 400;
  	  samc(0,scale, energy_range); //printf("samc pass\n");
//	  CV(0); printf("cv pass\n");
	  Q2=dvector_(1,DataP);
	  FDR(0); //printf("fdr pass\n");
	  /*choose variable from Q to selectid*/
	  
	  ins=fopen("/Users/sooyoungcheon/downloads/Select.log","a"); fprintf(ins, "IN\t:");
	  finalselect=ivector_(1,DataP);
	  for (finalno=0,i=2;i<=DataP;i++)
	  {if(Q2[i]<Qpoint2) {finalselect[finalno+1]=selectid[i-1]; finalno++; 
	                  fprintf(ins,"%d ", finalselect[finalno]);}
       }
	  fprintf(ins,"\n"); fclose(ins);
	  if(simno>1){
	    ins=fopen("/Users/sooyoungcheon/downloads/screen.log", "a");
	    for (i=1;i<=finalno;i++)
		fprintf(ins,"%d ", finalselect[i] );
		fprintf(ins,"\n");
        fclose(ins);	  
	  }
      free_dvector_(Q2,1,DataP);
      free_dmatrix_(DataX,1,DataNum,1,DataP);
      free_ivector_(finalselect,1,DataP);
	}
  free_ivector_(selectid,1,LDataP);
  free_ivector_(selectfail,1,LDataP);
  free_ivector_(randomlist,1,LDataP);
  } /*end simuation*/
  
 /*Full data selection without divide*/ 
 
  DataP=LDataP+1;
  DataX = dmatrix_(1, DataNum, 1, DataP);
  for(i=1; i<=DataNum; i++)
  	{ DataX[i][1]=1.0;
	 for(j=2; j<=DataP; j++) 
        {
			DataX[i][j]=LDataX[i][j-1];
		}
	}
	  ins=fopen("/Users/sooyoungcheon/downloads/Select.log","a"); fprintf(ins, "Whole Dataset:\n");
      fclose(ins);
	  total_iteration=350*DataP;
	  stepscale=10*DataP;
      warm=20*DataP;
      savestep = ( floor(DataP/2)>1 ? floor(DataP/2):1);
//	  maxpredictor= floor(2.0*sqrt(DataNum));
      maxpredictor = 35<DataP ? 35: DataP;	
      maxvar=maxpredictor;
      vn=1/pow(DataP,0.75);
	  energy_range = 400;
  	  samc(9,scale, energy_range); //printf("samc pass\n");
//	  CV(0); printf("cv pass\n");
	  Q2=dvector_(1,DataP);
	  FDR(9); //printf("fdr pass\n");
	  
	  
	  ins=fopen("/Users/sooyoungcheon/downloads/Select.log","a"); fprintf(ins, "IN\t:");
	  finalselect=ivector_(1,DataP);
	  for (finalno=0,i=2;i<=DataP;i++)
	  {if(Q2[i]<Qpoint2) {finalselect[finalno+1]=i-1; finalno++; 
	                  fprintf(ins,"%d ", finalselect[finalno]);}
       }
	  fprintf(ins,"\n"); fclose(ins);
      free_dvector_(Q2,1,DataP);
      free_dmatrix_(DataX,1,DataNum,1,DataP);
      free_ivector_(finalselect,1,DataP);
	  
  
  free_dmatrix_(LDataX,1,DataNum,1,LDataP);
  free_dvector_(DataY,1,DataNum);
}

