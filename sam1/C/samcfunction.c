
int samc( int fname, double SCALE, double energy)
{
//int stime;
//long ltime;
//char frname[25];
    char Filename[150];//, Filename2[150], Filename3[150];
int *x,*y,*besty,*indx,dim,i,j,k,k0,v,iter,grid,Repeat;
double **hist,*mar,*mary,**DataZ,w,logw,totalweight,delta,fvalue;
//double *truebeta;
double sum,ss,min,max,ave,un,var,*fx,*pw, *model;
int WARN;
//double deviance, samave, samvar, z, sammom3,
double gamma=0.9;
    FILE *ins;//, *ins2;

/* initialize the random number generator */
/*
  ltime=time(NULL);
  stime=(unsigned int)ltime/2;
  srand(stime);
*/  
  sprintf(Filename, "ee_part%d.log", fname);
  ins=fopen(Filename,"w");
//  fprintf(ins, "random seed=%d gamma=%g\n", stime,gamma);
  fprintf(ins, "random seed: see other file\n");
  fclose(ins);
  
//  TrueP=5;
//  DataNum=112;
//  DataP=floor(DataNum*sqrt(DataNum*1.0));
//  stepscale=2000;

//  total_iteration=100*DataP;
//  warm=10*DataP;
 // savestep=500;
  grid=ceil(energy*SCALE);  /*150 is the selected energy range*/
  hist=dmatrix_(0,grid,1,4);
  refden=dvector_(0,grid);
//  scale=1.0;
//  maxpredictor=floor(2.0*sqrt(DataNum));
//  maxvar=maxpredictor;
//  vn=1.0/DataNum;
 

  x=ivector_(1,DataP);
  y=ivector_(1,DataP);
//  truex=ivector(1,DataP);
  bestx=ivector_(1,DataP);
  besty=ivector_(1,DataP);
//  DataX=dmatrix(1,DataNum,1,DataP);
  DataZ=dmatrix_(1,DataNum,1,DataP);
//  DataY=dvector_(1,DataNum);
  mar=dvector_(1,DataP);
  mary=dvector_(1,DataP);
  pw=dvector_(1,DataP);
  fx=dvector_(1,DataP);
  indx=ivector_(1,DataP);
  cor=dvector_(1,DataP);
  modsave=imatrix_(1,maxvar,1,DataP);
  fsave=dvector_(1,maxvar);
  model=dvector_(0,maxpredictor);
//  truebeta=dvector(1,DataP);

//  for (i=1 ; i<=DataP; i++) truebeta[i]=0;
//  for (i=1 ; i<=TrueP; i++) truebeta[i]=0.6*i;

//  PenaltyC=log(1.0*DataNum)+2.0*gamma*log(1.0*DataP);
for(v=0; v<1; v++){
/*
  ins=fopen("lymph.dat","r");
  if(ins==NULL){ printf("No data\n"); return 0; }
  for(i=1; i<=DataNum; i++){
     fscanf(ins, " %lf", &DataY[i]);
     DataX[i][1]=1.0;
     for(j=2; j<=DataP; j++) fscanf(ins, " %lf", &DataX[i][j]);
   }
  fclose(ins);
*/
//  sample(DataX, DataY,truebeta ,TrueP, 0.25, 1);
  WARN=0;
/*
  for (i=1; i<=DataNum; i++){
    printf("%d %g", i, DataY[i]);
    for (j=1; j<=DataP; j++)
    { printf(" %g", DataX[i][j]); }
    printf("\n");
  }
*/
  /*
  for(i=1; i<=9; i++) truex[i]=1;
  for(i=10; i<=DataP; i++) truex[i]=0;
  ftruevalue=cost(truex);
  printf("best cost=%g\n",ftruevalue);
  */
 
  min=1.0e+100; max=-1.0e+100; pw[1]=-exp(-0.1); 
  for(sum=var=0.0, i=2; i<=DataP; i++){
     for(j=1; j<=DataP; j++) x[j]=0;
     x[1]=x[i]=1; 
     fx[i]=cost(x);
     if(fx[i]<1.0e+100){ sum+=fx[i]; var+=fx[i]*fx[i]; }
     if(fx[i]<min) min=fx[i];
       else if(fx[i]>max) max=fx[i];
    }
  lowE=min-floor(20.0/SCALE);
  maxE=lowE+energy;
  ave=sum/(DataP-1.0); var=(var-(DataP-1.0)*ave*ave)/(DataP-2.0);
  for(i=2; i<=DataP; i++){
      pw[i]=-1.0*exp(-(fx[i]-min)/(5.0*sqrt(var))-0.1); 
      if(pw[i]> -0.0001) pw[i]=-0.0001;
    }
	if (DataP==2) pw[2]=-exp(-0.1);
/*  
  printf("min=%g max=%g\n", min, max); 
  for(i=1; i<=DataP; i++) printf(" %g", -pw[i]);
  printf("\n");
  */
  indexx(DataP, pw, indx);
  for(j=1; j<=DataP; j++){
      cor[j]=-1.0*pw[indx[j]];
      for(i=1; i<=DataNum; i++) DataZ[i][j]=DataX[i][indx[j]];
     }
  for(j=1; j<=DataP; j++) 
    for(i=1; i<=DataNum; i++) DataX[i][j]=DataZ[i][j];
  
 for(Repeat=1; Repeat<=1; Repeat++){

    /* initialization of samx */
    for(sum=0.0, i=1; i<=DataP; i++){ x[i]=0; y[i]=i; sum+=cor[i]; mar[i]=cor[i]; }
    for(i=1; i<=ceil(1.0*maxpredictor/3 ); i++){ /* 10= 1% of DATAP */
        un=rand()*1.0/RAND_MAX;
        ss=mar[1]/sum; k=1;
        while(un>ss && k<DataP-i+1){
              k++;
              ss+=mar[k]/sum;
             } 
         x[y[k]]=1; sum-=mar[k];
         for(j=k; j<=DataP-i; j++){ mar[j]=mar[j+1]; y[j]=y[j+1]; }
       } 
     fvalue=cost(x); k=0;
     while(k<=500){
        Metropolis_ini(x,&fvalue);
        k++; 
		if (fvalue < lowE) lowE = fvalue; maxE=lowE+energy;
//        if(k%100==0) printf("Initial iteration k=%d fvalue=%g\n",k, fvalue); 
       }
    bestvalue=fvalue;
    for(dim=0, i=1; i<=DataP; i++){ bestx[i]=x[i]; dim+=x[i]; }
/*
    deviance=2.0*fvalue-dim*PenaltyC;
    un=gammpln(0.5*(DataNum-dim),0.5*deviance,&tail);
    z=tail*inverse_normal_cdf_log(un);
*/    

//   ins=fopen("ee2.ful","a");  
//   ins2=fopen("ee2","a");

     totalweight=0.0;
     delta=0.0;
   for(i=1; i<=maxvar; i++) fsave[i]=1.0e+200;
   fsave[dim]=bestvalue; for(i=1; i<=DataP; i++) modsave[dim][i]=x[i];
   for(iter=1; iter<=warm+total_iteration; iter++){
       if(iter==1||WARN==1)
	      {iter = 1; WARN = 0;
		       /* Initialization HIST matrix*/
	      sze=grid;
		  maxE=lowE+energy;
          for(sum=0.0, ss=1.0, i=0; i<=sze; i++){ ss+=i; refden[i]=1.0; sum+=refden[i]; }
          for(i=0; i<=sze; i++) refden[i]/=sum;
          for(i=0; i<=sze; i++){
            hist[i][1]=lowE+i*1.0/SCALE; /*energy value*/
            hist[i][2]=0.0;  /*estimate of log area*/
            hist[i][3]=0.0;  /*visit time*/
            } 
		   accept_loc=total_loc=0.1; totalweight=0.0; 
		   for(i=1; i<=DataP; i++) mar[i]=0.0; 
		   for(i=1; i<=maxpredictor; i++) model[i]=0.0;
		  }
       
       if(iter<=stepscale) delta=rho;
           else delta=rho*stepscale/iter;

        metmove(x,&fvalue,hist,delta,&logw,&dim); 
/*
       if(bestvalue<lowE)
		{
		    printf("warning: small lowE suggested!\n");
			WARN=1; lowE=bestvalue-floor(20.0/SCALE);}
//
        if(iter>warm && iter%savestep==0){
           
           deviance=2.0*fvalue-dim*PenaltyC;
           un=gammpln(0.5*(DataNum-dim),0.5*deviance,&tail);
           z=tail*inverse_normal_cdf_log(un); 
         
             
           j=(iter-warm)/savestep; 
           if(j==1){ samave=z; samvar=0.0; skewness=0.0; sammom3=0.0; }
             else{
               j--;
               sammom3=(sammom3*j-3.0*(j-1)/(j+1)*(z-samave)*samvar+1.0*j*(j-1)/(j+1)/(j+1)*pow(z-samave,3))/(j+1);
               samvar=samvar*1.0*(j-1)/j+pow(z-samave,2)*1.0/(j+1);
               if(samvar==0.0) skewness=0.0;
                  else skewness=sammom3/pow(j*samvar/(j+1),1.5);
               samave=samave*1.0*j/(j+1)+z*1.0/(j+1);
              }
            
         
           indexx_convert_integer(DataP,indx,x,y);
           fprintf(ins, " %3d %g %g %g %g %g", dim,deviance,gamma,fvalue, logw,z); 
           fprintf(ins, " %3d %g %g",dim,fvalue,logw);
           for(i=1; i<=DataP; i++)
              if(y[i]==1) fprintf(ins, " %d", i);
           fprintf(ins,"\n");  

           fprintf(ins2, " %3d %g %g %g %g %g\n", dim,deviance,gamma,fvalue,logw,z);
           fprintf(ins2, " %3d %g %g\n", dim, fvalue, logw);
          }
*/
    //
       if(iter%100==0){
          printf("delta=%g iter=%d min=%g dim=%d %g  %g  %g\n",delta,iter,bestvalue,dim,fvalue,logw,gamma);
         }
     //
     
       if(iter>warm){  
          w=exp(logw);
          totalweight+=w;
          for(j=1; j<=DataP; j++) mar[j]+=x[j]*w; 
          model[dim]+=w; 
         }
        else if(iter==warm){
             max=hist[0][2];
             for(i=1; i<=sze; i++){
                 if(hist[i][2]>max) max=hist[i][2];
               }
             for(i=0; i<=sze; i++) hist[i][2]=hist[i][2]-max+5.0;
           }
     }
//   fclose(ins2); fclose(ins);
 
    for(i=1; i<=DataP; i++) mar[i]/=totalweight;
    for(i=1; i<=maxpredictor; i++) model[i]/=totalweight;
    indexx_convert_double(DataP,indx,mar,mary);
    indexx_convert_integer(DataP,indx,bestx,besty);

    for(sum=0.0,k0=0,i=0; i<=sze; i++)
       if(hist[i][3]<=0.0){ sum+=refden[i]; k0++; }
    if(k0>0) ave=sum/(sze+1-k0);
       else ave=0.0;
    for(i=0; i<=sze; i++) hist[i][2]=hist[i][2]+log(refden[i]+ave);
    max=hist[0][2];
    for(i=1; i<=sze; i++)
       if(hist[i][2]>max) max=hist[i][2];
    for(sum=0.0, i=0; i<=sze; i++){ hist[i][2]-=max; sum+=exp(hist[i][2]); }
    for(i=0; i<=sze; i++) hist[i][2]=hist[i][2]-log(sum)+log(100.0);

    ins=fopen(Filename,"a"); 
    fprintf(ins, "mutation rate=%g\n",accept_loc/total_loc);
    for(i=1; i<=maxpredictor; i++){
         fprintf(ins, " %2d %g\n", i, model[i]);
        }
    fprintf(ins, "\n");
    fprintf(ins, "bestvalue=%g\n",bestvalue);
    for(i=1; i<=DataP; i++)
      if(besty[i]==1) fprintf(ins, " %d", i);

    fprintf(ins,"\n"); 
    for(i=1; i<=maxvar; i++){
      if(fsave[i]<1.0e+200){
         for(j=1; j<=DataP; j++) bestx[j]=modsave[i][j];
         indexx_convert_integer(DataP,indx,bestx,besty);

         fprintf(ins, "dim=%d, fvalue=%g\n",i,fsave[i]);
         for(j=1; j<=DataP; j++) 
             if(besty[j]==1) fprintf(ins, " %d", j);
         fprintf(ins, "\n");
        }
      }
    fprintf(ins,"\n");
    fclose(ins);

    sprintf(Filename, "ee_part%d.est", fname);
    ins=fopen(Filename, "w");
    if(ins==NULL){ printf("Can't write to file\n"); return 1; }
	fprintf(ins, "delta=%g \n", delta);
    for(i=0; i<=sze; i++){
       hist[i][4]=exp(hist[i][2]);
       fprintf(ins, "%5d  %10.6f  %10.6f  %10.6f  %g\n",i,hist[i][1],hist[i][4],
               hist[i][3],hist[i][2]);
       hist[i][3]=0.0;
      }
   fprintf(ins,"\n\n");
   fclose(ins);

   sprintf(Filename, "ee_part%d.sol", fname);
   ins=fopen(Filename,"w");
   for(i=1; i<=DataP; i++) fprintf(ins, " %5d  %d  %g\n", i, besty[i],mary[i]);
   fprintf(ins, "\n"); 
   fclose(ins);  
 } /*end for repeat */
} /* end for v */

free_dmatrix_(hist,0,grid,1,4);
free_dvector_(refden,0,grid);
free_ivector_(x,1,DataP);
free_ivector_(y,1,DataP);
//free_ivector(truex,1,DataP);
free_ivector_(bestx,1,DataP);
free_ivector_(besty,1,DataP);
//free_dmatrix(DataX,1,DataNum,1,DataP);
free_dmatrix_(DataZ,1,DataNum,1,DataP);
//free_dvector(DataY,1,DataNum);
free_dvector_(mar,1,DataP);
free_dvector_(mary,1,DataP);
free_dvector_(pw,1,DataP);
free_dvector_(fx,1,DataP);
free_ivector_(indx,1,DataP);
free_dvector_(cor,1,DataP);
free_imatrix_(modsave,1,maxvar,1,DataP);
free_dvector_(fsave,1,maxvar);

return 0;
}
