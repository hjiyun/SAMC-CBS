

void parameter_est(double **X, double *Y, double *b)
{
   double **A, **IA, **tX, **temp;
   int i,j;

   A=dmatrix_(1,kd,1,kd);
   IA=dmatrix_(1,kd,1,kd);
   tX=dmatrix_(1,kd,1,trainNum);
   temp=dmatrix_(1,kd,1,trainNum);
   
   for(i=1;i<=kd;i++)
     for(j=1;j<=trainNum;j++) 
       tX[i][j]=X[j][i];
   
   matrix_multiply(tX,X,A,kd,trainNum,kd);
   for (i=1; i<=kd; i++) A[i][i]+=0.00000001;
//for (i=1; i<=kd; i++) {for (j=1;j<=kd; j++) printf("%g ", A[i][j]); printf("\n");}
   matrix_inverse(A, IA, kd);  
   matrix_multiply(IA,tX,temp,kd,kd,trainNum);
   matrix_vector_prod(temp,Y,b, kd,trainNum);

   free_dmatrix_(A,1,kd,1,kd);
   free_dmatrix_(IA,1,kd,1,kd);
   free_dmatrix_(tX,1,kd,1,trainNum);
   free_dmatrix_(temp,1,kd,1,trainNum);
}

double MSE(double *x, double *y)
{
   double mse=0;
   int i;
   for (i=1; i<=testNum; i++) mse+=(x[i]-y[i])*(x[i]-y[i])/testNum;
   return (mse);
}

double CORR(double *x, double *y)
{
   double barx, bary,xy, x2, y2;
   double corr;
   int i;
   barx=0;bary=0; xy=0;x2=0;y2=0;
   for (i=1; i<=testNum; i++) 
   {
      barx+=x[i]/testNum; bary+=y[i]/testNum;
      xy+=x[i]*y[i]; 
      x2+=x[i]*x[i]; y2+=y[i]*y[i];
   }
   corr=(xy-testNum*barx*bary)/sqrt(x2-testNum*barx*barx)/sqrt(y2-testNum*bary*bary);
   return (corr);
}

double COEF(double *x, double *y)
{
   double barx, bary,xy, x2;
   double coef;
   int i;
   barx=0;bary=0; xy=0;x2=0;
   for (i=1; i<=testNum; i++) 
   {
      barx+=x[i]/testNum; bary+=y[i]/testNum;
      xy+=x[i]*y[i]; 
      x2+=x[i]*x[i]; 
   }
   coef=(xy-testNum*barx*bary)/(x2-testNum*barx*barx);
   return (coef);
}

double median(double *a,int n)
{
   double temp;
   int i,j;
   for(i=1;i<=n;i++)
     for(j=i+1;j<=n;j++)
     {
        if(a[i]>a[j])
        {
           temp=a[j];
           a[j]=a[i];
           a[i]=temp;
         }
      }

    if(n%2==0)
    return (a[n/2]+a[n/2+1])/2;
    else
    return a[n/2+1];
}



int CV(int fname)
{
   FILE *ins, *ins2;
   int i,j, iter, iterNum, index;
   double **train, **test; 
   double *trainy, *testy, *beta, *ypred;
   int modelsize;
   int *trainindex, *testindex, *model;  
   char Filename[150], Filename2[150];
   int c;
/*
   int stime;
   long ltime; 
*/
   //double temp;
   char string[1000];
   double un;
   double *mse, *corr, *coef;

// initialize the random number generator 
/*
   ltime=time(NULL);
  stime=(unsigned int)ltime/2; 
  srand(stime);
*/ 
   sprintf(Filename, "CVpart%d.log", fname);
   ins2=fopen(Filename ,"w");
   fclose(ins2);

//   DataP=3001;
//   DataNum=120;
   testNum=floor(DataNum/3);
   trainNum=DataNum-testNum;
//   maxpredictor=40;
   modelsize=maxpredictor;
   iterNum=300;

   DataX=dmatrix_(1,DataNum,1,DataP);
   DataY=dvector_(1,DataNum);
   trainindex=ivector_(1,trainNum);
   testindex=ivector_(1,testNum);
   ypred=dvector_(1,testNum);
   mse = dvector_(1, iterNum);
   corr= dvector_(1, iterNum);
   coef= dvector_(1, iterNum);
/*
  ins=fopen("Gen3001_stand.txt","r");
  if(ins==NULL){ printf("No data\n"); return 0; }
  for(i=1; i<=DataNum; i++) 
    { fscanf(ins, " %lf", &DataY[i]);
      DataX[i][1] = 1.0;
    }
  for(j=2; j<=DataP; j++){
     for(i=1; i<=DataNum; i++) fscanf(ins, " %lf", &DataX[i][j]);
   }
  fclose(ins);
*/
   sprintf(Filename2, "ee_part%d.log", fname);
   ins=fopen(Filename2,"r");
   for (i=1;i<=maxpredictor+5; i++) fgets(string, 1000, ins);

   for (kd=1;kd<=modelsize;kd++)
   {
      train=dmatrix_(1,trainNum,1,kd);
      trainy=dvector_(1,trainNum);
      test=dmatrix_(1,testNum,1,kd);
      testy=dvector_(1,testNum);
      model=ivector_(1,kd);
      beta=dvector_(1,kd);
      fgets(string,1000, ins);
      for (i=1; i<=kd; i++) fscanf(ins, " %d", &model[i]); 
      c=fgetc(ins); if (c == EOF) break;
//    printf("%d: ",kd); for (i=1; i<=kd; i++) printf(" %d", model[i]); printf("\n");//
      for (iter=1;iter<=iterNum; iter++)
      {
          i=0;j=0; index=1;
          while (i<trainNum && j<testNum)
          {    
             un=rand()*1.0/RAND_MAX;    
             if(un<=2.0/3) {i++; trainindex[i]=index; index++;}
             else {j++; testindex[j]=index; index++;}
          }                                                                         
          if (i==trainNum && j<testNum) for (j+=1;j<=testNum;j++) {testindex[j]=index; index++;}
          if (i<trainNum && j==testNum) for (i+=1;i<=trainNum; i++) {trainindex[i]=index; index++;}
//    printf("train:"); for (i=1; i<=trainNum; i++) printf("%d ", trainindex[i]); printf("\n");//
//    printf("test:");  for (i=1; i<=testNum; i++) printf("%d ", testindex[i]); printf("\n");//
          for (i=1; i<=trainNum; i++){
            trainy[i]=DataY[trainindex[i]];
            for (j=1; j<=kd; j++)
               train[i][j]=DataX[trainindex[i]][model[j]];
          }
          for (i=1; i<=testNum; i++){
            testy[i]=DataY[testindex[i]];
            for (j=1; j<=kd; j++)
               test[i][j]=DataX[testindex[i]][model[j]];
          }   
          parameter_est(train,trainy,beta);
//          printf("beta:"); for (i=1; i<=kd;i++) printf(" %g", beta[i]); printf("\n");
          matrix_vector_prod(test,beta,ypred, testNum,kd);
//          for (i=1; i<=testNum;i++) printf(" %g", ypred[i]); printf("\n");
          mse[iter]=MSE(ypred, testy); 
          corr[iter]=CORR(ypred, testy); 
          coef[iter]=COEF(testy, ypred);
//          printf("%g %g %g\n", mse[iter], corr[iter], coef[iter]);          
      }
      ins2=fopen(Filename, "a");
      fprintf(ins2,"%g %g %g ", median(mse, iterNum), median(corr, iterNum), median(coef, iterNum));
      fprintf(ins2,"\n");
      fclose(ins2);
       
      free_dmatrix_(train,1,trainNum,1,kd);
      free_dvector_(trainy,1,trainNum);
      free_dmatrix_(test,1,testNum,1,kd);
      free_dvector_(testy,1,testNum);
      free_ivector_(model,1,kd);
      free_dvector_(beta,1,kd);
   }
   fclose(ins);

//   free_dmatrix(DataX,1,DataNum,1,DataP);
   free_dvector_(ypred,1,testNum);
//   free_dvector(DataY,1,DataNum);
   free_ivector_(trainindex,1,trainNum);
   free_ivector_(testindex,1,testNum);
   free_dvector_(mse, 1, iterNum);
   free_dvector_(corr,1, iterNum);
   free_dvector_(coef,1, iterNum);
   
   return 0;
}


int FDR(int fname)
{
FILE *ins, *ins2;
int stime;
long ltime;
//char frname[25];
int  grid, bestgrid, rep, RG;
int *indx, *indx2,  *sam, *no, i, j, k, k1, k2, m, com, iter, sel, ok;
double **resam,*rez,*dis,*dif,*mu,*alpha,*beta,*prob,*logprob,*wei,*datax,*datap,*FDR, entropy;
double *Q;
//double *Q2;
    double delta,z,un,max,min,sum,tep,tep1,tep2,eta,dmu,dalpha,dbeta;//,minprob;
double bestentropy, *bestprob, *bestmu, *bestalpha, *bestbeta;
char Filename[150], Filename2[150];

 /* initialize the random number generator */
 //
  ltime=time(NULL);
  stime=(unsigned int)ltime/2;
  srand(stime);
//
  sprintf(Filename, "entropy_part%d.log", fname);
  ins=fopen(Filename,"w");
  fprintf(ins, "random seed=%d\n", stime);
  fclose(ins);

  datax=dvector_(1,DataP);
  datap=dvector_(1,DataP);
  mu=dvector_(1,GRID);
  alpha=dvector_(1,GRID);
  beta=dvector_(1,GRID);
  prob=dvector_(1,GRID);
  wei=dvector_(1,GRID);
  sam=ivector_(1,DataP);
  no=ivector_(1,DataP);
  indx=ivector_(1,DataP);
  indx2=ivector_(1,GRID);
  FDR=dvector_(1,DataP);
  Q=dvector_(1,DataP);
//  Q2=dvector_(1,DataP);
  bestmu=dvector_(1,GRID);
  bestalpha=dvector_(1,GRID);
  bestbeta=dvector_(1,GRID);
  bestprob=dvector_(1,GRID);
  logprob=dvector_(1,GRID);
  resam=dmatrix_(1,GRID,1,samsize);
  rez=dvector_(1,samsize);
  dis=dvector_(1,GRID);
  dif=dvector_(1,GRID);

    bestgrid=0;
 
for(RG=0; RG<1; RG++){
  
  /*  Read data */
  sprintf(Filename2, "ee_part%d.sol", fname);
  ins2=fopen(Filename2,"r");
  if(ins==NULL){ printf("can't open file\n"); return 0; }
  for(i=1; i<=DataP; i++){
      fscanf(ins2, " %d %lf %lf", &no[i],&un, &un); 
      datap[i]=un;
      while(un>=1.0) un=1.0-rand()*0.01/RAND_MAX; 
      datax[i]=inverse_normal_cdf(un);
     }
  fclose(ins2);
  indexx(DataP,datax,indx);


  grid=GRID+1;  bestentropy=1.0e+100;
  while(grid>2){
    
     grid--;
  
     /* Initialization */
     mu[1]=0.0; alpha[1]=0.0; k=0;
     for(i=1; i<=(int)(DataP*0.99); i++){
         mu[1]+=datax[indx[i]];
         alpha[1]+=datax[indx[i]]*datax[indx[i]];
         k++;
        }
     mu[1]=mu[1]/k;
     alpha[1]=sqrt(alpha[1]/k-mu[1]*mu[1])*sqrt(2.0);
     beta[1]=2.0; prob[1]=0.99;

     for(j=2; j<=grid; j++){
         tep=(1-prob[1])/(grid-1);
         mu[j]=0.0; alpha[j]=0.0; k=0;
         for(i=(int)(DataP*(prob[1]+(j-2)*tep)); i<=(int)(DataP*(prob[1]+(j-1)*tep)); i++){
             mu[j]+=datax[indx[i]];
             alpha[j]+=datax[indx[i]]*datax[indx[i]];
             k++;
            }
         mu[j]=mu[j]/k;
         alpha[j]=sqrt(alpha[j]/k-mu[j]*mu[j])*sqrt(2.0);
         beta[j]=2.0; prob[j]=tep;
        }
     for(j=1; j<=grid; j++){
         logprob[j]=log(prob[j])-log(prob[grid]);
        }

	if(mu[j]<-10.0) mu[j]=-10.0;
	if(mu[j]>10.0) mu[j]=10.0;
	if(alpha[j]<0.1) alpha[j]=0.1;
	if(alpha[j]>10.0) alpha[j]=10.0;
	if(beta[j]<0.1) beta[j]=0.1;
	if(beta[j]>10.0) beta[j]=10.0;
    
      z=0.0;
     for(iter=1; iter<=500; iter++){

        random_order(sam,DataP);
        for(i=1; i<=DataP; i++){

            rep=DataP*(iter-1)+i;
            if(rep<=WARM*Stepscale) delta=Rho;
                else delta=Rho*exp(-log(1.0*(rep-(WARM-1)*Stepscale)/Stepscale));

            for(sum=0.0,j=1; j<=grid; j++) sum+=exp(logprob[j]);
            for(j=1; j<=grid; j++) prob[j]=exp(logprob[j])/sum;

            z=datax[sam[i]];
            max=-1.0e+100;
            for(j=1; j<=grid; j++){
                wei[j]=dlogGnormal(z,mu[j],alpha[j],beta[j])+log(prob[j]);
                if(wei[j]>max){ max=wei[j]; sel=j; }
               }
            for(sum=0.0, j=1; j<=grid; j++) sum+=exp(wei[j]-max);
         
            indexx(grid,mu,indx2);
            for(k=1; k<=grid; k++){
                j=indx2[k];
                eta=exp(wei[j]-max)/sum;

                if(z>mu[j]) dmu=beta[j]/alpha[j]*exp((beta[j]-1.0)*log(fabs(z-mu[j])/alpha[j]));
                   else dmu=-beta[j]/alpha[j]*exp((beta[j]-1.0)*log(fabs(z-mu[j])/alpha[j]));

                dalpha=-1.0/alpha[j]+beta[j]/alpha[j]*exp(beta[j]*log(fabs(z-mu[j])/alpha[j]));
                dbeta=1.0/beta[j]+1.0/beta[j]/beta[j]*derivative_gamma(1.0/beta[j])
                  -exp(beta[j]*log(fabs(z-mu[j])/alpha[j]))*log(fabs(z-mu[j])/alpha[j]);
           
                mu[j]+=delta*eta*dmu;
                alpha[j]+=delta*eta*dalpha;
                beta[j]+=delta*eta*dbeta;
                logprob[j]+=delta*(eta-prob[j]);
             
                if(mu[j]<-10.0) mu[j]=-10.0;
                if(mu[j]>10.0) mu[j]=10.0;
                if(alpha[j]<0.1) alpha[j]=0.1;
                if(alpha[j]>10.0) alpha[j]=10.0;
                if(beta[j]<0.1) beta[j]=0.1;
                if(beta[j]>10.0) beta[j]=10.0;
               }
            } /* end one epoach */
 /*           
            if(iter%100==0) printf("iter=%d delta=%g %g %g %g %g: %g %g %g %g\n", 
               iter,delta,prob[1],mu[1],alpha[1],beta[1],prob[2],mu[2],alpha[2],beta[2]);
 */          
          }      /* end for iterations */ 

          
         for(sum=0.0,j=1; j<=grid; j++) sum+=exp(logprob[j]);
         for(j=1; j<=grid; j++) prob[j]=exp(logprob[j])/sum;

         for(entropy=0.0,i=1; i<=DataP; i++){
             max=-1.0e+100;
             for(j=1; j<=grid; j++){
                 wei[j]=dlogGnormal(z,mu[j],alpha[j],beta[j])+log(prob[j]);
                 if(wei[j]>max){ max=wei[j]; sel=j; }
                }
             for(sum=0.0, j=1; j<=grid; j++) sum+=exp(wei[j]-max);
             entropy+=log(sum)+max; 
            }
         entropy*=-1.0/DataP;
         entropy+=0.5*(grid*3+grid-1)*log(1.0*DataP)/DataP;
         

         ins=fopen(Filename,"a");
         if(grid==GRID) fprintf(ins, "dataset: part%d\n", fname);
         fprintf(ins, "entropy=%g\n", entropy);
         for(j=1; j<=grid; j++){
             fprintf(ins, "%d  %g  %g  %g  %g\n",j,prob[j],mu[j],alpha[j],beta[j]);
            }
         fprintf(ins, "\n");
         fclose(ins);
       
         if(entropy<=bestentropy){
            bestentropy=entropy;
            bestgrid=grid;
            for(j=1; j<=grid; j++){ bestprob[j]=prob[j]; bestmu[j]=mu[j]; 
                bestalpha[j]=alpha[j]; bestbeta[j]=beta[j]; }
           }
       }  /* end for different grid size */

      /* calculating the distance between the mixture components */
      for(k=1; k<=bestgrid; k++){
          MCMCGnormal(bestmu[k],bestalpha[k],bestbeta[k],samsize,rez);
          for(j=1; j<=samsize; j++) resam[k][j]=rez[j]; 
         }
      indexx(bestgrid, bestmu, indx2);
      for(j=1; j<bestgrid; j++){
          k1=indx2[j]; k2=indx2[j+1];
          tep1=tep2=0.0;
          for(i=1; i<=samsize; i++){ 
              tep1+=dlogGnormal(resam[k1][i],bestmu[k1],bestalpha[k1],bestbeta[k1])-
                  dlogGnormal(resam[k1][i],bestmu[k2],bestalpha[k2],bestbeta[k2]);
              tep2+=dlogGnormal(resam[k2][i],bestmu[k2],bestalpha[k2],bestbeta[k2])-
                  dlogGnormal(resam[k2][i],bestmu[k1],bestalpha[k1],bestbeta[k1]);
             }
          if(tep1<tep2) dis[j]=tep1/samsize;
             else dis[j]=tep2/samsize;
         }


      /* determine the number of components for f_0 */
      dif[1]=1.0;
      for(j=2; j<bestgrid; j++) dif[j]=(dis[j]-dis[j-1])/dis[j-1];
      dif[bestgrid]=-1.0;
      com=1; ok=0;
      while(ok==0 && com<bestgrid-1){
         if(dif[com]*dif[com+1]<0.0) ok=1; 
            else com++;
         }
      /*
      max=0.0; k=1;
      for(j=2; j<bestgrid; j++)
          if(dif[j]>max){ max=dif[j]; k=j; }
      if(k<com) com=k; 
      */

      ins=fopen(Filename,"a");
	    fprintf(ins,"Best grid model:\n");
      for(j=1; j<=bestgrid; j++){
          k=indx2[j];
          fprintf(ins, "%d %g %g %g %g\n",j,bestprob[k],bestmu[k],bestalpha[k],bestbeta[k]);
          }
      fprintf(ins,"distance:");
      for(j=1; j<bestgrid; j++) fprintf(ins, "   %g", dis[j]);
      fprintf(ins, "\n");
      fprintf(ins, "com=%d\n\n",com);
      fclose(ins);

      com=bestgrid-1;

      /* calculating FDR */
      for(i=1; i<=DataP; i++){
        z=datax[indx[i]];
        for(sum=0.0,m=1; m<=com; m++){
          k=indx2[m]; 
          if(z>bestmu[k]){
             un=exp(bestbeta[k]*log((z-bestmu[k])/bestalpha[k]));
             tep=(0.5-0.5*gammp(1.0/bestbeta[k],un))*bestprob[k];
            } else if(z<bestmu[k]){
              un=exp(bestbeta[k]*log((bestmu[k]-z)/bestalpha[k]));
              tep=(0.5+0.5*gammp(1.0/bestbeta[k],un))*bestprob[k];
             } else tep=0.5*bestprob[k];
           sum+=tep;
          }
         FDR[i]=sum;

        for(sum=0.0, k=1; k<=bestgrid; k++){
           if(z>bestmu[k]){
               un=exp(bestbeta[k]*log((z-bestmu[k])/bestalpha[k]));
               tep=(0.5-0.5*gammp(1.0/bestbeta[k],un))*bestprob[k];
              } else if(z<bestmu[k]){
                 un=exp(bestbeta[k]*log((bestmu[k]-z)/bestalpha[k]));
                 tep=(0.5+0.5*gammp(1.0/bestbeta[k],un))*bestprob[k];
                } else tep=0.5*bestprob[k];
            sum+=tep;
           }
          FDR[i]/=sum;
        }

       min=FDR[1]; Q[1]=min;
       for(i=2; i<=DataP; i++){
           if(FDR[i]<min) min=FDR[i];
           Q[i]=min;
          }
       sprintf(Filename2, "FDR_part%d.log", fname);
       ins=fopen(Filename2, "w");
       for(i=1; i<=DataP; i++)
           fprintf(ins, " %5d %g %g %g %g\n", no[indx[i]],datap[indx[i]],datax[indx[i]],FDR[i],Q[i]);
       fprintf(ins, "\n");
       fclose(ins);   

       

       /* alternative method of FDR calculation */
      for(i=1; i<=DataP; i++){
       z=datax[indx[i]];
       for(sum=0.0,m=1; m<=com; m++){
          k=indx2[m];      
          if(z>bestmu[k]){
             un=exp(bestbeta[k]*log((z-bestmu[k])/bestalpha[k]));
             tep=(0.5-0.5*gammp(1.0/bestbeta[k],un))*bestprob[k];
           } else if(z<bestmu[k]){
              un=exp(bestbeta[k]*log((bestmu[k]-z)/bestalpha[k]));
              tep=(0.5+0.5*gammp(1.0/bestbeta[k],un))*bestprob[k];
             } else tep=0.5*bestprob[k];
          sum+=tep;
         }
         FDR[i]=sum*DataP/(DataP-i+1);
         if(FDR[i]>1.0) FDR[i]=1.0;
        }

       min=FDR[1]; Q[1]=min;
       for(i=2; i<=DataP; i++){
           if(FDR[i]<min) min=FDR[i];
           Q[i]=min;
          }
		  
       sprintf(Filename2, "FDR_part%d.log", fname);
       ins=fopen(Filename2, "a");
       for(i=1; i<=DataP; i++)
           fprintf(ins, " %5d %g %g %g %g\n", no[indx[i]],datap[indx[i]],datax[indx[i]],FDR[i],Q[i]);
       fprintf(ins, "\n");
       fclose(ins);
	   
	   indexx_convert_double(DataP,indx,Q,Q2);

 } /* end for RG iterations */


  free_dvector_(datax,1,DataP);
  free_dvector_(mu,1,GRID);
  free_dvector_(alpha,1,GRID);
  free_dvector_(beta,1,GRID);
  free_dvector_(prob,1,GRID);
  free_dvector_(wei,1,GRID);
  free_ivector_(sam,1,DataP);
  free_ivector_(no,1,DataP);
  free_ivector_(indx,1,DataP);
  free_ivector_(indx2,1,GRID);
  free_dvector_(FDR,1,DataP);
  free_dvector_(Q,1,DataP);
//  free_dvector_(Q2,1,DataP);
  free_dvector_(bestmu,1,GRID);
  free_dvector_(bestalpha,1,GRID);
  free_dvector_(bestbeta,1,GRID);
  free_dvector_(bestprob,1,GRID);
  free_dvector_(logprob,1,GRID);
  free_dmatrix_(resam,1,GRID,1,samsize);
  free_dvector_(rez,1,samsize);
  free_dvector_(dis,1,GRID);
  free_dvector_(dif,1,GRID);

  return 0;
  }
