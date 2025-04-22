
double cost(int *x)
{
int i, j, k, dim;
double **datax, logdet1, logdet2, nlogp, sigma2;
double **B, **A, **IA;
double **Hat;
double *temp, *temp2;

//FILE *ins;

  for(dim=0, i=1; i<=DataP; i++) dim+=x[i];

  A=dmatrix_(1,dim,1,dim);
  B=dmatrix_(1,dim,1,dim);
  IA=dmatrix_(1,dim,1,dim);
  Hat=dmatrix_(1,DataNum,1,DataNum);
  datax=dmatrix_(1,DataNum,1,dim);

  for(k=0, j=1; j<=DataP; j++)
     if(x[j]==1){
        k++; 
        for(i=1; i<=DataNum; i++) datax[i][k]=DataX[i][j];
      }
      
  /*** Initila value   ***/
  for(i=1; i<=dim; i++){
     for(j=1; j<=i; j++){
        A[i][j]=0.0;
        for(k=1; k<=DataNum; k++) {A[i][j]+=datax[k][i]*datax[k][j];}
        B[i][j]=A[i][j];
        if (i==j) {A[i][i]+=lambda/(DataNum+1); B[i][i]+=lambda;}
        else {A[j][i]=A[i][j]; B[j][i]=A[i][j];}
      }
    }
 
  /*
    for(i=1; i<=dim; i++){
     for(j=1; j<=dim; j++) printf(" %g",A[i][j]);
     printf("\n");
    }
  */

  logdet1=matrix_inverse(A,IA,dim);
  logdet2=matrix_logdet(B,dim);
/*
  for(i=1; i<=DataNum; i++)
    for(j=1; j<=i; j++)
    {
      Hat[i][j]=0.0;
      for(k=1; k<=dim; k++)
      	for(s=1; s<=dim; s++) {Hat[i][j]-=datax[i][k]*IA[k][s]*datax[j][s];}
      Hat[i][j]*=1.0*DataNum/(DataNum+1.0);
      if(i==j) Hat[i][j]+=1.0;
      else Hat[j][i]=Hat[i][j];
    }

  sigma2=0.0;
  for(i=1; i<=DataNum; i++)
    for(j=1; j<=DataNum; j++) {sigma2+=DataY[i]*Hat[i][j]*DataY[j];}
*/

  temp=dvector_(1,dim);
  temp2=dvector_(1,dim);
  for(i=1;i<=dim;i++)
    { 
	   temp[i]=0;
	   for(j=1; j<=DataNum; j++)
       temp[i]+=DataY[j]*datax[j][i];
    }
 
  for(i=1;i<=dim;i++)
    {
	   temp2[i]=0;
	   for(j=1;j<=dim;j++) temp2[i]+=temp[j]*IA[j][i];
	} 
  
  for(i=1,sigma2=0.0;i<=DataNum;i++) sigma2+=DataY[i]*DataY[i];  

  for(i=1;i<=dim;i++)
  { sigma2-=1.0*DataNum/(DataNum+1.0)*temp2[i]*temp[i];} 
  free_dvector_(temp,1,dim);
  free_dvector_(temp2,1,dim);

/*	
  temp=dmatrix(1,DataNum,1,dim);
  for(i=1;i<=DataNum;i++)
    for(j=1; j<=dim; j++)
    {
       temp[i][j]=0.0;
       for (k=1;k<=dim;k++) temp[i][j]+=datax[i][k]*IA[k][j];
    }
 
  for(i=1;i<=DataNum;i++)
    for(j=1;j<=i;j++)
  {
      Hat[i][j]=0.0;
      for(s=1; s<=dim; s++) {Hat[i][j]+=temp[i][s]*datax[j][s];}
      Hat[i][j]*=-1.0*DataNum/(DataNum+1.0);
      if(i==j) Hat[i][j]+=1.0;
      else Hat[j][i]=Hat[i][j];
  }
  free_dmatrix(temp,1,DataNum,1,dim);   

  temp2=dvector(1,DataNum);
  for (i=1;i<=DataNum;i++)
    {
       temp2[i]=0.0;
       for (j=1;j<=DataNum;j++) temp2[i]+=DataY[j]*Hat[j][i];
    }

  sigma2=0.0;
  for(i=1; i<=DataNum; i++)
      {sigma2+=temp2[i]*DataY[i];}
  free_dvector(temp2,1,DataNum);
 */
   nlogp=(DataNum*1.0/2+a)*log(sigma2+2.0*b)+dim*1.0/2*log(1.0+DataNum)+0.5*(logdet1-logdet2);  
 
   free_dmatrix_(A,1,dim,1,dim);
   free_dmatrix_(IA,1,dim,1,dim);
   free_dmatrix_(B,1,dim,1,dim);
   free_dmatrix_(Hat,1,DataNum,1,DataNum);
   free_dmatrix_(datax,1,DataNum,1,dim);

   return (nlogp-dim*log(vn)-(DataP-dim)*log(1.0-vn));
  }
