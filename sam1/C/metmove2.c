int metmove(int *x,double *fvalue,double **hist,double delta,double *wei,int *dim)
{
int *y, *e1, *e2,i,k,k1,k2,s1,s2,s1r,s2r,accept,update;
double fnew,r,un, pxy, pyx, *cor1, *cor2, sum1, sum2, ss;

    e1=ivector_(1,DataP);
    e2=ivector_(1,DataP);
    y=ivector_(1,DataP);
    cor1=dvector_(1,DataP);
    cor2=dvector_(1,DataP);


     for(s1=s2=0, i=1; i<=DataP; i++){
         y[i]=x[i]; 
         if(y[i]==0){ s1++; e1[s1]=i; cor1[s1]=cor[i]; }
           else{ s2++; e2[s2]=i; cor2[s2]=cor[i]; }
        } 
     s1r=s1; s2r=s2;


     if(s2>=maxpredictor){ /* full model */
        update=2; pxy=1.0;  /*deletion */
       }
      else if(s2<=1){ /* null model */ 
           update=1;  pxy=1.0;  /* addition */
          }
       else{ 
          un=rand()*1.0/RAND_MAX;
          if(un<1.0/3) update=1;
              else if(un<2.0/3) update=2;
                else update=3;  /* exchange */
          pxy=1.0/3;
         }

/*
 printf("update=%d\n", update); 
*/

     if(update==1){ 
        /* Randomly choose one from  e1 to add */
        for(sum1=0.0,i=1; i<=s1; i++) sum1+=cor1[i];
        k=1; ss=cor1[1]/sum1;
        un=0.0;
        while(un<=0.0 || un>=1.0) un=rand()*1.0/RAND_MAX;
        while(un>ss && k<s1){
              k++;
              ss+=cor1[k]/sum1;
            }
        y[e1[k]]=1;
        s1r-=1; s2r+=1;
        pxy*=cor1[k]/sum1;

        sum2=1-cor1[k];
        for(i=1; i<=s2; i++) sum2+=1-cor2[i];
        pyx=(1-cor1[k])/sum2;
       }
      else if(update==2){
           /* randomly choose one from e2 to delete  */
           for(sum2=0.0,i=1; i<=s2; i++) sum2+=1-cor2[i];
           k=1; ss=(1-cor2[1])/sum2;
           un=0.0;
           while(un<=0.0 || un>=1.0) un=rand()*1.0/RAND_MAX;
           while(un>ss && k<s2){
              k++;
              ss+=(1-cor2[k])/sum2;
            }
           y[e2[k]]=0;
           pxy*=(1-cor2[k])/sum2;

           s1r+=1; s2r-=1;

           sum1=cor2[k];
           for(i=1; i<=s1; i++) sum1+=cor1[i];
           pyx=cor2[k]/sum1;
          }
        else{

           for(sum1=0.0,i=1; i<=s1; i++) sum1+=cor1[i];
           k1=1; ss=cor1[1]/sum1;
           un=0.0;
           while(un<=0.0 || un>=1.0) un=rand()*1.0/RAND_MAX;
           while(un>ss && k1<s1){
              k1++;
              ss+=cor1[k1]/sum1;
             }
           y[e1[k1]]=1;
           pxy*=cor1[k1]/sum1;

           for(sum2=0.0,i=1; i<=s2; i++) sum2+=1-cor2[i];
           k2=1; ss=(1-cor2[1])/sum2;
           un=0.0;
           while(un<=0.0 || un>=1.0) un=rand()*1.0/RAND_MAX;
           while(un>ss && k2<s2){
              k2++;
              ss+=(1-cor2[k2])/sum2;
             }
           y[e2[k2]]=0;
           pxy*=(1-cor2[k2])/sum2;

           sum1=sum1-cor1[k1]+cor2[k2];
           sum2=sum2-(1-cor2[k2])+(1-cor1[k1]);
           pyx=cor2[k2]*(1-cor1[k1])/sum1/sum2;
         }
     
/*
printf("cost: pxy=%g pyx=%g\n",pxy,pyx);
 */
     fnew=cost(y);
/*
printf("cost=%g\n",fnew);
*/
     if(fnew>maxE) k2=sze;
       else if(fnew<lowE) k2=0;
         else k2=floor((fnew-lowE)*scale);

     if(s1r==0) pyx*=1.0; 
       else if(s2r<=1) pyx*=1.0;
         else pyx*=1.0/3;
        
    if(*fvalue>maxE) k1=sze;
       else if(*fvalue<lowE) k1=0;
         else k1=floor((*fvalue-lowE)*scale);

     r=hist[k1][2]-hist[k2][2]+(*fvalue-fnew)/temperature+log(pyx/pxy);

     if(fnew>1.0e+100) accept=0;
       else{
          if(r>0.0) accept=1;
             else{
                 un=-1.0;
                 while(un<=0.0) un=rand()*1.0/RAND_MAX;
                 if(un<exp(r)) accept=1;
                    else accept=0;
                }
          }

     if(accept==1){ 
        *fvalue=fnew;
        for(*dim=0,i=1; i<=DataP; i++){ x[i]=y[i]; *dim+=y[i]; }
        accept_loc+=1.0;
       k1=k2;
       }
      else{ total_loc+=1.0; }
      hist[k1][3]+=1.0; 

     if(hist[k1][2]>200.0){ printf("weight is too large, k1=%d logwei=%g\n", k1,hist[k1][2]); }
     *wei=hist[k1][2];


   /* log-weight updating */
      for(i=0; i<=sze; i++){
          if(i==k1) hist[i][2]+=delta*(1.0-refden[i]);
             else hist[i][2]+=delta*(0.0-refden[i]);
       }
     /*
     hist[k1][2]+=delta; 
     */
     

     if(accept==1){
        if(fnew<bestvalue){
            bestvalue=fnew;
            for(i=1; i<=DataP; i++) bestx[i]=y[i];
           }
        if(*dim<=maxvar)
           if(fnew<fsave[*dim]){
              fsave[*dim]=fnew;
              for(i=1; i<=DataP; i++) modsave[*dim][i]=y[i];
             }
       }


free_ivector_(e1,1,DataP);
free_ivector_(e2,1,DataP);
free_ivector_(y,1,DataP);
free_dvector_(cor1,1,DataP);
free_dvector_(cor2,1,DataP);

return 0;
}
