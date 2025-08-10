int Metropolis_ini(int *x,double *fvalue)
{
int *y, *e1, *e2,i,j,k,k1,k2,s1,s2,s1r,s2r,accept,update;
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


     if(s1==0){ /* full model */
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

     if(update==1){ 

        /* Randomly choose one from  e1 to add */
        for(sum1=0.0,i=1; i<=s1; i++) sum1+=cor1[i];
        k=1; ss=cor1[1]/sum1;
        un=rand()*1.0/RAND_MAX;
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
           un=rand()*1.0/RAND_MAX;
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
           un=rand()*1.0/RAND_MAX;
           while(un>ss && k<s1){
              k1++;
              ss+=cor1[k1]/sum1;
             }
           y[e1[k1]]=1;
           pxy*=cor1[k1]/sum1;

           for(sum2=0.0,i=1; i<=s2; i++) sum2+=1-cor2[i];
           k2=1; ss=(1-cor2[1])/sum2;
           un=rand()*1.0/RAND_MAX;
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
     
     fnew=cost(y);

     if(s1r==0) pyx*=1.0; 
       else if(s2r<=1) pyx*=1.0;
         else pyx*=1.0/3;
        
     r=(*fvalue-fnew)/temperature+log(pyx/pxy);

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
        for(i=1; i<=DataP; i++) x[i]=y[i];
       }

     if(accept==1 && fnew<bestvalue){
        bestvalue=fnew;
        for(i=1; i<=DataP; i++) bestx[i]=y[i];
       }

free_ivector_(e1,1,DataP);
free_ivector_(e2,1,DataP);
free_ivector_(y,1,DataP);
free_dvector_(cor1,1,DataP);
free_dvector_(cor2,1,DataP);

return 0;
}
